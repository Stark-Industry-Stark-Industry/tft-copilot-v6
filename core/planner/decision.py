"""Convert verified game state and strategy into one player-facing instruction."""
from collections import Counter

from core.schema.models import ActionPlan, AtomicAction, FsmState, GameState, PivotStage, ShopHighlight, StrategyDirective

from .math import Macro, expectimax


def discard_queue(state: GameState, incoming: str, priorities: tuple[str, ...], values: dict[str, float] | None = None):
    if not all(state.bench):
        return ()
    if sum(unit.stars == 1 and unit.apiName == incoming for unit in (*state.bench, *state.board.values()) if unit) < 2:
        return ()
    counts = Counter(unit.apiName for unit in state.bench if unit)
    protected = set(priorities) | {incoming}
    values = values or {}
    return tuple(index for _, index in sorted((values.get(unit.apiName, 0), index)
                 for index, unit in enumerate(state.bench)
                 if unit and unit.stars == 1 and not unit.items and unit.apiName not in protected
                 and counts[unit.apiName] == 1))


def pivot_gate(seconds: int | None, *, prepared: bool, requested: bool, current_win: float = .5,
               pivot_win: float = .5, hp: int = 100) -> PivotStage:
    if not requested:
        return PivotStage.NONE
    allowed_loss = .02 + .08 * min(100, max(0, hp)) / 100
    ready = prepared and seconds is not None and seconds >= 15 and pivot_win >= current_win - allowed_loss
    return PivotStage.COMMIT_PIVOT if ready else PivotStage.PREPARE


def decide(state: GameState, strategy: StrategyDirective | None = None, *, p: float = 0.0,
           cashout: bool = False, prepared: bool = False, roll_cost: int = 2, upgrade_owned: int = 0,
           level_cost: int | None = None) -> ActionPlan:
    if state.fsm_state != FsmState.PREP_HOME:
        return ActionPlan(state_epoch=state.state_epoch)
    if strategy and strategy.source_epoch != state.state_epoch:
        strategy = None
    priorities = strategy.unit_priorities if strategy else ()
    own = Counter(unit.apiName for unit in (*state.bench, *state.board.values()) if unit and unit.stars == 1)
    highlights = tuple(ShopHighlight.PAIR_HOLD if api and own[api] >= 2 else
                       ShopHighlight.BUY if api in priorities else ShopHighlight.NONE for api in state.shop)
    time = state.prep_seconds_left
    alerts = []
    if state.gold is None or state.hp is None:
        return ActionPlan(state_epoch=state.state_epoch, shop_highlights=highlights)
    stage = int(state.stage_round.split("-")[0]) if state.stage_round else 2
    macro = expectimax(state.gold, state.hp, stage, p, owned=upgrade_owned,
                       duplicators=state.consumables.duplicator, level_cost=level_cost or state.gold + 1,
                       roll_cost=roll_cost, cashout=cashout)
    pivot = pivot_gate(time, prepared=prepared, requested=bool(strategy and strategy.pivot_comp), hp=state.hp)
    action = None
    if time is not None and time < 5:
        alerts.append("LOCK_BOARD")
        action = AtomicAction(action="LOCK_BOARD", text_zh="时间不足，锁定当前站位")
    elif time is not None and time < 12 and pivot == PivotStage.PREPARE:
        alerts.append("PIVOT_LOCK")
    if cashout:
        alerts.append("CASHOUT")
    if state.gold <= macro.floor or state.gold < roll_cost:
        alerts.append("ROLL_STOP")
    pair = next((api for api in state.shop if api and own[api] >= 2), None)
    if pair and all(state.bench):
        alerts.append("FULL_BENCH")
        if discard_queue(state, pair, priorities) and action is None:
            action = AtomicAction(action="SELL_FOR_UPGRADE", text_zh="卖掉可替换的备战席单卡，再买第三张", hotkey="E",
                                  target_api_name=pair)
    if action is None and pair and not all(state.bench):
        action = AtomicAction(action="BUY_UPGRADE", text_zh="购买商店标记的第三张，完成升星", target_api_name=pair)
    if action is None and macro.action == Macro.LEVEL_PUSH:
        action = AtomicAction(action="LEVEL_PUSH", text_zh="购买经验以提升人口", hotkey="F")
    if action is None and macro.action in {Macro.SLOW_ROLL, Macro.ROLL_FLOOR, Macro.ALL_IN} and state.gold > macro.floor:
        action = AtomicAction(action=macro.action, text_zh=f"刷新商店，保留 {macro.floor} 金", hotkey="D")
    return ActionPlan(state_epoch=state.state_epoch, atomic_next_action=action, guardrail_alerts=tuple(alerts),
                      shop_highlights=highlights, roll_floor_gold=macro.floor, pivot_2pc_stage=pivot)
