"""Five preparation alerts derived from observed economy and board state."""
from collections import Counter
from collections.abc import Collection

from core.schema.models import AtomicAction, FsmState, GameState


TEMPO_ROUNDS = {"2-1": "检查是否能上四人口", "2-5": "评估上五人口", "3-2": "检查六人口节奏",
                "4-1": "检查七人口与血量", "4-2": "检查强化选择和八人口计划"}


def preparation_guardrails(state: GameState, *, prices: dict[str, int], priorities: Collection[str],
                            components: Collection[str], board_confirmed: bool = True):
    if state.fsm_state != FsmState.PREP_HOME:
        return (), None
    alerts = []
    action = None
    own = Counter(unit.apiName for unit in (*state.bench, *state.board.values()) if unit and unit.stars == 1)
    pair = next((api for api in state.shop if api and own[api] >= 2 and state.gold is not None
                 and prices.get(api, state.gold + 1) <= state.gold), None)
    if state.gold is not None and 0 < state.gold < 50:
        missing = 10 - state.gold % 10
        if missing in (1, 2, 3):
            sale = next(((index, unit) for index, unit in enumerate(state.bench, 1)
                         if unit and unit.stars == 1 and not unit.items and own[unit.apiName] == 1
                         and unit.apiName not in priorities and prices.get(unit.apiName, 0) >= missing), None)
            if sale:
                index, unit = sale
                alerts.append("INTEREST_SELL")
                action = AtomicAction(action="INTEREST_SELL", hotkey="E", target_api_name=unit.apiName,
                                      text_zh=f"卖备战席第 {index} 格，保住 {state.gold + missing} 金利息档")
    if board_confirmed and state.level is not None and len(state.board) < state.level:
        alerts.append("UNDERFIELD")
        if action is None:
            action = AtomicAction(action="FIELD_UNIT", text_zh="补齐场上人口")
    if state.hp is not None and state.hp <= 35 and sum(item.apiName in components for item in state.item_bench) >= 4:
        alerts.append("SLAM_LOW_HP")
        if action is None:
            action = AtomicAction(action="SLAM_LOW_HP", text_zh="血量偏低，优先合装稳住下一轮")
    if pair and all(state.bench):
        alerts.append("DIRECT_UPGRADE")
        action = AtomicAction(action="DIRECT_UPGRADE", target_api_name=pair, text_zh="商店有第三张，可直接购买升星")
    if state.stage_round in TEMPO_ROUNDS:
        alerts.append("TEMPO_" + state.stage_round)
    if state.prep_seconds_left is not None and state.prep_seconds_left < 5:
        action = AtomicAction(action="LOCK_BOARD", text_zh="时间不足，锁定当前站位")
    return tuple(alerts), action
