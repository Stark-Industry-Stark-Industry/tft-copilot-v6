"""Connect opponent snapshots to advisory positioning without issuing inputs."""
from dataclasses import dataclass
from random import random

from core.combat.evaluator import CombatBoard
from core.schema.models import FsmState

from .positioning import PositioningPlanner


@dataclass(frozen=True, slots=True)
class ScoutPreview:
    layout: dict
    tip: str | None


def _signature(board):
    return tuple(sorted((cell, unit.apiName, unit.stars, unit.items) for cell, unit in board.items()))


class ScoutPositioning:
    def __init__(self, planner: PositioningPlanner, set_number: int):
        self.planner, self.set_number = planner, set_number
        self._cache = {}
        self._mix_round = None
        self._mix_draw = None

    def clear(self):
        self._cache.clear()
        self._mix_round = None
        self._mix_draw = None

    def advise(self, state, probabilities):
        if state.fsm_state not in {FsmState.PREP_HOME, FsmState.PREP_SCOUTING, FsmState.COMBAT_HOME}:
            return ScoutPreview({}, None)
        time = state.prep_seconds_left
        if time is not None and state.prep_timer_observed_ms is not None:
            time -= max(0, state.timestamp_ms - state.prep_timer_observed_ms) / 1000
        if state.fsm_state in {FsmState.PREP_HOME, FsmState.PREP_SCOUTING} and (time is None or time < 5):
            return ScoutPreview({}, None)
        alive = None if state.alive_opponents is None else set(state.alive_opponents)
        eligible = [player for player in probabilities if alive is None or player in alive]
        if alive is not None and len(alive) == 1:
            eligible = sorted(alive)
        if state.fsm_state == FsmState.PREP_SCOUTING and state.scouted_opponent:
            player = state.scouted_opponent
        elif eligible:
            def priority(name):
                snapshot = state.opponent_cache.get(name)
                return (probabilities.get(name, 0), snapshot is not None and bool(snapshot.board),
                        snapshot.timestamp_ms if snapshot is not None else -1)
            player = max(eligible, key=priority)
        else:
            return ScoutPreview({}, None)
        snapshot = state.opponent_cache.get(player)
        if (snapshot is None or snapshot.eliminated or not snapshot.board or
                state.timestamp_ms - snapshot.timestamp_ms > 45_000):
            return ScoutPreview({}, f"[1] 侦察 {player}" if state.fsm_state != FsmState.PREP_SCOUTING else None)
        if not state.board or (alive is not None and player not in alive):
            return ScoutPreview({}, None)
        finals = alive == {player}
        own_level = state.level or min(15, len(state.board))
        opponent_level = snapshot.level or min(15, len(snapshot.board))
        key = (state.stage_round, own_level, opponent_level, _signature(state.board),
               _signature(snapshot.board), finals)
        cached = self._cache.get(player)
        if cached is None or cached[0] != key:
            own = CombatBoard(set_number=self.set_number, level=own_level, units=state.board)
            enemy = CombatBoard(set_number=self.set_number, level=opponent_level, units=snapshot.board)
            mix_round = (state.stage_round, player)
            if finals and self._mix_round != mix_round:
                self._mix_round, self._mix_draw = mix_round, random()
            cached = key, self.planner.solve(own, enemy, finals=finals, draw=self._mix_draw if finals else None)
            self._cache[player] = cached
        result = cached[1]
        moved = sum(result.board.get(cell) != unit for cell, unit in state.board.items())
        if state.fsm_state != FsmState.COMBAT_HOME and time < 12 and moved > 1:
            return ScoutPreview({}, None)
        if not moved:
            return ScoutPreview({}, None)
        directions = {"left": "核心向左调整", "right": "核心向右调整", "adjust": "按对比图微调", "hold": "维持站位"}
        annotation = f"{player} · {directions[result.direction]}"
        if finals and sum(weight > .001 for weight in result.weights) > 1:
            annotation += "（本轮混合防守布局）"
        return ScoutPreview(result.board.copy(), annotation)
