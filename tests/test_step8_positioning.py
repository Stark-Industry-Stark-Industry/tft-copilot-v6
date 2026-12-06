from pathlib import Path
from statistics import quantiles
from time import perf_counter, sleep

import pytest

from adapters.tft_pc.vision_pipeline import Observation, ScreenFirewall
from core.combat.evaluator import Backend, CombatBoard, CombatEstimate, CombatEvaluator
from core.combat.positioning import INDEX, Opening, UnitTactics, axial, shortlist
from core.planner.positioning import PositioningPlanner, PositioningResult, maximin, opponent_variants
from core.planner.scouting import ScoutPositioning
from core.schema.models import FsmState, GameState, OpponentSnapshot, UnitSnapshot


def unit(api, *, items=()):
    return UnitSnapshot(apiName=api, items=items)


def board(mapping):
    return CombatBoard(set_number=18, level=8, units={cell: unit(api) for cell, api in mapping.items()})


ROLES = {
    "main": UnitTactics("carry", 3, 5), "tank": UnitTactics("tank", 2, 1), "support": UnitTactics(aura=.9),
    "caster": UnitTactics("carry", 2, 4, pattern="cone"),
    "laser": UnitTactics("carry", 2, 5, pattern="line"),
    "assassin": UnitTactics("fighter", 2, 1, jumps=True),
    "wind": UnitTactics("fighter", 2, 1, zephyr=True),
}


def field(own, enemy):
    model = Opening(own, enemy, ROLES)
    return model.field(tuple(INDEX[cell] for cell in model.own))


def test_zephyr_mirrors_one_cell_and_core_evades_it():
    own = {"0,0": unit("main"), "3,3": unit("tank")}
    enemy = {"0,0": unit("wind"), "3,3": unit("tank")}
    hazards = field(own, enemy)
    assert hazards.airborne[INDEX["0,0"]] and not hazards.airborne[INDEX["0,6"]]
    ranked = shortlist(own, enemy, ROLES)
    assert ranked[0].board.get("0,0") != unit("main")
    assert all(sorted(u.apiName for u in row.board.values()) == ["main", "tank"] for row in ranked)


def test_dive_baits_with_tank_and_protects_main_carry():
    own = {"0,0": unit("main"), "0,6": unit("tank")}
    enemy = {"0,6": unit("assassin")}
    model = Opening(own, enemy, ROLES)
    cells = tuple(INDEX[c] for c in model.own)
    assert model.field(cells).dive[INDEX["0,0"]] > model.field(cells).dive[INDEX["0,6"]]
    assert model.score(cells[::-1]) > model.score(cells)
    assert shortlist(own, enemy, ROLES)[0].board.get("0,0") != unit("main")


def test_tank_takes_opening_focus():
    own = {"3,3": unit("tank"), "0,3": unit("main")}
    enemy = {"3,3": unit("tank"), "3,4": unit("laser")}
    model = Opening(own, enemy, ROLES)
    cells = tuple(INDEX[c] for c in model.own)
    hazards = model.field(cells)
    assert hazards.focus[INDEX["3,3"]] == 4
    assert not hazards.focus[INDEX["0,3"]]
    assert model.score(cells) > model.score(cells[::-1])


@pytest.mark.parametrize("attacker,pattern", [("laser", "line"), ("caster", "cone")])
def test_diagonal_dodges_skill_and_axial_is_staggered(attacker, pattern):
    own = {"3,0": unit("tank"), "0,0": unit("main")}
    enemy = {"3,6": unit(attacker)}
    model = Opening(own, enemy, ROLES)
    cells = tuple(INDEX[c] for c in model.own)
    heat = getattr(model.field(cells), pattern)
    choices = [c for c in range(7) if heat[c] == 0]
    assert any(heat) and choices
    assert model.score((choices[-1], cells[1])) >= model.score(cells)
    assert axial(0, 0) == (0, 0) and axial(2, 0) == (-1, 2)


def test_adjacent_aura_rewards_carry_and_keeps_unit_count():
    own = {"0,0": unit("main"), "0,1": unit("support")}
    model = Opening(own, {}, ROLES)
    assert model.score((0, 1)) > model.score((0, 6))
    ranked = shortlist(own, {}, ROLES)
    assert 1 <= len(ranked) <= 5 and all(len(row.board) == 2 for row in ranked)


@pytest.mark.parametrize("matrix,weights,value", [
    (((.9,.2),(.2,.9)), (.5,.5), .55),
    (((.4,.6),(.2,.3)), (1,0), .4),
    (((1,0,0),(0,1,0),(0,0,1)), (1/3,1/3,1/3), 1/3),
    (((.8,.2),(.2,.8),(.45,.45)), (.5,.5,0), .5),
])
def test_finals_exact_maximin(matrix, weights, value):
    actual, guarantee = maximin(matrix)
    assert sum(actual) == pytest.approx(1)
    assert actual == pytest.approx(weights)
    assert guarantee == pytest.approx(value)
    assert all(sum(p * row[j] for p, row in zip(actual, matrix, strict=True)) >= guarantee - 1e-8
               for j in range(len(matrix[0])))


def test_finals_uses_mirrors_and_payoff_matrix_and_is_under_budget():
    own = board({"3,3": "tank", "0,0": "main", "1,3": "support", "2,0": "caster",
                 "0,5": "laser", "2,6": "assassin", "3,5": "wind"})
    enemy = board({"3,2": "tank", "0,0": "main", "2,3": "support", "0,1": "caster",
                   "1,3": "laser", "0,6": "assassin", "1,1": "wind"})
    variants = opponent_variants(enemy.units)
    assert 2 <= len(variants) <= 4
    planner = PositioningPlanner(ROLES)
    spatial, exact = [], []
    for _ in range(18):
        start = perf_counter()
        shortlist(own.units, enemy.units, ROLES)
        spatial.append((perf_counter() - start) * 1000)
        start = perf_counter()
        result = planner.solve(own, enemy, finals=True)
        exact.append((perf_counter() - start) * 1000)
    coarse, end_to_end = (quantiles(samples, n=20)[18] for samples in (spatial, exact))
    print(f"positioning 7v7 finals 18 runs coarse_p95={coarse:.3f}ms full_p95={end_to_end:.3f}ms")
    assert coarse < 5 and end_to_end < 150
    assert 2 <= len(result.matrix) <= 6
    assert all(len(values) == len(variants) for values in result.matrix)
    assert len(result.weights) == len(result.matrix)
    assert result.probability == pytest.approx(maximin(result.matrix)[1])


def test_tick_deadline_falls_back_to_position_proxy():
    class Slow:
        def evaluate_batch(self, pairs):
            sleep(.22)
            return tuple(CombatEstimate(backend=Backend.TICK, win_probability=.99) for _ in pairs)

    planner = PositioningPlanner(ROLES, CombatEvaluator({Backend.TICK: Slow()}))
    try:
        start = perf_counter()
        result = planner.solve(board({"0,0":"main","3,3":"tank"}), board({"0,0":"wind"}), finals=True)
        assert result.backend == Backend.POSITION_PROXY
        assert perf_counter() - start < .15
    finally:
        planner.close()


def test_real_tick_evaluates_candidate_boards_without_cross_season():
    from adapters.tft_pc.goat_bridge import GoatBridge, GoatTickBackend

    root = Path(__file__).resolve().parents[1]
    source = root / "runs/step2-goat-source/src"
    cache = root / "runs/step1-set19"
    if not source.is_dir() or not (cache / "communitydragon-reference.json").is_file():
        pytest.skip("the real Set 18 cache and pinned TFT_GOAT are required")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        bridge = GoatBridge(root / "core/dsl/rules/set18-16.23.json", cache / "communitydragon-reference.json",
                            cache / "sources/communitydragon/en_us.json")
        api = list(bridge.tiers)[:6]
        own = board({"0,0": api[0], "3,2": api[1], "3,4": api[2]})
        enemy = board({"0,0": api[3], "3,3": api[4], "0,6": api[5]})
        planner = PositioningPlanner({}, CombatEvaluator({Backend.TICK: GoatTickBackend(bridge, trials=2)}))
        try:
            begin = perf_counter()
            result = planner.solve(own, enemy)
            elapsed = (perf_counter() - begin) * 1000
            print(f"positioning real GOAT 3v3 candidates={len(result.matrix)} mode={result.backend} elapsed={elapsed:.3f}ms")
            assert result.backend == Backend.TICK
            assert elapsed < 150
        finally:
            planner.close()


def test_scout_cache_refresh_replans_and_honors_double_lock():
    class Planner:
        calls = []
        def solve(self, own, enemy, *, finals, draw=None):
            self.calls.append((enemy.units, finals))
            layout = {f"{cell[0]},{6 - int(cell[-1])}": u for cell, u in own.units.items()}
            return PositioningResult(layout, "right", (.5,.5), .6, ((.8,.4),(.4,.8)), Backend.TICK)

    service = ScoutPositioning(Planner(), 18)
    state = GameState(state_epoch=0, timestamp_ms=0, fsm_state=FsmState.PREP_HOME, prep_seconds_left=20,
                      board={"0,0": unit("main"), "3,0": unit("tank")}, alive_opponents=("enemy",))
    assert "[1]" in service.advise(state, {"enemy":1}).tip
    wall = ScreenFirewall()
    wall.state = state
    observation = Observation(FsmState.PREP_SCOUTING, scouted_id="enemy", fields={"board":{"0,0":unit("wind")}})
    scouted = wall.observe(observation, 500)
    assert service.advise(scouted, {"enemy":1}).layout["0,6"].apiName == "main"
    same = wall.observe(observation, 520)
    assert same.state_epoch == scouted.state_epoch
    service.advise(same, {"enemy":1})
    refreshed = wall.observe(Observation(FsmState.PREP_SCOUTING, scouted_id="enemy",
                                       fields={"board":{"0,6":unit("wind")}}), 550)
    service.advise(refreshed, {"enemy":1})
    assert len(service.planner.calls) == 2 and all(finals for _, finals in service.planner.calls)
    for seconds in (11, 4):
        locked = refreshed.model_copy(update={"prep_seconds_left": seconds})
        assert not service.advise(locked, {"enemy":1}).layout


def test_cached_scout_uses_elapsed_home_countdown_for_time_locks():
    class Planner:
        def solve(self, own, enemy, *, finals, draw=None):
            return PositioningResult({"0,1": own.units["0,0"], "3,1": own.units["3,0"]}, "right",
                                     (1,), .7, ((.7,),), Backend.POSITION_PROXY)
    state = GameState(state_epoch=3, timestamp_ms=2000, fsm_state=FsmState.PREP_SCOUTING,
                      prep_seconds_left=13, prep_timer_observed_ms=1000, scouted_opponent="enemy",
                      board={"0,0": unit("main"), "3,0": unit("tank")},
                      opponent_cache={"enemy": OpponentSnapshot(state_epoch=1, timestamp_ms=1800,
                                                                 board={"2,2": unit("wind")})})
    service = ScoutPositioning(Planner(), 18)
    assert service.advise(state, {"enemy": 1}).layout
    assert not service.advise(state.model_copy(update={"timestamp_ms": 2100}), {"enemy": 1}).layout


def test_refinement_calls_multiple_combat_batches_concurrently():
    from threading import Barrier, Lock, get_ident
    gate = Barrier(2, timeout=1)
    mutex = Lock()
    workers = set()
    class Engine:
        def evaluate_batch(self, pairs):
            with mutex:
                first_two = len(workers) < 2 and get_ident() not in workers
                workers.add(get_ident())
            if first_two:
                gate.wait()
            return tuple(CombatEstimate(backend=Backend.TICK, win_probability=.7) for _ in pairs)
    planner = PositioningPlanner(ROLES, CombatEvaluator({Backend.TICK: Engine()}))
    try:
        result = planner.solve(board({"0,0": "main", "3,2": "tank"}), board({"0,0": "wind"}))
        assert result.backend == Backend.TICK and len(workers) >= 2
    finally:
        planner.close()
