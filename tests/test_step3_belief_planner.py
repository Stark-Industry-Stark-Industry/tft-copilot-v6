from time import perf_counter

import pytest

from core.belief import ComponentBag, MatchPool, hypergeometric
from core.planner import decide, discard_queue, equipment_pairs, pivot_gate, upgrade_probability
from core.schema.models import FsmState, GameState, ItemSnapshot, ItemSource, PivotStage, UnitSnapshot


def test_any_elimination_clears_everyones_exemptions():
    tracker = MatchPool()
    tracker.observe("abcde")
    tracker.fought("a", "b")
    tracker.fought("c", "d")
    assert "b" not in tracker.probabilities("a")
    assert tracker.probabilities("a", ["b"]) == {"b": 1}
    tracker.observe("abcd")
    assert "b" in tracker.probabilities("a") and "d" in tracker.probabilities("c")


@pytest.mark.parametrize("source", list(ItemSource))
def test_only_distinct_orb_events_consume_from_bag(source):
    components = tuple("abcdefgh")
    bag = ComponentBag(components)
    before = bag.posterior()
    for _ in range(2):
        bag.drop("one", ItemSnapshot(apiName="a", source=source))
    assert bag.posterior()[0] == pytest.approx(0 if source == ItemSource.PVE_ORB else before[0])


@pytest.mark.parametrize("draws", range(8))
def test_finite_population_expected_value(draws):
    result = hypergeometric(7, 3, draws)
    assert sum(result.values()) == pytest.approx(1)
    assert sum(k * v for k, v in result.items()) == pytest.approx(3 * draws / 7)


@pytest.mark.parametrize("owned", range(3))
@pytest.mark.parametrize("copies", range(3))
def test_upgrades_with_no_rolls_use_copies(owned, copies):
    assert upgrade_probability(.2, 0, owned, copies) == float(owned + copies >= 3)


@pytest.mark.parametrize("seconds", [0, 4, 5, 11, 12, 15, 22, None])
def test_pivot_and_position_time_locks(seconds):
    assert pivot_gate(seconds, prepared=True, requested=True) == (
        PivotStage.COMMIT_PIVOT if seconds is not None and seconds >= 15 else PivotStage.PREPARE)
    state = GameState(state_epoch=1, timestamp_ms=0, fsm_state=FsmState.PREP_HOME,
                      prep_seconds_left=seconds, gold=29, hp=19)
    result = decide(state)
    assert ("LOCK_BOARD" in result.guardrail_alerts) == (seconds is not None and seconds < 5)


def test_non_greedy_equipment_pairing_and_full_bench():
    value, pairs, ranking = equipment_pairs(tuple("abcd"), {("a","b"): 9, ("a","c"): 8, ("b","d"): 8},
                                            dict.fromkeys("abcd", .25), hp=30, stage=4)
    assert set(pairs) == {(0, 2), (1, 3)} and value > 16 and len(ranking) == 4
    bench = tuple(UnitSnapshot(apiName=api) for api in "aabcdefg")
    state = GameState(state_epoch=1, timestamp_ms=0, fsm_state=FsmState.PREP_HOME,
                      bench=bench + (UnitSnapshot(apiName="h", items=("item",)),))
    assert discard_queue(state, "a", ("b",))[0] == 3


def test_turn_decision_latency():
    state = GameState(state_epoch=1, timestamp_ms=0, fsm_state=FsmState.PREP_HOME,
                      prep_seconds_left=22, gold=72, hp=27, stage_round="4-2")
    started = perf_counter()
    assert decide(state, p=.137, level_cost=28).atomic_next_action
    assert perf_counter() - started < .2



def test_pivot_commit_requires_similar_strength_when_hp_is_low():
    assert pivot_gate(20, prepared=True, requested=True, current_win=.8, pivot_win=.74, hp=10) == PivotStage.PREPARE
    assert pivot_gate(20, prepared=True, requested=True, current_win=.8, pivot_win=.79, hp=10) == PivotStage.COMMIT_PIVOT


def test_pve_bag_refills_once_each_phase():
    bag = ComponentBag(tuple("abcdefgh"))
    bag.drop("first", ItemSnapshot(apiName="a", source=ItemSource.PVE_ORB))
    assert bag.posterior()[0] == 0
    bag.advance_pve_phase(2)
    bag.advance_pve_phase(2)
    assert bag.posterior()[0] == pytest.approx(1 / 15)
