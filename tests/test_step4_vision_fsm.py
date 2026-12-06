import pytest

from adapters.tft_pc.vision_pipeline import Observation, Regions, ScreenFirewall, ShopDeltaTracker, shop_delta
from core.schema.models import FsmState, UnitSnapshot


@pytest.mark.parametrize("phase", list(FsmState))
def test_all_eight_states_and_scout_isolation(phase):
    firewall = ScreenFirewall()
    unit = UnitSnapshot(apiName="local")
    other = UnitSnapshot(apiName="other")
    firewall.observe(Observation(FsmState.PREP_HOME, home_badge=True, fields={"gold": 20, "board": {"0,0": unit}}), 1)
    state = firewall.observe(Observation(phase, home_badge=phase == FsmState.PREP_HOME,
                                         scouted_id="rival", fields={"gold": 99, "board": {"0,0": other}}), 2)
    assert state.fsm_state == phase
    if phase != FsmState.PREP_HOME:
        assert state.gold == 20 and state.board == {"0,0": unit}
    if phase == FsmState.PREP_SCOUTING:
        assert state.opponent_cache["rival"].board == {"0,0": other}


def test_rois_and_shop_delta():
    assert Regions().pixels("gold", 960, 540) == ((435, 442, 460, 455),)
    tracker = ScreenFirewall()
    before = tracker.observe(Observation(FsmState.PREP_HOME, True,
                             fields={"gold": 13, "shop": ("x", None, None, None, None)}), 10)
    after = tracker.observe(Observation(FsmState.PREP_HOME, True,
                            fields={"gold": 6, "shop": (None,) * 5,
                                    "bench": (UnitSnapshot(apiName="x"),) + (None,) * 8}), 410)
    assert shop_delta(before, after, {"x": 7}).bench_slot == 0
    tracker_live = ShopDeltaTracker({"x": 7})
    assert tracker_live.observe(before) is None
    assert tracker_live.observe(after).api_name == "x"
    assert tracker_live.observe(after.model_copy(update={"timestamp_ms": 411})) is None
    assert shop_delta(before, after, {"x": 5}) is None
    assert shop_delta(before, after.model_copy(update={"timestamp_ms": 411}), {"x": 7}) is None
    assert tracker.observe(Observation(FsmState.PREP_HOME, True, True, "enemy", {"gold": 100}), 411).gold == 6
