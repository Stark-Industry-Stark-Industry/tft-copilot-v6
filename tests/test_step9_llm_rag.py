from threading import Event
from time import monotonic, sleep

import pytest

from core.planner.strategy_llm import StrategyCalls, build_request, validate_advice
from core.schema.models import FsmState, GameState, UnitSnapshot


def request(epoch=10, stage="2-1"):
    catalog = {"champions": {"A": {"stats": {"damage": 40}, "zh_cn": {
        "raw_description": "@Damage@", "description": "40", "variables": {"Damage": 40}}}},
        "augments": {api: {"zh_cn": {"raw_description": api}} for api in ("X","Y","Z")}}
    state = GameState(state_epoch=epoch, timestamp_ms=3, fsm_state=FsmState.AUGMENT_PICK,
                      stage_round=stage, board={"0,0": UnitSnapshot(apiName="A")})
    return build_request(state, catalog, offered=("X","Y","Z"), scores={"Y":4}, heat={"A":.2})


def test_exact_context_and_whitelist_rejects_other_champion_or_augment():
    value = request()
    assert request(stage="2-3") is None
    assert value.context["champions"]["A"]["tooltip"]["variables"]["Damage"] == 40
    assert value.context["augments"]["Y"]["symbolic_value"] == 4
    assert value.context["contested_heat"] == {"A": .2}
    assert value.fallback.chosen_augment == "Y"
    legal = value.fallback.model_dump() | {"keep": ("A",), "chosen_augment": "X"}
    assert validate_advice(value, legal).chosen_augment == "X"
    for changes in ({"chosen_augment":"TFT_Fake"}, {"keep":("DA_Fake",)}, {"pivot_comp":("DA_Fake",)}):
        with pytest.raises(ValueError):
            validate_advice(value, legal | changes)


def test_timeout_fallback_is_nonblocking_and_rejects_late_result():
    entered, released = Event(), Event()
    clock = [0.]
    value = request()
    def transport(*_):
        entered.set()
        released.wait(3)
        return value.fallback.model_dump() | {"chosen_augment": "Z"}
    calls = StrategyCalls(transport, clock=lambda: clock[0])
    try:
        start = monotonic()
        assert calls.start(value).chosen_augment == "Y"
        assert monotonic() - start < .1
        assert entered.wait(1)
        clock[0] = 2.99
        assert calls.poll(10) is None
        clock[0] = 3
        assert calls.poll(10).chosen_augment == "Y"
        assert calls.poll(10) is None
    finally:
        released.set()


def test_network_failure_and_stale_epoch_are_discarded():
    def fail(*_):
        raise OSError("offline")
    service = StrategyCalls(fail)
    value = request()
    assert service.start(value) == value.fallback
    deadline = monotonic() + 1
    while monotonic() < deadline:
        response = service.poll(10)
        if response is not None:
            break
        sleep(.005)
    assert response == value.fallback
    stale = StrategyCalls(lambda *_: value.fallback.model_dump())
    stale.start(value)
    assert stale.poll(11) is None and stale.poll(10) is None


def test_pivot_threshold_and_precise_stage_gate():
    catalog = {"champions": {"A": {}, "B": {}}, "augments": {}}
    state = GameState(state_epoch=2, timestamp_ms=2, fsm_state=FsmState.PREP_HOME,
                      stage_round="5-1", prep_seconds_left=12)
    assert build_request(state, catalog, pivot=("A", "B"), pivot_gain=.119) is None
    assert build_request(state.model_copy(update={"prep_seconds_left": 11}), catalog,
                         pivot=("A", "B"), pivot_gain=.5) is None
    assert build_request(state, catalog, pivot=("A", "B"), pivot_gain=.12).kind == "pivot"


def test_valid_strategy_does_not_revert_on_repeated_frames():
    value = request()
    service = StrategyCalls(lambda *_: value.fallback.model_dump() | {"chosen_augment": "Z"})
    assert service.start(value).chosen_augment == "Y"
    deadline = monotonic() + 1
    response = None
    while monotonic() < deadline and response is None:
        response = service.poll(value.epoch)
        sleep(.001)
    assert response is not None and response.chosen_augment == "Z"
    assert service.start(value).chosen_augment == "Z"
    assert service.calls == 1
    with pytest.raises(ValueError, match="unrecognized"):
        validate_advice(value, value.fallback.model_dump() | {"rationale_zh": ("先选 DA_Fake。", "保留当前阵容。")})
