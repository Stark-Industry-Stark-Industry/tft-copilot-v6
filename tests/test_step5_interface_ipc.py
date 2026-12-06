import json
import sqlite3
from functools import partial
from queue import Empty
from time import sleep

from adapters.tft_pc.hud import reflex, run_overlay
from core.interface.ipc import Hysteresis, RenderMessage, accept_epoch, run_processes
from core.interface.telemetry import Telemetry
from core.schema.models import AtomicAction, FsmState, GameState, RenderCmd


def frames():
    yield GameState(state_epoch=1, timestamp_ms=5, fsm_state=FsmState.PREP_HOME, gold=30, hp=60)
    sleep(.15)
    yield GameState(state_epoch=2, timestamp_ms=10, fsm_state=FsmState.COMBAT_HOME, gold=30, hp=59)


def slow(state):
    sleep(.22)
    return RenderCmd(state_epoch=state.state_epoch, rationale_zh=("检查", "当前结果"))


def journal_sink(channel, epoch, stop, done, *, output):
    with Telemetry(output) as journal:
        while not stop.is_set():
            try:
                message = channel.get(timeout=.07)
            except Empty:
                if done.is_set():
                    break
                continue
            if accept_epoch(message.command, epoch.value):
                journal.record(message)


def test_three_spawned_processes_drop_stale_and_persist(tmp_path):
    run_processes(frames, reflex, slow, partial(journal_sink, output=tmp_path), timeout=10)
    rows = [json.loads(line) for line in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["slow"] and row["state"]["state_epoch"] == 2 for row in rows)
    assert not any(row["slow"] and row["state"]["state_epoch"] == 1 for row in rows)
    assert all(row["state"]["state_epoch"] == row["command"]["state_epoch"] for row in rows)
    with sqlite3.connect(tmp_path / "telemetry.sqlite") as db:
        assert [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")] == rows


def test_hysteresis_resists_transient_updates_and_bypasses_guardrails():
    state = next(frames())
    a = RenderMessage(state, RenderCmd(state_epoch=1))
    b = RenderMessage(state, RenderCmd(state_epoch=1, atomic_next_action=AtomicAction(action="A", text_zh="买卡")))
    c = RenderMessage(state, RenderCmd(state_epoch=1, guardrail_alerts=("LOCK_BOARD",)))
    gate = Hysteresis(100)
    assert gate.update(a, 0) == a and gate.update(b, 30) == a
    assert gate.update(b, 132) == b and gate.update(c, 134) == c
    assert not accept_epoch(b.command, 2)


def test_qt_hud_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    run_processes(frames, reflex, slow,
                  partial(run_overlay, telemetry=tmp_path, require_affinity=False), timeout=12)
    rows = (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8")
    assert '"COMBAT_HOME"' in rows and '"检查"' in rows



def test_all_five_guardrail_conditions_fire():
    from core.interface.guardrails import preparation_guardrails
    from core.schema.models import ItemSnapshot, UnitSnapshot
    bench = tuple(UnitSnapshot(apiName=api) for api in "aabcdefxy")
    state = GameState(state_epoch=9, timestamp_ms=1, fsm_state=FsmState.PREP_HOME,
                      stage_round="4-1", gold=28, hp=25, level=8, prep_seconds_left=16, bench=bench,
                      shop=("a", None, None, None, None), board={"0,0": UnitSnapshot(apiName="a")},
                      item_bench=tuple(ItemSnapshot(apiName="item") for _ in range(4)))
    alerts, action = preparation_guardrails(state, prices={"a": 2, "c": 3}, priorities={"a"}, components={"item"})
    assert set(alerts) == {"INTEREST_SELL", "UNDERFIELD", "SLAM_LOW_HP", "DIRECT_UPGRADE", "TEMPO_4-1"}
    assert action.action == "DIRECT_UPGRADE"
