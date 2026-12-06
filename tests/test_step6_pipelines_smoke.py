import json
import subprocess
import sys

import numpy as np
import onnxruntime as ort

from pipelines.video_refinery import LabelFrame, Quality, VideoRefinery, valid_hp_loss
from core.schema.models import FsmState, GameState, UnitSnapshot


def record(t, *, shop=None, gold=10, bought=False, quality=None):
    unit = UnitSnapshot(apiName="A") if bought else None
    state = GameState(state_epoch=t, timestamp_ms=t, fsm_state=FsmState.PREP_HOME, stage_round="3-2", gold=gold,
                      shop=shop or (None,) * 5, bench=(unit,) + (None,) * 8)
    return LabelFrame(state, quality or Quality(1920, 1080, (.99,.97,.98)))


def test_refinery_bijection_and_quality_gates():
    before = record(5, shop=("A", "B", None, None, None))
    clean = record(400, shop=(None, "B", None, None, None), gold=3, bought=True)
    assert VideoRefinery({"A": 7}).extract([before, clean]) == [
        {"kind": "prototype", "timestamp_ms": 400, "champion": "A", "star": 1, "bench_slot": 0}]
    assert VideoRefinery({"A": 7}).extract([before, record(400, gold=3, bought=True)]) == []
    dim = Quality(1920, 1080, (.99,.45,.98))
    blocked = LabelFrame(clean.state, dim)
    assert VideoRefinery({"A": 7}).extract([before, blocked]) == []
    assert VideoRefinery({"A": 7}).extract([before, record(406, shop=clean.state.shop, gold=3, bought=True)]) == []
    assert valid_hp_loss(3, 63, 53, False, 5)
    assert not valid_hp_loss(3, 63, 50, False, 5)
    assert valid_hp_loss(3, 3, 0, False, 5)
    assert not valid_hp_loss(3, 63, 62, True, 5)


def command(*args):
    completed = subprocess.run([sys.executable, "-m", *args], text=True, capture_output=True, timeout=65)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def test_both_cpu_one_epoch_onnx_exports_resume_and_benchmark(tmp_path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    for module, task, shape, classes in (("train_3d_proto", "proto3d", (2, 3, 24, 24), 3),
                                          ("train_combat_cal", "combat_cal", (2, 6), 2)):
        root = tmp_path / task
        args = [f"pipelines.{module}", "--dummy", "--device", "cpu", "--output", str(root)]
        command(*args, "--epochs", "1")
        session = ort.InferenceSession(str(root / f"{task}.onnx"), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        output = session.run(None, {"input": np.zeros(shape, dtype=np.float32)})[0]
        assert output.shape == (2, classes) and np.isfinite(output).all()
        if task == "proto3d":
            command(*args, "--epochs", "2", "--resume", str(root / f"{task}.pt"))
            assert json.loads((root / f"{task}.json").read_bytes())["epoch"] == 2
    report = tmp_path / "metrics.json"
    command("pipelines.eval_benchmark", "--dummy", "--output", str(report))
    assert json.loads(report.read_bytes())["L3"]["hp_mae"] == 2



def test_refinery_uses_combat_evidence_after_hp_projectile_and_preserves_position_label():
    board = {"1,0": UnitSnapshot(apiName="A")}
    enemy = {"1,1": UnitSnapshot(apiName="B"), "2,1": UnitSnapshot(apiName="C")}
    quality = Quality(1920, 1080, (.95, .96))

    def sample(t, phase, hp, result=None):
        state = GameState(state_epoch=t, timestamp_ms=t, fsm_state=phase, stage_round="5-1", hp=hp, board=board)
        return LabelFrame(state, quality, rival_board=enemy, combat_won=result, baseline_features=(0, 11))

    sequence = [sample(1000, FsmState.PREP_HOME, 32), sample(1400, FsmState.COMBAT_HOME, 32),
                sample(2500, FsmState.COMBAT_HOME, 32, False), sample(3000, FsmState.PREP_HOME, 32),
                sample(4800, FsmState.PREP_HOME, 20)]
    events = VideoRefinery({}).extract(sequence)
    assert [r["kind"] for r in events] == ["positioning", "combat"]
    assert events[-1]["actual_hp_loss"] == 12 and not events[-1]["actual_win"]
