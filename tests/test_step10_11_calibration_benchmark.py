from pathlib import Path
import json
import sqlite3

import numpy as np
import pytest

from pipelines.combat_dataset import build_datasets, hud_combat, records
from pipelines.eval_benchmark import markdown, summarize
from pipelines.train_combat_cal import rank_auc


def outcome(game, stage_round="3-2", *, victory=False):
    return {"kind":"combat", "match_id":game, "stage_round":stage_round, "stage":3,
            "actual_win":victory, "actual_hp_loss":0 if victory else 8, "hp_before":25,
            "hp_after":25 if victory else 17, "enemy_initial":3,
            "board_a":{}, "board_b":{}, "baselines":{"A":[.4,8,3], "C":[.5,8,3]}}


def test_physically_verified_refinery_and_sqlite_split_stays_match_isolated(tmp_path):
    a = outcome("one")
    b = outcome("two", victory=True)
    missing = outcome("three") | {"baselines":{}}
    impossible = outcome("four") | {"actual_hp_loss":31}
    refinery = tmp_path / "events.jsonl"
    refinery.write_text("".join(json.dumps(row) + "\n" for row in (a, missing, impossible)), encoding="utf-8")
    hud = tmp_path / "telemetry.sqlite"
    with sqlite3.connect(hud) as db:
        db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, payload TEXT)")
        db.executemany("INSERT INTO events(payload) VALUES (?)", [(json.dumps(row),) for row in (a,b)])
    assert list(records(hud)) == [a,b]
    (train, val), stats = build_datasets([refinery], [hud], "A")
    assert tuple(sorted((len(train[0]), len(val[0])))) == (1,1)
    assert {int(train[1][0,0]), int(val[1][0,0])} == {0,1}
    assert stats == {"missing_features":1,"invalid":1,"train_games":1,"validation_games":1}


def test_raw_hud_records_build_realistic_verified_outcome():
    def log(t, phase, hp, **other):
        return {"match_id":"shared", "session_id":"capture", "set_number":19,
                "state":{"fsm_state":phase, "stage_round":"3-2", "hp":hp, "timestamp_ms":t, "board":{}, **other}}
    feed = [log(0,"PREP_HOME",25),log(1,"COMBAT_HOME",25,rival_board={"0,0":{}, "0,1":{}, "0,2":{}}),
            log(200,"COMBAT_HOME",25,combat_won=False),log(1000,"PREP_HOME",23),log(2900,"PREP_HOME",17)]
    actual, = hud_combat(feed, source_name="hud")
    assert actual["match_id"] == "shared" and actual["set_number"] == 19
    assert actual["actual_hp_loss"] == 8 and actual["stage"] == 3


def test_tied_auc_and_missing_classes():
    assert rank_auc([.1,.2,.2,.8],[0,0,1,1]) == pytest.approx(.875)
    assert rank_auc(np.arange(3), [1,1,1]) is None


def test_three_tier_report_and_missing_input():
    report = summarize(
        [{"kind":"augment", "label":"y", "predictions":["x","y"]}, {"kind":"positioning","label":"miss"}],
        {"games":10,"policies":{"planner":{"avp":3.,"top_four":.6}},
         "paired_vs":{"random":{"mean_placement_gain":1., "approx_95_ci":[.8,1.2]}}},
        [{"kind":"hud_frame_rate","fps":59.9},{"kind":"hud_latency","latency_ms":3.},
         {"backend":"A", "actual_hp_loss":3, "predicted_hp_loss":5},
         {"backend":"A", "actual_hp_loss":3, "predicted_hp_loss":1}])
    assert report["L1"]["annotated"] == 2 and report["L1"]["top3"] == 1
    assert report["L2"]["paired_vs"]["random"]["significant_at_0_01"]
    l3 = report["L3"]
    assert l3["fps_mean"] == 59.9 and l3["latency_p95_ms"] == 3 and l3["hp_mae"] == 2
    assert l3["residuals"]["A"]["drift_late_minus_early"] == -4
    assert "L3" in markdown(report | {"dummy":False})
    assert summarize()["L1"] is None
