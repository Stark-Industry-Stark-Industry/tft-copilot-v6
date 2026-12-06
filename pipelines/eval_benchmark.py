"""Summarize L1 decision agreement, L2 arena placements, and L3 combat calibration."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import json


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def summarize(l1=None, l2=None, l3=None):
    result = {}
    if l1 is not None:
        eligible = [row for row in l1 if "label" in row and row.get("predictions")]
        result["L1"] = {"samples": len(eligible),
                        "top1": mean(row["label"] == row["predictions"][0] for row in eligible) if eligible else None,
                        "top3": mean(row["label"] in row["predictions"][:3] for row in eligible) if eligible else None}
    if l2 is not None:
        result["L2"] = l2
    if l3 is not None:
        outcomes = [row for row in l3 if "actual_hp_loss" in row and "predicted_hp_loss" in row]
        alerts = Counter(alert for row in l3 for alert in row.get("command", {}).get("guardrail_alerts", ()))
        result["L3"] = {"samples": len(outcomes), "guardrails": dict(alerts),
                        "hp_mae": mean(abs(r["actual_hp_loss"] - r["predicted_hp_loss"]) for r in outcomes)
                        if outcomes else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1", type=Path)
    parser.add_argument("--l2", type=Path)
    parser.add_argument("--l3", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args()
    if args.dummy:
        if args.l1 or args.l2 or args.l3:
            parser.error("--dummy cannot be mixed with real inputs")
        result = summarize([{"label": "chosen", "predictions": ["other", "chosen"]}],
                           {"games": 1, "policies": {"planner": {"avp": 2, "top_four": 1}}},
                           [{"actual_hp_loss": 4, "predicted_hp_loss": 6}])
    else:
        if not (args.l1 or args.l2 or args.l3):
            parser.error("provide at least one of --l1, --l2, --l3")
        result = summarize(_jsonl(args.l1) if args.l1 else None,
                           json.loads(args.l2.read_bytes()) if args.l2 else None,
                           _jsonl(args.l3) if args.l3 else None)
    result["dummy"] = args.dummy
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
