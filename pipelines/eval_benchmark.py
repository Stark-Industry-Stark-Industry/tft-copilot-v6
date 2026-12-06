"""Generate a reproducible three-tier JSON and Markdown evaluation report."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from .combat_dataset import records


def _pct(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def l1_measure(items):
    groups = defaultdict(lambda: [0, 0, 0])
    seen = 0
    for row in items:
        if "label" not in row:
            continue
        seen += 1
        predictions = row.get("predictions") or ()
        if not predictions:
            continue
        group = groups[row.get("kind", "decision")]
        group[0] += 1
        group[1] += row["label"] == predictions[0]
        group[2] += row["label"] in predictions[:3]

    def pack(values):
        count, top1, top3 = values
        return {"samples": count, "top1": top1 / count if count else None, "top3": top3 / count if count else None}

    totals = tuple(map(sum, zip(*groups.values()))) if groups else (0, 0, 0)
    return {"annotated": seen, **pack(totals), "by_kind": {kind: pack(values) for kind, values in groups.items()}}


def l2_measure(data):
    from scipy.stats import t

    games = data["games"]
    comparisons = {}
    for name, original in data.get("paired_vs", {}).items():
        item = dict(original)
        if "p_value" not in item:
            bounds = item.get("approx_95_ci")
            gap = item["mean_placement_gain"]
            if games < 2 or bounds is None:
                p = None
            else:
                standard_error = (bounds[1] - bounds[0]) / 3.92
                p = float(2 * t.sf(abs(gap) / standard_error, games - 1)) if standard_error else (1. if gap == 0 else 0.)
            item["p_value"] = p
        item["significant_at_0_01"] = item["p_value"] is not None and item["p_value"] < .01
        item["statistical_unit"] = "lobby"
        comparisons[name] = item
    return data | {"paired_vs": comparisons}


def l3_measure(rows):
    fps, delays, errors = [], [], defaultdict(list)
    alerts = Counter()
    for row in rows:
        kind = row.get("kind")
        if kind == "hud_frame_rate" and (metric := row.get("fps")) is not None:
            fps.append(metric)
        if kind == "hud_latency" and (metric := row.get("latency_ms")) is not None:
            delays.append(metric)
        if "actual_hp_loss" in row and "predicted_hp_loss" in row:
            errors[row.get("backend", "unspecified")].append(row["predicted_hp_loss"] - row["actual_hp_loss"])
        alerts.update(row.get("command", {}).get("guardrail_alerts", ()))
    grouped = {}
    for backend, values in errors.items():
        width = len(values) // 2
        grouped[backend] = {"samples": len(values), "mae": mean(abs(value) for value in values),
                            "signed_bias": mean(values),
                            "drift_late_minus_early": mean(values[-width:]) - mean(values[:width]) if width else None}
    all_errors = [value for values in errors.values() for value in values]
    return {"samples": len(all_errors), "hp_mae": mean(map(abs, all_errors)) if all_errors else None,
            "guardrails": dict(alerts), "fps_windows": len(fps), "fps_mean": mean(fps) if fps else None,
            "fps_p05": _pct(fps, .05), "latency_samples": len(delays),
            "latency_mean_ms": mean(delays) if delays else None, "latency_p95_ms": _pct(delays, .95),
            "latency_scope": "decision publication to HUD receipt", "residuals": grouped}


def summarize(l1=None, l2=None, l3=None):
    return {"L1": l1_measure(l1) if l1 is not None else None,
            "L2": l2_measure(l2) if l2 is not None else None,
            "L3": l3_measure(l3) if l3 is not None else None}


def _display(number):
    return "—" if number is None else f"{number:.4f}"


def markdown(report):
    lines = ["# TFT Copilot L1–L3 评测", "", f"数据模式　{'模拟冒烟' if report['dummy'] else '观测数据'}", ""]
    l1, l2, l3 = (report[key] for key in ("L1", "L2", "L3"))
    lines += ["## L1 王者关键帧", ""]
    if l1 is not None:
        lines += ["| 样本 | Top-1 | Top-3 |", "| --- | --- | --- |",
                  f"| {l1['samples']} / {l1['annotated']} | {_display(l1['top1'])} | {_display(l1['top3'])} |"]
        for kind, row in sorted(l1["by_kind"].items()):
            lines.append(f"| {kind} · {row['samples']} | {_display(row['top1'])} | {_display(row['top3'])} |")
    else:
        lines.append("待提供可核验的关键帧标注。")
    lines += ["", "## L2 八人无头沙盒", ""]
    if l2 is not None:
        lines += [f"对局数为 {l2['games']}。", "", "| 策略 | AVP | 前四率 | 吃鸡率 |", "| --- | --- | --- | --- |"]
        lines.extend(f"| {name} | {_display(row.get('avp'))} | {_display(row.get('top_four'))} | {_display(row.get('win'))} |"
                     for name, row in l2["policies"].items())
        lines += ["", "| 相对基线 | 同局平均名次增益 | 双侧 p |", "| --- | --- | --- |"]
        lines.extend(f"| {name} | {_display(row['mean_placement_gain'])} | {_display(row['p_value'])} |"
                     for name, row in l2["paired_vs"].items())
    else:
        lines.append("待提供沙盒对照结果。")
    lines += ["", "## L3 实盘遥测", ""]
    if l3 is not None:
        lines += [f"平均渲染帧率 {_display(l3['fps_mean'])}。决策发布到 HUD 接收 P95 {_display(l3['latency_p95_ms'])} ms。"
                  f"掉血 MAE {_display(l3['hp_mae'])}，有结果样本 {l3['samples']} 条。", "",
                  "| 后端 | 样本 | MAE | 后半段减前半段的残差漂移 |", "| --- | --- | --- | --- |"]
        lines.extend(f"| {name} | {row['samples']} | {_display(row['mae'])} | {_display(row['drift_late_minus_early'])} |"
                     for name, row in l3["residuals"].items())
    else:
        lines.append("待提供实盘遥测。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1", type=Path, action="append", default=[])
    parser.add_argument("--l2", type=Path)
    parser.add_argument("--l3", type=Path, action="append", default=[])
    parser.add_argument("--catalog", type=Path, help="Generate missing L1 predictions from included state snapshots")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--calibration-a", type=Path)
    parser.add_argument("--calibration-c", type=Path)
    parser.add_argument("--combatnet", type=Path)
    parser.add_argument("--goat-source", type=Path)
    parser.add_argument("--goat-raw", type=Path)
    parser.add_argument("--strategy-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args()
    if args.dummy and any((args.l1, args.l2, args.l3)):
        parser.error("--dummy cannot be mixed with recorded inputs")
    if args.dummy:
        result = summarize([{"label": "chosen", "predictions": ["other", "chosen"]}],
                           {"games": 1, "policies": {"planner": {"avp": 2, "top_four": 1}}},
                           [{"actual_hp_loss": 4, "predicted_hp_loss": 6}])
    else:
        from itertools import chain
        if not any((args.l1, args.l2, args.l3)):
            parser.error("provide at least one L1, L2 or L3 source")
        l1 = chain.from_iterable(records(path) for path in args.l1) if args.l1 else None
        if l1 is not None and args.catalog is not None:
            from .l1_predictions import with_predictions
            l1 = with_predictions(l1, args.catalog, args.rules, args.strategy_data)
        runs = chain.from_iterable(records(path) for path in args.l3) if args.l3 else None
        heads = {backend: model for backend, model in (("A", args.calibration_a), ("C", args.calibration_c)) if model}
        if heads:
            if runs is None:
                parser.error("calibration scoring needs --l3 evidence")
            from .l3_predictions import with_residuals
            runs = with_residuals(runs, heads, catalog=args.catalog, rules=args.rules, combatnet=args.combatnet,
                                  goat_source=args.goat_source, goat_raw=args.goat_raw)
        result = summarize(l1, json.loads(args.l2.read_bytes()) if args.l2 else None, runs)
    result["dummy"] = args.dummy
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = args.markdown or args.output.with_suffix(".md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
