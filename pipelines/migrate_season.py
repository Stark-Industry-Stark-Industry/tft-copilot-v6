"""Execute the five-step season migration using one explicit input manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from adapters.tft_pc.combat_catalog import catalog_tier
from core.dsl.season import SeasonRules


def validate_season(catalog: dict, rules: SeasonRules) -> dict:
    if type(catalog.get("set_number")) is not int or catalog["set_number"] != rules.set_number:
        raise ValueError("catalog and rules belong to different seasons")
    if not catalog.get("champions"):
        raise ValueError("catalog champion roster is empty")
    tiers = {api: catalog_tier(row, rules.set_number) for api, row in catalog["champions"].items()}
    if set(tiers.values()) - rules.pool_copies.keys():
        raise ValueError("catalog references tiers unavailable in the season rules")
    return tiers


def recording_split(train, validation):
    if not train or not validation:
        raise ValueError("supply train and independent validation recordings")
    keys_a = {record["match_id"] for record in train}
    keys_b = {record["match_id"] for record in validation}
    paths_a = {Path(record["video"]).resolve() for record in train}
    paths_b = {Path(record["video"]).resolve() for record in validation}
    if (keys_a & keys_b or paths_a & paths_b or len(keys_a | keys_b) != len(train) + len(validation)
            or len(paths_a | paths_b) != len(train) + len(validation)):
        raise ValueError("recordings must be disjoint by match ID and video path")


def _materialize_prototypes(train: list[Path], validation: list[Path], output: Path):
    def read(paths):
        for source in paths:
            names = [tuple(label) for label in json.loads((source / "labels.json").read_bytes())]
            with np.load(source / "prototypes.npz", allow_pickle=False) as data:
                yield data["x"], [names[int(index)] for index in data["y"]]

    training = list(read(train))
    held_out = list(read(validation))
    vocabulary = sorted({label for _, labels in training for label in labels})
    index = {label: i for i, label in enumerate(vocabulary)}
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", training), ("validation", held_out)):
        unknown = {label for _, labels in data for label in labels} - index.keys()
        if unknown:
            raise ValueError(f"prototype validation contains unseen classes: {sorted(unknown)}")
        x = np.concatenate([rows for rows, _ in data])
        y = np.asarray([index[label] for _, labels in data for label in labels], dtype=np.int64)
        np.savez_compressed(output / f"{name}.npz", x=x, y=y)
    (output / "labels.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")


def _run(*args):
    command = [sys.executable, "-m", *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def _resolve(paths, directory):
    return [str((directory / Path(path)).resolve()) for path in paths]


def migrate(config_path: Path, output: Path, *, dry_run=False):
    config = json.loads(config_path.read_bytes())
    base = config_path.resolve().parent
    output = output.resolve()
    season = int(config["set_number"])
    rules_path, = _resolve([config["rules"]], base)
    rules = SeasonRules.load(Path(rules_path))
    if rules.set_number != season:
        raise ValueError("the requested migration season has different rules")
    train = config["train_recordings"]
    validation = config["validation_recordings"]
    for entry in (*train, *validation):
        entry["video"], = _resolve([entry["video"]], base)
        if "observations" in entry:
            entry["observations"], = _resolve([entry["observations"]], base)
    recording_split(train, validation)
    vision, anchors = _resolve([config["vision"], config["anchors"]], base)
    telemetry = _resolve(config.get("telemetry", []), base)
    device = config.get("device", "auto")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("invalid training device")
    static_dir = output / "static"
    catalog_path = static_dir / "catalog.json"
    refiners = {entry["match_id"]: output / "refinery" / sha256(entry["match_id"].encode()).hexdigest()[:16]
                for entry in (*train, *validation)}
    if dry_run:
        return {"set_number": season, "rules": rules_path, "catalog": str(catalog_path), "recordings": len(refiners),
                "steps": ["sync", "validate_rules", "refinery_and_proto", "riot_and_calibration", "benchmark"]}
    static_dir.mkdir(parents=True, exist_ok=True)
    official = ("--official-export", config["official_export"], "--active-set", str(season)) if config.get("official_export") else ()
    _run("adapters.tft_pc.cdragon_sync", "--output", static_dir, "--legacy-patch", config["communitydragon_patch"],
         "--legacy-set", config.get("communitydragon_set", season), *official)
    validate_season(json.loads(catalog_path.read_bytes()), rules)

    for entry in (*train, *validation):
        selection = ("--observations", entry["observations"]) if "observations" in entry else ("--vision", vision, "--anchors", anchors)
        _run("pipelines.video_refinery", "--video", entry["video"], *selection,
             "--match-id", entry["match_id"], "--catalog", catalog_path, "--output", refiners[entry["match_id"]])
    prototypes = output / "prototype_data"
    _materialize_prototypes([refiners[row["match_id"]] for row in train],
                            [refiners[row["match_id"]] for row in validation], prototypes)
    _run("pipelines.train_3d_proto", "--train", prototypes / "train.npz", "--val", prototypes / "validation.npz",
         "--labels", prototypes / "labels.json", "--device", device, "--output", output / "proto")

    _run("adapters.tft_pc.riot_etl", "--database", output / "riot.sqlite", "--game-version", config["riot_patch"])
    optional_baseline = []
    for field in ("combatnet", "goat_source", "goat_raw"):
        if config.get(field):
            optional_baseline += ["--" + field.replace("_", "-"), *_resolve([config[field]], base)]
    # Preserve the held-out recordings exclusively for final evaluation.
    training_events = [refiners[entry["match_id"]] / "events.jsonl" for entry in train]
    training_telemetry = _resolve(config.get("training_telemetry", []), base)
    if set(training_telemetry) & set(telemetry):
        raise ValueError("calibration training telemetry and L3 telemetry must be disjoint")
    _run("pipelines.train_combat_cal", "--backend", "both", "--catalog", catalog_path, "--rules", rules_path,
         *optional_baseline, *(arg for path in training_events for arg in ("--refinery", path)),
         *(arg for path in training_telemetry for arg in ("--telemetry", path)),
         "--device", device, "--output", output / "calibration")

    arena = output / "arena.json"
    sandbox, = _resolve([config["sandbox_set18"]], base)
    source, = _resolve([config["sandbox_source"]], base)
    _run("pipelines.sandbox_benchmark", "--catalog", sandbox, "--source", source, "--games",
         config.get("sandbox_games", 200), "--output", arena)
    labels = [refiners[entry["match_id"]] / "events.jsonl" for entry in validation]
    holdout = [*telemetry, *labels]
    _run("pipelines.eval_benchmark", "--l2", arena, "--catalog", catalog_path, "--rules", rules_path,
         *(arg for path in labels for arg in ("--l1", path)),
         *(arg for path in holdout for arg in ("--l3", path)), *optional_baseline,
         "--calibration-a", output / "calibration/combat_cal_a.onnx", "--calibration-c", output / "calibration/combat_cal_c.onnx",
         "--output", output / "benchmark_report.json")
    return {"set_number": season, "catalog": str(catalog_path), "report": str(output / "benchmark_report.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(migrate(args.config, args.output, dry_run=args.dry_run), ensure_ascii=False))


if __name__ == "__main__":
    main()
