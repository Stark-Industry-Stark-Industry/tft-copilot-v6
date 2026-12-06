"""Score held-out frame annotations against board/bench recognition."""
import argparse
from collections import Counter
import json
from pathlib import Path

from adapters.tft_pc.vision_pipeline import ConfiguredReader, VideoFileSource, VisionPipeline
from core.schema.models import UnitSnapshot


BOARD_CELLS = tuple(f"{row},{col}" for row in range(4) for col in range(7))


def _accuracy(matches, total):
    return matches / total if total else None


def measure(samples):
    counters = Counter()
    for label, actual in samples:
        counters["frames"] += 1
        board = {cell: UnitSnapshot.model_validate(unit) for cell, unit in label["board"].items()}
        player = label.get("player")
        if player is None:
            recognized_board = actual.board
            expected_bench = [UnitSnapshot.model_validate(unit) if unit else None for unit in label["bench"]]
            if len(expected_bench) != 9:
                raise ValueError("self annotation requires nine bench slots")
            recognized_bench = actual.bench
        else:
            cache = actual.opponent_cache.get(player)
            recognized_board = cache.board if cache is not None else {}
            expected_bench = recognized_bench = ()
        if set(board) - set(BOARD_CELLS):
            raise ValueError("annotation contains invalid board coordinates")
        pairs = [(board.get(cell), recognized_board.get(cell)) for cell in BOARD_CELLS]
        pairs.extend(zip(expected_bench, recognized_bench, strict=True))
        counters["exact"] += all(a == b for a, b in pairs)
        counters["cells"] += len(pairs)
        for expected, found in pairs:
            counters["cell_matches"] += expected == found
            if expected is None and found is None:
                continue
            counters["occupied_union"] += 1
            if expected is None or found is None or expected.apiName != found.apiName:
                continue
            counters["identity"] += 1
            counters["stars"] += expected.stars == found.stars
            counters["items"] += Counter(expected.items) == Counter(found.items)
            counters["occupied_exact"] += expected.stars == found.stars and Counter(expected.items) == Counter(found.items)
    return {"frames": counters["frames"], "cells": counters["cells"], "occupied_union": counters["occupied_union"],
            "exact_frames": _accuracy(counters["exact"], counters["frames"]),
            "all_cells": _accuracy(counters["cell_matches"], counters["cells"]),
            **{name: _accuracy(counters[name], counters["occupied_union"])
               for name in ("identity", "stars", "items", "occupied_exact")}}


def replay(video, router, labels, tolerance_ms):
    labels = iter(labels)
    label = next(labels, None)
    if label is None:
        raise ValueError("no hold-out frame annotations")
    for actual in router.run(VideoFileSource(video)):
        if label is None:
            return
        target = label["timestamp_ms"]
        if actual.timestamp_ms < target:
            continue
        if actual.timestamp_ms - target > tolerance_ms:
            raise ValueError(f"no video frame found near annotated time {target} ms")
        yield label, actual
        label = next(labels, None)
    if label is not None:
        raise ValueError(f"video ended before annotated time {label['timestamp_ms']} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--vision", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tolerance-ms", type=int, default=35)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.labels.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(type(row.get("timestamp_ms")) is not int or row["timestamp_ms"] < 0 for row in rows):
        parser.error("labels require nonnegative integer timestamps")
    if any(a["timestamp_ms"] >= b["timestamp_ms"] for a, b in zip(rows, rows[1:])):
        parser.error("label timestamps must be strictly increasing")
    if args.tolerance_ms < 0:
        parser.error("--tolerance-ms must be nonnegative")
    pipeline = VisionPipeline(ConfiguredReader(args.vision, args.catalog))
    metrics = measure(replay(args.video, pipeline, rows, args.tolerance_ms))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
