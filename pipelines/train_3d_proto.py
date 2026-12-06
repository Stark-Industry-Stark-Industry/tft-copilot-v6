"""Train an RGB champion/star crop classifier and export its ONNX interface."""
import argparse
import json

import numpy as np
from torch import nn

from .training import add_training_arguments, run_training


def dummy():
    rng = np.random.default_rng(31)
    return tuple((rng.random((n, 3, 24, 24), dtype=np.float32), np.arange(n, dtype=np.int64) % 3) for n in (12, 6))


def validate(train, val):
    for x, y in (train, val):
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] < 4 or x.shape[3] < 4 or not np.isfinite(x).all():
            raise ValueError("expected finite NCHW RGB tensors")
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or not len(y) or np.min(y) < 0:
            raise ValueError("expected nonnegative class indices")
    if train[0].shape[1:] != val[0].shape[1:] or not set(val[1]) <= set(train[1]):
        raise ValueError("validation must use the same image shape and known classes")


def architecture(train, _val):
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
                         nn.Flatten(), nn.Linear(32, int(max(train[1])) + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--labels", type=str, help="JSON label list emitted by the refinery")
    args = parser.parse_args()
    output = run_training(args, "proto3d", architecture, nn.CrossEntropyLoss(), dummy, validate=validate)
    if args.labels:
        from pathlib import Path
        labels = json.loads(Path(args.labels).read_bytes())
        output.with_suffix(".labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
