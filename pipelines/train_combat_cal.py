"""Fit additive win-logit and HP-loss calibration on exported combat features."""
import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .training import add_training_arguments, run_training


class ResidualHead(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(features, 16), nn.ReLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, features):
        corrected = features[:, :2] + self.delta(features)
        return torch.cat((corrected[:, :1], corrected[:, 1:2].clamp_min(0)), dim=1)


def validate(train, val):
    for x, y in (train, val):
        if x.ndim != 2 or x.shape[1] < 2 or y.shape != (len(x), 2) or not np.isfinite(x).all():
            raise ValueError("expected baseline win logit and HP loss, optional features, and Nx2 targets")
        if not np.isfinite(y).all() or not np.isin(y[:, 0], (0, 1)).all() or np.min(y[:, 1]) < 0:
            raise ValueError("invalid win/HP loss targets")
    if train[0].shape[1] != val[0].shape[1]:
        raise ValueError("validation feature dimension differs")


def objective(output, truth):
    truth = truth.float()
    return F.binary_cross_entropy_with_logits(output[:, 0], truth[:, 0]) + F.smooth_l1_loss(output[:, 1], truth[:, 1])


def dummy():
    rng = np.random.default_rng(45)
    def dataset(n):
        x = rng.normal(size=(n, 6)).astype(np.float32)
        x[:, 1] = abs(x[:, 1]) * 3
        y = np.stack(((x[:, 0] > 0).astype(np.float32), x[:, 1] + 1), axis=1)
        return x, y
    return dataset(16), dataset(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    args = parser.parse_args()
    run_training(args, "combat_cal", lambda train, _: ResidualHead(train[0].shape[1]),
                 objective, dummy, validate=validate)


if __name__ == "__main__":
    main()
