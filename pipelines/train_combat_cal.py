"""Fit additive win-logit and HP-loss calibration on exported combat features."""
import argparse
from pathlib import Path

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


def rank_auc(scores, labels):
    labels = np.asarray(labels).astype(bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    from scipy.stats import rankdata
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def simulated(seed, backend):
    """Controllable biased baselines. Numerical samples only, never mixed with real evidence."""
    rng = np.random.default_rng(seed + (29 if backend == "C" else 0))
    def dataset(n):
        signal, noise, mistake = rng.normal(size=(3, n)).astype(np.float32)
        stage = rng.integers(2, 8, size=n).astype(np.float32)
        diff = rng.integers(-3, 4, size=n).astype(np.float32)
        logits = (.68 if backend == "A" else .46) * signal + 1.12 * noise
        win = (signal + .6 * mistake + .08 * diff > 0).astype(np.float32)
        expected = (4 + stage * .8 + diff * .15).clip(0)
        damage = np.where(win > 0, 0, expected + abs(mistake))
        features = np.column_stack((logits, expected * .85, stage, diff, signal, noise))
        return features.astype(np.float32), np.column_stack((win, damage)).astype(np.float32)
    return dataset(1024), dataset(256)


def evaluation(backend, source, metadata):
    def evaluate(model, x, y, path):
        import onnx
        import onnxruntime as ort

        artifact = onnx.load(str(path))
        onnx.helper.set_model_props(artifact, {"backend": backend or "generic",
                                               "feature_schema": "raw-logit-hp-loss-v1",
                                               "source": source, "features": str(x.shape[1])})
        onnx.save(artifact, str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs, labels = x.detach().cpu().numpy(), y.detach().cpu().numpy()
        with torch.inference_mode():
            expected = model(x).detach().cpu().numpy()
        actual, = session.run(None, {"input": inputs})
        if not np.allclose(expected, actual, rtol=1e-4, atol=1e-4):
            raise ValueError("PyTorch and ONNX residual predictions disagree")
        return {
            "backend": backend, "source": source, "data": metadata,
            "baseline": {"auc": rank_auc(inputs[:, 0], labels[:, 0]),
                         "hp_mae": float(np.abs(inputs[:, 1] - labels[:, 1]).mean())},
            "calibrated": {"auc": rank_auc(actual[:, 0], labels[:, 0]),
                           "hp_mae": float(np.abs(actual[:, 1] - labels[:, 1]).mean())},
            "onnx_max_abs_error": float(np.abs(expected - actual).max()),
        }
    return evaluate


def main():
    from .combat_dataset import build_datasets

    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--backend", choices=("A", "C", "both"))
    parser.add_argument("--simulated", action="store_true")
    parser.add_argument("--refinery", type=Path, action="append", default=[])
    parser.add_argument("--telemetry", type=Path, action="append", default=[])
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--combatnet", type=Path)
    parser.add_argument("--goat-source", type=Path)
    parser.add_argument("--goat-raw", type=Path)
    parser.add_argument("--rules", type=Path)
    args = parser.parse_args()
    structured = bool(args.refinery or args.telemetry)
    if sum((args.dummy, args.simulated, structured, bool(args.train or args.val))) != 1:
        parser.error("choose one of --dummy, --simulated, refinery/telemetry, or training/validation NPZ")
    if args.resume and args.backend in (None, "both") and (structured or args.simulated or args.backend == "both"):
        parser.error("when resuming calibrated A/C training, select one backend")
    modes = ("A", "C") if args.backend == "both" or (args.backend is None and (structured or args.simulated)) else (args.backend,)
    if args.combatnet and args.catalog is None:
        parser.error("--combatnet requires a season catalog")
    providers = None
    if structured and args.catalog is not None:
        from adapters.tft_pc.combat_calibration import load_providers
        providers = load_providers(args.catalog, combatnet=args.combatnet, goat_source=args.goat_source,
                                   rules=args.rules, goat_raw=args.goat_raw)
    for backend in modes:
        task = f"combat_cal_{backend.lower()}" if backend else "combat_cal"
        metadata = {}
        data = None
        if args.simulated:
            data = simulated(args.seed, backend)
        elif structured:
            data, metadata = build_datasets(args.refinery, args.telemetry, backend, seed=args.seed, providers=providers)
        source = "simulated" if args.simulated else "verified-combat" if structured else "dummy" if args.dummy else "npz"
        run_training(args, task, lambda train, _: ResidualHead(train[0].shape[1]), objective, dummy,
                     validate=validate, datasets=data, evaluate=evaluation(backend, source, metadata))


if __name__ == "__main__":
    main()
