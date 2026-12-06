"""Shared deterministic training loop, atomic checkpoints and dynamic ONNX export."""
from pathlib import Path
from hashlib import file_digest
import argparse
import json
import os

import numpy as np
import torch
from torch import nn


def add_training_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)


def device_for(request: str) -> torch.device:
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the installed PyTorch build")
    return torch.device(request)


def _load(path: Path):
    with np.load(path, allow_pickle=False) as batch:
        return np.asarray(batch["x"]), np.asarray(batch["y"])


def run_training(args, task, architecture, loss, dummy, *, validate=None, datasets=None, evaluate=None):
    from onnx import checker
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if datasets is None and (args.dummy == bool(args.train or args.val) or (not args.dummy and (not args.train or not args.val))):
        raise ValueError("supply either --dummy or distinct --train and --val NPZ datasets")
    if datasets is None and not args.dummy and args.train.resolve() == args.val.resolve():
        raise ValueError("training and validation paths must differ")
    if datasets is None and not args.dummy:
        with args.train.open("rb") as train_source, args.val.open("rb") as validation_source:
            if file_digest(train_source, "sha256").digest() == file_digest(validation_source, "sha256").digest():
                raise ValueError("training and validation archives are identical")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    train, val = datasets if datasets is not None else dummy() if args.dummy else (_load(args.train), _load(args.val))
    if validate is not None:
        validate(train, val)
    x_train, y_train = (torch.as_tensor(a, device=device) for a in train)
    x_val, y_val = (torch.as_tensor(a, device=device) for a in val)
    x_train, x_val = x_train.float(), x_val.float()
    if not len(x_train) or not len(x_val) or len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("dataset size is invalid")
    model = architecture(train, val).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True, map_location=device)
        if checkpoint["task"] != task or checkpoint["seed"] != args.seed:
            raise ValueError("checkpoint task or seed differs")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["epoch"]
    if start >= args.epochs:
        raise ValueError("--epochs must exceed the checkpoint epoch")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"{task}.pt"
    for epoch in range(start, args.epochs):
        model.train()
        generator = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(x_train), generator=generator)
        for indices in order.split(args.batch_size):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            error = loss(model(x_train[indices]), y_train[indices])
            error.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(loss(model(x_val), y_val))
        staging = checkpoint.with_suffix(".tmp")
        torch.save({"task": task, "seed": args.seed, "epoch": epoch + 1, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "val_loss": val_loss}, staging)
        staging.replace(checkpoint)
    path = args.output / f"{task}.onnx"
    torch.onnx.export(model, (x_val[:1],), str(path), input_names=["input"], output_names=["output"],
                      opset_version=17, dynamo=False, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    checker.check_model(str(path))
    metrics = {"task": task, "epoch": args.epochs, "device": str(device), "val_loss": val_loss,
               "train_rows": len(x_train), "validation_rows": len(x_val), "dummy": args.dummy}
    if evaluate is not None:
        metrics.update(evaluate(model, x_val, y_val, path))
    (args.output / f"{task}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics))
    return path
