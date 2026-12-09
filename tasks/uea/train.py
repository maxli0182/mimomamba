"""Train/evaluate MIMOMamba on SCP1 (UEA) with the LinOSS protocol.

Step-based training (10k steps by default, batch 64), Adam with 10% warmup and
cosine decay, best checkpoint selected on validation accuracy.  Averaging over
five seeds gives the 85.5 +/- 2.9% reported in the paper (Appendix H.1).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tasks.uea.data import (
    UEADataset,
    load_scp1,
    normalize,
    stratified_split,
)
from tasks.uea.models import UEA_MODELS, build_uea_model

PAPER_CONFIG = dict(
    d_model=64, n_layers=2, n_heads=4, d_state=64, poly_degree=4,
    expand_factor=1, d_conv=4, dropout=0.3, share_A=False, low_rank=4,
    chunk_size=64, lr=1e-3, weight_decay=0.0, warmup_frac=0.1,
    use_time_channel=True,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(dim=-1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)


def train_one(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
              test_loader: DataLoader, cfg: dict, args, device: torch.device) -> Dict:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    warmup = int(args.steps * cfg["warmup_frac"])

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    best = {"val_acc": -1.0, "test_acc": 0.0, "step": 0}
    best_state = None
    history = {"step": [], "val_acc": [], "test_acc": []}

    train_iter = iter(train_loader)
    model.train()
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            val_acc = accuracy(model, val_loader, device)
            test_acc = accuracy(model, test_loader, device)
            history["step"].append(step)
            history["val_acc"].append(val_acc)
            history["test_acc"].append(test_acc)
            if val_acc > best["val_acc"]:
                best = {"val_acc": val_acc, "test_acc": test_acc, "step": step}
                best_state = copy.deepcopy(model.state_dict())
            print(f"  step {step:6d}/{args.steps} | val {val_acc:.2f}% | "
                  f"test {test_acc:.2f}% | best {best['val_acc']:.2f}%", flush=True)
            model.train()

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best": best, "history": history,
            "train_seconds": time.time() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description="MIMOMamba SCP1 benchmark (ICML 2026)")
    parser.add_argument("--model", default="mimo_fast", choices=UEA_MODELS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--data-dir", default="./data/uea")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--scan-backend", default="torch",
                        choices=["torch", "vectorized"])
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--graph-max-len", type=int, default=512)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = dict(PAPER_CONFIG)
    cfg["scan_backend"] = args.scan_backend
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    if args.model == "lstm":
        cfg["lr"] = 1e-3
    elif args.model == "transformer":
        cfg["lr"] = 5e-4

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    X, y = load_scp1(args.data_dir)
    n_channels, n_classes = X.shape[2], int(y.max()) + 1

    runs: List[Dict] = []
    for i in range(args.seeds):
        seed = args.seed + i
        set_seed(seed)
        tr, va, te = stratified_split(y, seed=seed)
        X_tr, X_va, X_te = normalize(X[tr], X[va], X[te])

        loader_kw = dict(batch_size=args.batch_size, num_workers=0,
                         pin_memory=device.type == "cuda")
        train_loader = DataLoader(UEADataset(X_tr, y[tr]), shuffle=True, **loader_kw)
        val_loader = DataLoader(UEADataset(X_va, y[va]), shuffle=False, **loader_kw)
        test_loader = DataLoader(UEADataset(X_te, y[te]), shuffle=False, **loader_kw)

        model = build_uea_model(args.model, n_channels, n_classes, cfg).to(device)
        if args.cuda_graphs and args.model == "mimo_memory" and device.type == "cuda":
            stats = model.enable_cuda_graphs(args.batch_size, X.shape[1],
                                             max_len=args.graph_max_len)
            print(f"  CUDA graphs: {stats}")
        params = model.count_parameters()
        print(f"[seed {seed}] model={args.model} params={params:,} "
              f"train/val/test={len(tr)}/{len(va)}/{len(te)} L={X.shape[1]}")
        result = train_one(model, train_loader, val_loader, test_loader, cfg, args, device)
        result["seed"] = seed
        result["num_parameters"] = params
        runs.append(result)
        print(f"[seed {seed}] best val {result['best']['val_acc']:.2f}% -> "
              f"test {result['best']['test_acc']:.2f}%\n")

    acc = np.array([r["best"]["test_acc"] for r in runs])
    summary = {
        "model": args.model, "seeds": args.seeds, "steps": args.steps,
        "parameters": runs[0]["num_parameters"],
        "test_acc": [float(acc.mean()), float(acc.std())],
    }
    print(f"SCP1 {args.seeds} seeds: {summary['test_acc'][0]:.1f}% "
          f"± {summary['test_acc'][1]:.1f}%")

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(args.output_dir, f"scp1_{args.model}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "config": cfg, "summary": summary, "runs": runs},
                  f, indent=2, default=str)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
