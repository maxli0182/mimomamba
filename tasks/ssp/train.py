"""Train/evaluate MIMOMamba and baselines on the SSP benchmark.

Paper protocol (Appendix G): 80 m depth, 300 samples at 30 s, 10-step history,
50 epochs, AdamW with 10-epoch warmup + cosine decay, MSE.  This script holds
out 10% of the training segment for early stopping and keeps the paper's
20% test segment untouched.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from mimomamba.baselines import GatedDeltaNetModel, Mamba2Model, Mamba3Model, PDSSMModel  # noqa: F401
from tasks.ssp.data import SSPDataset, generate_ssp_data
from tasks.ssp.models import SSP_MODELS, build_ssp_model

PAPER_CONFIG = dict(
    d_model=32, n_layers=2, n_heads=4, d_state=32, poly_degree=4,
    expand_factor=1, d_conv=4, dropout=0.4, share_A=False, low_rank=4,
    chunk_size=16, lr=5e-4, weight_decay=0.05, warmup_epochs=10,
)

# Configuration used by the polynomial-degree ablation runs (Table 9).
ABLATION_CONFIG = dict(
    PAPER_CONFIG, dropout=0.3, share_A=True, weight_decay=0.02,
)

CONFIGS = {"paper": PAPER_CONFIG, "paper_shareA": ABLATION_CONFIG}

MODEL_LR = {
    "lstm": (1e-4, 0.0, 0),
    "transformer": (1e-4, 0.0, 0),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmse_metrics(preds: np.ndarray, targets: np.ndarray, depths: np.ndarray,
                 mean: np.ndarray, std: np.ndarray) -> Dict[str, float]:
    """RMSE / max-RMSE in m/s (per depth) and R^2 on normalized values.

    Each sample is mapped back to physical units with the mean / std of its
    own depth, and per-depth RMSE groups samples by the depth index carried
    with them (loader order is arbitrary after a random split).  R^2 follows
    the reference script: it is computed on the per-depth normalized series,
    so it measures explained temporal variance rather than the (much larger)
    variance between depth layers.
    """
    depths = depths.astype(np.int64)
    pred = preds * std[depths] + mean[depths]
    true = targets * std[depths] + mean[depths]

    rmse = {}
    for d in np.unique(depths):
        mask = depths == d
        rmse[int(d)] = float(np.sqrt(np.mean((pred[mask] - true[mask]) ** 2)))
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    return {
        "rmse_mean": float(np.mean(list(rmse.values()))),
        "rmse_max": float(np.max(list(rmse.values()))),
        "r2": float(1 - ss_res / (ss_tot + 1e-8)),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             mean: np.ndarray, std: np.ndarray) -> Dict[str, float]:
    model.eval()
    preds, targets, depths = [], [], []
    for x, y, d in loader:
        preds.append(model(x.to(device)).cpu())
        targets.append(y)
        depths.append(d)
    return rmse_metrics(torch.cat(preds).numpy(), torch.cat(targets).numpy(),
                        torch.cat(depths).numpy(), mean, std)


def train_one(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
              n_depths: int, mean: np.ndarray, std: np.ndarray, args,
              device: torch.device) -> Dict:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    warmup = args.warmup_epochs

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        progress = (epoch - warmup) / max(1, args.epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress)) * 0.99 + 0.01

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.MSELoss()

    best = {"rmse_mean": float("inf")}
    best_state, best_epoch, bad = None, -1, 0
    history = {"train_loss": [], "val_rmse_mean": [], "val_rmse_max": [], "val_r2": []}

    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += loss.detach().item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        val = evaluate(model, val_loader, device, mean, std)
        history["train_loss"].append(total / max(seen, 1))
        history["val_rmse_mean"].append(val["rmse_mean"])
        history["val_rmse_max"].append(val["rmse_max"])
        history["val_r2"].append(val["r2"])

        if val["rmse_mean"] < best["rmse_mean"]:
            best, best_epoch, bad = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if args.patience > 0 and bad >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best": best, "best_epoch": best_epoch, "history": history}


def run_seed(args, cfg: Dict, data: Dict, seed: int, device: torch.device) -> Dict:
    set_seed(seed)
    n_depths = int(len(data["depths"]))
    mean, std = data["mean"], data["std"]

    train_full = SSPDataset(data["X_train"], data["y_train"],
                            np.repeat(np.arange(n_depths),
                                      len(data["X_train"]) // n_depths))
    test_set = SSPDataset(data["X_test"], data["y_test"],
                          np.repeat(np.arange(n_depths),
                                    len(data["X_test"]) // n_depths))
    n_val = max(1, int(0.1 * len(train_full)))
    train_set, val_set = random_split(
        train_full, [len(train_full) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed))

    loader_kw = dict(batch_size=args.batch_size, num_workers=0,
                     pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kw)

    model = build_ssp_model(args.model, args.seq_length, cfg)
    model = model.to(device)
    if args.cuda_graphs and args.model == "mimo_memory" and device.type == "cuda":
        stats = model.enable_cuda_graphs(args.batch_size, args.seq_length,
                                         max_len=args.graph_max_len)
        print(f"  CUDA graphs: {stats}")
    n_params = model.count_parameters()
    t0 = time.time()
    result = train_one(model, train_loader, val_loader, n_depths, mean, std,
                       args, device)
    result["test"] = evaluate(model, test_loader, device, mean, std)
    result["train_seconds"] = time.time() - t0
    result["num_parameters"] = n_params
    result["seed"] = seed
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MIMOMamba SSP benchmark (ICML 2026)")
    parser.add_argument("--model", default="mimo_fast", choices=SSP_MODELS)
    parser.add_argument("--config", default="paper", choices=list(CONFIGS))
    parser.add_argument("--seeds", type=int, default=1,
                        help="number of consecutive seeds (paper uses 100 for Table 6)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seq-length", type=int, default=10)
    parser.add_argument("--poly-degree", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--data-path", default="./data/simulated_ssp_data_t300.npz")
    parser.add_argument("--regenerate-data", action="store_true")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--scan-backend", default="torch",
                        choices=["torch", "vectorized"],
                        help="coefficient-space scan backend (mimo_memory only)")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="capture the coefficient-space scan with CUDA Graphs")
    parser.add_argument("--graph-max-len", type=int, default=512)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = dict(CONFIGS[args.config])
    cfg["scan_backend"] = args.scan_backend
    if args.poly_degree is not None:
        cfg["poly_degree"] = args.poly_degree
    if args.dropout is not None:
        cfg["dropout"] = args.dropout

    default_lr, default_wd, default_warmup = MODEL_LR.get(
        args.model, (cfg["lr"], cfg["weight_decay"], cfg["warmup_epochs"]))
    if args.lr is None:
        args.lr = default_lr
    if args.weight_decay is None:
        args.weight_decay = default_wd
    if args.warmup_epochs is None:
        args.warmup_epochs = default_warmup

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(os.path.dirname(args.data_path) or ".", exist_ok=True)
    if args.regenerate_data or not os.path.exists(args.data_path):
        generate_ssp_data(args.data_path, seq_length=args.seq_length)
    data = dict(np.load(args.data_path, allow_pickle=False))

    print(f"model={args.model} config={args.config} backend="
          f"{getattr(args, 'scan_backend', 'torch')} device={device} "
          f"params={build_ssp_model(args.model, args.seq_length, cfg).count_parameters():,}")

    runs: List[Dict] = []
    for i in range(args.seeds):
        seed = args.seed + i
        run = run_seed(args, cfg, data, seed, device)
        runs.append(run)
        t = run["test"]
        print(f"seed {seed}: test RMSE {t['rmse_mean']:.4f} | "
              f"max {t['rmse_max']:.4f} | R2 {t['r2']:.4f} | "
              f"{run['train_seconds']:.1f}s")

    metrics = np.array([[r["test"]["rmse_mean"], r["test"]["rmse_max"], r["test"]["r2"]]
                        for r in runs])
    summary = {
        "model": args.model, "config": args.config, "seeds": args.seeds,
        "parameters": runs[0]["num_parameters"],
        "rmse_mean": [float(metrics[:, 0].mean()), float(metrics[:, 0].std())],
        "rmse_max": [float(metrics[:, 1].mean()), float(metrics[:, 1].std())],
        "r2": [float(metrics[:, 2].mean()), float(metrics[:, 2].std())],
    }
    print(f"\n{args.seeds} seed(s): RMSE {summary['rmse_mean'][0]:.4f} "
          f"± {summary['rmse_mean'][1]:.4f} | R2 {summary['r2'][0]:.4f} "
          f"± {summary['r2'][1]:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(args.output_dir, f"ssp_{args.model}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "config": cfg, "summary": summary, "runs": runs},
                  f, indent=2, default=str)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
