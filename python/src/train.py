from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import FEATURE_NAMES, SyntheticTxnDataset, default_label_meta
from .model import ModelConfig, PerceptionNet


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-n", type=int, default=40_000)
    p.add_argument("--val-n", type=int, default=8_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", type=str, default="artifacts")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    meta = default_label_meta()
    cfg = ModelConfig(input_dim=7, hidden_dim=64, num_txn_types=len(meta.txn_type_to_idx))

    train_ds = SyntheticTxnDataset(n=args.train_n, seed=args.seed, meta=meta)
    val_ds = SyntheticTxnDataset(n=args.val_n, seed=args.seed + 1, meta=meta)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PerceptionNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)

    def step(batch, train: bool):
        x, y_risk, y_type, y_susp = batch
        x = x.to(device)
        y_risk = y_risk.to(device)
        y_type = y_type.to(device)
        y_susp = y_susp.to(device)

        risk_logit, type_logits, susp_logit = model(x)
        loss_risk = F.binary_cross_entropy_with_logits(risk_logit, y_risk)
        loss_type = F.cross_entropy(type_logits, y_type)
        loss_susp = F.binary_cross_entropy_with_logits(susp_logit, y_susp)
        loss = 0.55 * loss_risk + 0.30 * loss_type + 0.15 * loss_susp

        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        with torch.no_grad():
            risk = torch.sigmoid(risk_logit)
            susp = torch.sigmoid(susp_logit)
            type_pred = torch.argmax(type_logits, dim=-1)
            risk_mae = torch.mean(torch.abs(risk - y_risk)).item()
            susp_mae = torch.mean(torch.abs(susp - y_susp)).item()
            type_acc = torch.mean((type_pred == y_type).float()).item()

        return loss.item(), risk_mae, susp_mae, type_acc

    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = [0.0, 0.0, 0.0, 0.0]
        for batch in train_dl:
            m = step(batch, train=True)
            tr = [a + b for a, b in zip(tr, m)]
        tr = [v / len(train_dl) for v in tr]

        model.eval()
        va = [0.0, 0.0, 0.0, 0.0]
        with torch.no_grad():
            for batch in val_dl:
                m = step(batch, train=False)
                va = [a + b for a, b in zip(va, m)]
        va = [v / len(val_dl) for v in va]

        print(
            f"epoch={epoch:02d} "
            f"train(loss={tr[0]:.4f}, risk_mae={tr[1]:.3f}, susp_mae={tr[2]:.3f}, type_acc={tr[3]:.3f}) "
            f"val(loss={va[0]:.4f}, risk_mae={va[1]:.3f}, susp_mae={va[2]:.3f}, type_acc={va[3]:.3f})"
        )

        if va[0] < best_val:
            best_val = va[0]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_path = os.path.join(args.out_dir, "model.pt")
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt_path)

    # Load best weights for post-training calibration/stats.
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Collect logits and labels for risk calibration.
    risk_logits_list = []
    risk_labels_list = []
    all_x = []
    with torch.no_grad():
        for x, y_risk, _, _ in val_dl:
            x = x.to(device)
            y_risk = y_risk.to(device)
            risk_logit, _, _ = model(x)
            risk_logits_list.append(risk_logit.cpu().numpy())
            risk_labels_list.append(y_risk.cpu().numpy())
            all_x.append(x.cpu().numpy())

    risk_logits_np = np.concatenate(risk_logits_list, axis=0)
    risk_labels_np = np.concatenate(risk_labels_list, axis=0)
    all_x_np = np.concatenate(all_x, axis=0)

    # Temperature scaling via simple grid-search (robust and dependency-free).
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.6, 2.2, num=81):
        p = 1.0 / (1.0 + np.exp(-(risk_logits_np / t)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(risk_labels_np * np.log(p) + (1.0 - risk_labels_np) * np.log(1.0 - p))
        if nll < best_nll:
            best_nll = float(nll)
            best_t = float(t)

    # Lightweight feature statistics + correlation-based risk importance.
    feat_mean = np.mean(all_x_np, axis=0)
    feat_std = np.std(all_x_np, axis=0) + 1e-6
    corr = []
    for i in range(all_x_np.shape[1]):
        c = np.corrcoef(all_x_np[:, i], risk_labels_np)[0, 1]
        corr.append(0.0 if np.isnan(c) else float(c))

    meta_path = os.path.join(args.out_dir, "label_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "txn_type_to_idx": meta.txn_type_to_idx,
                "idx_to_txn_type": {str(k): v for k, v in meta.idx_to_txn_type.items()},
                "suspicious_threshold": meta.suspicious_threshold,
                "risk_temperature": best_t,
                "feature_names": FEATURE_NAMES,
                "feature_mean": feat_mean.tolist(),
                "feature_std": feat_std.tolist(),
                "risk_feature_correlation": corr,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"saved: {os.path.join(args.out_dir, 'model.pt')}")
    print(f"saved: {meta_path}")


if __name__ == "__main__":
    main()

