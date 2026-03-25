from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_NAMES: List[str] = [
    "amount_log",
    "hour_sin",
    "hour_cos",
    "is_new_device",
    "geo_distance_km_scaled",
    "recipient_blacklisted_signal",
    "velocity_1h_scaled",
]


@dataclass(frozen=True)
class LabelMeta:
    txn_type_to_idx: Dict[str, int]
    idx_to_txn_type: Dict[int, str]
    suspicious_threshold: float


def default_label_meta() -> LabelMeta:
    txn_types = ["transfer", "payment", "cash_withdrawal", "card_purchase"]
    txn_type_to_idx = {t: i for i, t in enumerate(txn_types)}
    idx_to_txn_type = {i: t for t, i in txn_type_to_idx.items()}
    return LabelMeta(txn_type_to_idx=txn_type_to_idx, idx_to_txn_type=idx_to_txn_type, suspicious_threshold=0.65)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_batch(
    rng: np.random.Generator,
    n: int,
    meta: LabelMeta,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      x: (n, d) float32
      y_risk: (n,) float32 in [0,1]
      y_type: (n,) int64 class index
      y_susp: (n,) float32 in [0,1] (probability target)
    """
    # Features (normalized-ish):
    # 0 amount_log: log1p(amount) scaled
    # 1 hour_sin
    # 2 hour_cos
    # 3 is_new_device
    # 4 geo_distance_km_scaled
    # 5 recipient_blacklisted (signal-only; symbolic layer should use authoritative source)
    # 6 velocity_1h (txn count in last hour) scaled
    amount = rng.lognormal(mean=6.0, sigma=1.0, size=n)  # ~ 400..20000+
    amount_log = np.log1p(amount) / 12.0

    hour = rng.integers(0, 24, size=n)
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    is_new_device = rng.binomial(1, 0.12, size=n)
    geo_distance_km = rng.exponential(scale=50.0, size=n) + rng.binomial(1, 0.04, size=n) * rng.uniform(300, 2000, size=n)
    geo_distance_km_scaled = np.clip(geo_distance_km / 2000.0, 0.0, 1.0)

    recipient_blacklisted = rng.binomial(1, 0.02, size=n)
    velocity_1h = rng.poisson(lam=1.2, size=n) + rng.binomial(1, 0.03, size=n) * rng.integers(10, 30, size=n)
    velocity_1h_scaled = np.clip(velocity_1h / 30.0, 0.0, 1.0)

    x = np.stack(
        [
            amount_log,
            hour_sin,
            hour_cos,
            is_new_device.astype(np.float32),
            geo_distance_km_scaled,
            recipient_blacklisted.astype(np.float32),
            velocity_1h_scaled,
        ],
        axis=1,
    ).astype(np.float32)

    # Txn type heuristic: depends on amount + hour patterns
    logits = np.zeros((n, len(meta.txn_type_to_idx)), dtype=np.float32)
    logits[:, meta.txn_type_to_idx["transfer"]] = 0.8 * amount_log + 0.4 * geo_distance_km_scaled
    logits[:, meta.txn_type_to_idx["payment"]] = 0.3 * amount_log - 0.2 * geo_distance_km_scaled + 0.3 * (hour_cos < 0).astype(np.float32)
    logits[:, meta.txn_type_to_idx["cash_withdrawal"]] = 0.4 * amount_log + 0.5 * (hour < 6).astype(np.float32)
    logits[:, meta.txn_type_to_idx["card_purchase"]] = 0.2 * amount_log + 0.2 * (hour > 10).astype(np.float32) - 0.2 * geo_distance_km_scaled

    probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    y_type = np.array([rng.choice(len(meta.txn_type_to_idx), p=probs[i]) for i in range(n)], dtype=np.int64)

    # Risk target: NOT authoritative, just a learnable mapping from noisy signals.
    risk_logit = (
        1.8 * (amount_log - 0.55)
        + 1.2 * is_new_device
        + 1.4 * geo_distance_km_scaled
        + 2.0 * recipient_blacklisted
        + 1.6 * velocity_1h_scaled
        + 0.6 * (hour < 6).astype(np.float32)
    )
    y_risk = _sigmoid(risk_logit + rng.normal(0, 0.35, size=n)).astype(np.float32)

    # Suspicious is a stricter event-like target derived from risk + blacklist signal
    y_susp = np.clip(0.75 * y_risk + 0.35 * recipient_blacklisted, 0.0, 1.0).astype(np.float32)

    return x, y_risk, y_type, y_susp


class SyntheticTxnDataset(Dataset):
    def __init__(self, n: int, seed: int, meta: LabelMeta):
        self.n = int(n)
        self.meta = meta
        self.rng = np.random.default_rng(seed)
        x, y_risk, y_type, y_susp = generate_synthetic_batch(self.rng, self.n, self.meta)
        self.x = torch.from_numpy(x)
        self.y_risk = torch.from_numpy(y_risk)
        self.y_type = torch.from_numpy(y_type)
        self.y_susp = torch.from_numpy(y_susp)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return self.x[idx], self.y_risk[idx], self.y_type[idx], self.y_susp[idx]

