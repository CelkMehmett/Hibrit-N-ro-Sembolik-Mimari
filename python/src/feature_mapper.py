from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class TransactionInput:
    amount_try: float
    timestamp_iso: str
    is_new_device: bool
    geo_distance_km: float
    recipient_blacklisted_signal: bool
    velocity_last_hour: int

    def to_feature_vector(self) -> np.ndarray:
        amount_log = math.log1p(max(self.amount_try, 0.0)) / 12.0
        dt = datetime.fromisoformat(self.timestamp_iso)
        hour = dt.hour
        hour_sin = math.sin(2 * math.pi * hour / 24.0)
        hour_cos = math.cos(2 * math.pi * hour / 24.0)
        geo_scaled = max(0.0, min(self.geo_distance_km / 2000.0, 1.0))
        velocity_scaled = max(0.0, min(self.velocity_last_hour / 30.0, 1.0))

        return np.array(
            [
                amount_log,
                hour_sin,
                hour_cos,
                1.0 if self.is_new_device else 0.0,
                geo_scaled,
                1.0 if self.recipient_blacklisted_signal else 0.0,
                velocity_scaled,
            ],
            dtype=np.float32,
        )

