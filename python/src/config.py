from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionThresholds:
    high_risk_threshold: float = 0.75
    suspicious_threshold_override: float = -1.0  # negative means use model meta
    low_confidence_threshold: float = 0.35
    ood_threshold: float = 0.15

    @staticmethod
    def from_env() -> "DecisionThresholds":
        return DecisionThresholds(
            high_risk_threshold=float(os.getenv("HIGH_RISK_THRESHOLD", "0.75")),
            suspicious_threshold_override=float(os.getenv("SUSPICIOUS_THRESHOLD_OVERRIDE", "-1")),
            low_confidence_threshold=float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.35")),
            ood_threshold=float(os.getenv("OOD_THRESHOLD", "0.15")),
        )


@dataclass(frozen=True)
class ABWinnerWeights:
    risk_weight: float = 0.70
    confidence_weight: float = 0.20
    suspicious_weight: float = 0.10
    tie_threshold: float = 0.02

    @staticmethod
    def from_env() -> "ABWinnerWeights":
        return ABWinnerWeights(
            risk_weight=float(os.getenv("AB_RISK_WEIGHT", "0.70")),
            confidence_weight=float(os.getenv("AB_CONFIDENCE_WEIGHT", "0.20")),
            suspicious_weight=float(os.getenv("AB_SUSPICIOUS_WEIGHT", "0.10")),
            tie_threshold=float(os.getenv("AB_TIE_THRESHOLD", "0.02")),
        )

