from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 7
    hidden_dim: int = 64
    num_txn_types: int = 4


class PerceptionNet(nn.Module):
    """
    Multi-head model:
      - risk_score: sigmoid scalar
      - txn_type_logits: softmax over classes
      - suspicious_score: sigmoid scalar

    Forward returns raw logits/scores for stability; post-processing is done outside.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Dropout(p=0.1),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
        )
        self.risk_head = nn.Linear(cfg.hidden_dim, 1)
        self.type_head = nn.Linear(cfg.hidden_dim, cfg.num_txn_types)
        self.susp_head = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        risk_logit = self.risk_head(h).squeeze(-1)  # (B,)
        type_logits = self.type_head(h)  # (B, C)
        susp_logit = self.susp_head(h).squeeze(-1)  # (B,)
        return risk_logit, type_logits, susp_logit

