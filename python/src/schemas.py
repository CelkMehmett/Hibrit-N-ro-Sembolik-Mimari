from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TxnType = Literal["transfer", "payment", "cash_withdrawal", "card_purchase"]


@dataclass(frozen=True)
class PerceptionOutput:
    risk_seviyesi: float
    islem_turu: TxnType
    supheli_aktivite: bool
    guven_skoru: float

