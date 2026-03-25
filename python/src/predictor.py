from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

from .config import DecisionThresholds
from .feature_mapper import TransactionInput


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class OnnxPredictor:
    onnx_path: str
    meta_path: str
    thresholds: DecisionThresholds | None = None

    def __post_init__(self) -> None:
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)
        self.sess = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
        self.idx_to_type = {int(k): v for k, v in self.meta["idx_to_txn_type"].items()}
        self.thresholds = self.thresholds or DecisionThresholds.from_env()
        base_susp = float(self.meta["suspicious_threshold"])
        self.suspicious_threshold = (
            self.thresholds.suspicious_threshold_override
            if self.thresholds.suspicious_threshold_override >= 0
            else base_susp
        )
        self.risk_temperature = float(self.meta.get("risk_temperature", 1.0))
        self.feature_names = self.meta.get("feature_names", [])
        self.feature_mean = np.array(self.meta.get("feature_mean", [0.0] * 7), dtype=np.float32)
        self.feature_std = np.array(self.meta.get("feature_std", [1.0] * 7), dtype=np.float32)
        self.risk_feature_corr = np.array(self.meta.get("risk_feature_correlation", [0.0] * 7), dtype=np.float32)

    def predict(self, txn: TransactionInput) -> Dict[str, Any]:
        x = txn.to_feature_vector()[None, :]
        risk_logit, type_logits, susp_logit = self.sess.run(None, {"x": x.astype(np.float32)})

        calibrated_risk_logit = risk_logit / max(self.risk_temperature, 1e-6)
        risk = float(_sigmoid(calibrated_risk_logit)[0])
        susp = float(_sigmoid(susp_logit)[0])
        type_idx = int(np.argmax(type_logits, axis=1)[0])
        txn_type = self.idx_to_type[type_idx]

        type_prob = np.exp(type_logits) / np.sum(np.exp(type_logits), axis=1, keepdims=True)
        type_conf = float(np.max(type_prob, axis=1)[0])
        risk_conf = float(abs(risk - 0.5) * 2.0)
        entropy = -float(np.sum(type_prob[0] * np.log(np.clip(type_prob[0], 1e-8, 1.0))))
        max_entropy = float(np.log(type_prob.shape[1]))
        entropy_conf = 1.0 - (entropy / max_entropy if max_entropy > 0 else 0.0)
        confidence = float(np.clip(0.45 * type_conf + 0.35 * risk_conf + 0.20 * entropy_conf, 0.0, 1.0))

        z = np.abs((x[0] - self.feature_mean) / self.feature_std)
        ood_score = float(np.mean(z > 3.0))
        low_quality = bool(
            confidence < self.thresholds.low_confidence_threshold or ood_score > self.thresholds.ood_threshold
        )

        local_importance = np.abs((x[0] - self.feature_mean) / self.feature_std * self.risk_feature_corr)
        top_idx = np.argsort(local_importance)[::-1][:3]
        top_factors = []
        for i in top_idx:
            name = self.feature_names[i] if i < len(self.feature_names) else f"f{i}"
            direction = "risk_arttirici" if self.risk_feature_corr[i] >= 0 else "risk_azaltici"
            top_factors.append(
                {
                    "feature": name,
                    "etki_tipi": direction,
                    "skor": round(float(local_importance[i]), 4),
                    "deger": round(float(x[0][i]), 4),
                }
            )

        return {
            "risk_seviyesi": round(risk, 4),
            "islem_turu": txn_type,
            "supheli_aktivite": bool(susp >= self.suspicious_threshold),
            "guven_skoru": round(confidence, 4),
            "kalite_bayraklari": {
                "dusuk_guven": low_quality,
                "ood_skoru": round(ood_score, 4),
            },
            "aciklanabilirlik": {
                "en_etkili_risk_faktorleri": top_factors,
                "risk_kalibrasyon_sicakligi": round(self.risk_temperature, 4),
            },
        }

    def predict_batch(self, txns: List[TransactionInput]) -> List[Dict[str, Any]]:
        if not txns:
            return []
        x = np.stack([t.to_feature_vector() for t in txns], axis=0).astype(np.float32)
        risk_logit, type_logits, susp_logit = self.sess.run(None, {"x": x})

        calibrated_risk_logit = risk_logit / max(self.risk_temperature, 1e-6)
        risk = _sigmoid(calibrated_risk_logit)
        susp = _sigmoid(susp_logit)
        type_prob = np.exp(type_logits) / np.sum(np.exp(type_logits), axis=1, keepdims=True)
        type_idx = np.argmax(type_logits, axis=1)

        results: List[Dict[str, Any]] = []
        for i in range(x.shape[0]):
            txn_type = self.idx_to_type[int(type_idx[i])]
            type_conf = float(np.max(type_prob[i]))
            risk_conf = float(abs(float(risk[i]) - 0.5) * 2.0)
            entropy = -float(np.sum(type_prob[i] * np.log(np.clip(type_prob[i], 1e-8, 1.0))))
            max_entropy = float(np.log(type_prob.shape[1]))
            entropy_conf = 1.0 - (entropy / max_entropy if max_entropy > 0 else 0.0)
            confidence = float(np.clip(0.45 * type_conf + 0.35 * risk_conf + 0.20 * entropy_conf, 0.0, 1.0))
            z = np.abs((x[i] - self.feature_mean) / self.feature_std)
            ood_score = float(np.mean(z > 3.0))
            low_quality = bool(
                confidence < self.thresholds.low_confidence_threshold or ood_score > self.thresholds.ood_threshold
            )
            results.append(
                {
                    "risk_seviyesi": round(float(risk[i]), 4),
                    "islem_turu": txn_type,
                    "supheli_aktivite": bool(float(susp[i]) >= self.suspicious_threshold),
                    "guven_skoru": round(confidence, 4),
                    "kalite_bayraklari": {
                        "dusuk_guven": low_quality,
                        "ood_skoru": round(ood_score, 4),
                    },
                }
            )
        return results

