from __future__ import annotations

import argparse
import json

from .feature_mapper import TransactionInput
from .predictor import OnnxPredictor


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--meta", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    predictor = OnnxPredictor(onnx_path=args.onnx, meta_path=args.meta)
    sample = TransactionInput(
        amount_try=1250.0,
        timestamp_iso="2026-03-24T14:15:00",
        is_new_device=True,
        geo_distance_km=160.0,
        recipient_blacklisted_signal=False,
        velocity_last_hour=4,
    )
    pred = predictor.predict(sample)

    print(
        json.dumps(
            pred,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

