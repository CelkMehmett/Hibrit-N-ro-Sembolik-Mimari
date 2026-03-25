from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict

import torch

from .model import ModelConfig, PerceptionNet


@dataclass(frozen=True)
class ExportBundle:
    model: PerceptionNet
    cfg: ModelConfig
    meta: Dict[str, Any]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--meta", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    return p.parse_args()


def _load_bundle(checkpoint_path: str, meta_path: str) -> ExportBundle:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ModelConfig(**ckpt["cfg"])
    model = PerceptionNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return ExportBundle(model=model, cfg=cfg, meta=meta)


def main() -> None:
    args = _parse_args()
    bundle = _load_bundle(args.checkpoint, args.meta)

    dummy = torch.zeros((1, bundle.cfg.input_dim), dtype=torch.float32)
    input_names = ["x"]
    output_names = ["risk_logit", "type_logits", "susp_logit"]
    dynamic_axes = {"x": {0: "batch"}, "risk_logit": {0: "batch"}, "type_logits": {0: "batch"}, "susp_logit": {0: "batch"}}

    torch.onnx.export(
        bundle.model,
        dummy,
        args.out,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
    )

    print(f"exported: {args.out}")


if __name__ == "__main__":
    main()

