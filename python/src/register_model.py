from __future__ import annotations

import argparse

from .model_registry import ModelRegistry


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=str, required=True)
    p.add_argument("--source-dir", type=str, default="artifacts")
    p.add_argument("--registry-dir", type=str, default="artifacts/registry")
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--set-active", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    reg = ModelRegistry(args.registry_dir)
    out = reg.register(version=args.version, source_dir=args.source_dir, notes=args.notes)
    if args.set_active:
        reg.set_active_version(args.version)
    print(f"registered: {out['version']} -> {out['onnx']}")
    if args.set_active:
        print(f"active version: {args.version}")


if __name__ == "__main__":
    main()

