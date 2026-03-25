from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List


@dataclass
class ModelRegistry:
    root_dir: str

    @property
    def active_file(self) -> str:
        return os.path.join(self.root_dir, "active_version.txt")

    def ensure(self) -> None:
        os.makedirs(self.root_dir, exist_ok=True)

    def list_versions(self) -> List[Dict[str, Any]]:
        self.ensure()
        items: List[Dict[str, Any]] = []
        active = self.get_active_version()
        for name in sorted(os.listdir(self.root_dir)):
            version_dir = os.path.join(self.root_dir, name)
            if not os.path.isdir(version_dir):
                continue
            onnx = os.path.join(version_dir, "perception.onnx")
            meta = os.path.join(version_dir, "label_meta.json")
            card = os.path.join(version_dir, "model_card.json")
            if not (os.path.exists(onnx) and os.path.exists(meta)):
                continue
            card_obj: Dict[str, Any] = {}
            if os.path.exists(card):
                with open(card, "r", encoding="utf-8") as f:
                    card_obj = json.load(f)
            items.append(
                {
                    "version": name,
                    "is_active": name == active,
                    "created_at": card_obj.get("created_at"),
                    "notes": card_obj.get("notes", ""),
                }
            )
        return items

    def get_paths(self, version: str) -> Dict[str, str]:
        version_dir = os.path.join(self.root_dir, version)
        return {
            "onnx": os.path.join(version_dir, "perception.onnx"),
            "meta": os.path.join(version_dir, "label_meta.json"),
            "card": os.path.join(version_dir, "model_card.json"),
        }

    def register(self, version: str, source_dir: str, notes: str = "") -> Dict[str, str]:
        self.ensure()
        source_onnx = os.path.join(source_dir, "perception.onnx")
        source_meta = os.path.join(source_dir, "label_meta.json")
        if not os.path.exists(source_onnx) or not os.path.exists(source_meta):
            raise FileNotFoundError("Kaynak dizinde perception.onnx ve/veya label_meta.json bulunamadi.")

        target_dir = os.path.join(self.root_dir, version)
        os.makedirs(target_dir, exist_ok=True)
        target_onnx = os.path.join(target_dir, "perception.onnx")
        target_meta = os.path.join(target_dir, "label_meta.json")
        shutil.copy2(source_onnx, target_onnx)
        shutil.copy2(source_meta, target_meta)

        card = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "notes": notes,
        }
        with open(os.path.join(target_dir, "model_card.json"), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2)
        return {"version": version, "onnx": target_onnx, "meta": target_meta}

    def set_active_version(self, version: str) -> None:
        self.ensure()
        paths = self.get_paths(version)
        if not (os.path.exists(paths["onnx"]) and os.path.exists(paths["meta"])):
            raise FileNotFoundError(f"Versiyon bulunamadi: {version}")
        with open(self.active_file, "w", encoding="utf-8") as f:
            f.write(version)

    def get_active_version(self) -> str | None:
        if not os.path.exists(self.active_file):
            return None
        with open(self.active_file, "r", encoding="utf-8") as f:
            version = f.read().strip()
        return version or None

