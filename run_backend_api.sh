#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR/python"

python -m pip install -r requirements.txt >/dev/null

if [[ ! -f artifacts/perception.onnx || ! -f artifacts/label_meta.json ]]; then
  echo "Model dosyalari bulunamadi. Once demo egitimi calisiyor..."
  python -m src.train --epochs 1 --train-n 3000 --val-n 700 --out-dir artifacts
  python -m src.export_onnx --checkpoint artifacts/model.pt --meta artifacts/label_meta.json --out artifacts/perception.onnx
fi

if [[ ! -f artifacts/registry/active_version.txt ]]; then
  echo "Ilk model registry kaydi yapiliyor (v1)..."
  python -m src.register_model --version v1 --source-dir artifacts --registry-dir artifacts/registry --notes "initial baseline" --set-active
fi

echo "Python API baslatiliyor: http://127.0.0.1:8000"
uvicorn src.api:app --host 0.0.0.0 --port 8000

