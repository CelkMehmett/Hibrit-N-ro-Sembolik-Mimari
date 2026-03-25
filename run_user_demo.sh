#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/4 Python bagimlilik kontrolu ==="
cd "$ROOT_DIR/python"
python -m pip install -r requirements.txt >/dev/null

echo "=== 2/4 Kisa model egitimi ==="
python -m src.train --epochs 1 --train-n 2000 --val-n 500 --out-dir artifacts

echo "=== 3/4 ONNX model olusturma + AI tahmini ==="
python -m src.export_onnx --checkpoint artifacts/model.pt --meta artifacts/label_meta.json --out artifacts/perception.onnx
python -m src.infer_onnx --onnx artifacts/perception.onnx --meta artifacts/label_meta.json

echo "=== 4/4 Sembolik karar motoru ==="
cd "$ROOT_DIR/dart"
if command -v dart >/dev/null 2>&1; then
  if dart pub get >/dev/null 2>&1; then
    dart run bin/demo.dart
  else
    echo "Dart bagimliliklari alinamadi. (izin/network) Python sonucu hazir."
  fi
else
  echo "Dart bulunamadi. Python sonucu hazir."
fi

echo "=== Tamamlandi ==="

