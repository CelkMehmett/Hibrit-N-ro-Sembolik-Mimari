## Python Algı Katmanı

Bu klasör sentetik işlem verisi üzerinde çalışan bir **çok başlı** (multi‑head) PyTorch modeli içerir:

- `risk_logit` → `sigmoid` → `risk_seviyesi` (0..1)
- `type_logits` → `softmax` → `islem_turu` (sınıf)
- `susp_logit` → `sigmoid` → `supheli_aktivite` (eşikle)

### Hızlı Başlangıç

```bash
pip install -r requirements.txt
python -m src.train --out-dir artifacts
python -m src.export_onnx --checkpoint artifacts/model.pt --meta artifacts/label_meta.json --out artifacts/perception.onnx
python -m src.infer_onnx --onnx artifacts/perception.onnx --meta artifacts/label_meta.json
```

