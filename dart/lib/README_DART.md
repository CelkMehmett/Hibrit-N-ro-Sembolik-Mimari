## Dart Sembolik Katman

Bu katman Python modelinden gelen olasılıksal çıktıları iş kurallarıyla birleştirir.

### Ana Bileşenler

- `models.dart`: Domain nesneleri, sealed `Decision`, `ReasoningStep`
- `rules_engine.dart`: Pattern matching tabanlı kural motoru
- `neuro_symbolic_service.dart`: Orkestrasyon katmanı
- `onnx_inference.dart`: ONNX model yükleme/inference boilerplate
- `bridge_mapping.dart`: Tensör <-> domain dönüşümü
- `security.dart`: PII redaksiyon yardımcıları

### Kurallar (örnek)

- Model riskli + tutar `< 500` => **ONAY** (düşük limit muafiyeti)
- Model güvenli olsa bile alıcı kara listedeyse => **RED**
- GDPR onayı yoksa => **İNCELEME**

### Çalıştırma

```bash
dart pub get
dart run bin/demo.dart
```

