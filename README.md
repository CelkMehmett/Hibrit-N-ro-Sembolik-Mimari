## Hibrit Nöro-Sembolik Mimari (Python + Dart)

Bu repo iki katmanlı bir Nöro-Sembolik AI mimarisinin son kullanıcıya uygun, modüler bir referans uygulamasıdır:

- **Aşama 1 (Neural / Algı Modeli - Python)**: İşlem verisinden yapılandırılmış olasılıksal çıktı üretir.
- **Aşama 2 (Symbolic / Karar Motoru - Dart)**: Model çıktısını iş kuralları ve regülasyonlarla çarpıştırır, açıklanabilir karar üretir.

### Dizin Yapısı

- `python/`: veri üretimi, eğitim, ONNX export ve ONNX inference örneği
- `dart/`: sealed class + pattern matching tabanlı kural motoru, reasoning raporu, ONNX runtime entegrasyon iskeleti

---

## Son Kullanıcı İçin Hızlı Başlangıç

Sadece tek komut çalıştırın:

```bash
bash run_user_demo.sh
```

Detaylı sade rehber için: `KULLANICI_REHBERI.md`

Flutter ekranlı uygulama için:

```bash
bash run_backend_api.sh
# yeni terminal:
cd flutter_app
flutter pub get
flutter run
```

---

## API Sözleşmesi (Neural -> Symbolic)

Python katmanından beklenen çıktı:

```json
{
  "risk_seviyesi": 0.85,
  "islem_turu": "transfer",
  "supheli_aktivite": true,
  "guven_skoru": 0.74
}
```

Alanlar:
- `risk_seviyesi`: 0..1 arası risk skoru
- `islem_turu`: `transfer | payment | cash_withdrawal | card_purchase`
- `supheli_aktivite`: modelin olay bazlı şüphe sinyali
- `guven_skoru`: model güven seviyesi (0..1)
- `kalite_bayraklari`: düşük güven / OOD sinyalleri
- `aciklanabilirlik`: en etkili risk faktörleri + kalibrasyon bilgisi

---

## Bölüm 1 - Python: Algı + Eğitim + ONNX Export

### Kurulum

```bash
cd python
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Eğitim

```bash
python -m src.train --epochs 8 --batch-size 256 --out-dir artifacts
```

Eğitim çıktıları:
- `artifacts/model.pt`: PyTorch ağırlıkları
- `artifacts/label_meta.json`: sınıf sözlüğü ve eşikler
- `artifacts/perception.onnx`: cihaza taşınabilir model

### ONNX Export

```bash
python -m src.export_onnx --checkpoint artifacts/model.pt --meta artifacts/label_meta.json --out artifacts/perception.onnx
```

### ONNX ile Örnek Inference

```bash
python -m src.infer_onnx --onnx artifacts/perception.onnx --meta artifacts/label_meta.json
```

### API Servisi (Gelişmiş)

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

`POST /predict` yanıtında artık:
- kalibrasyon uygulanmış risk skoru
- kalite bayrakları (low-confidence / OOD)
- yerel açıklanabilir risk faktörleri
bulunur.

Çıktı (örnek):

```json
{
  "risk_seviyesi": 0.82,
  "islem_turu": "transfer",
  "supheli_aktivite": true,
  "guven_skoru": 0.74
}
```

---

## Bölüm 2 - Dart: Sembolik Karar Motoru + Açıklanabilirlik

### Kurulum + Çalıştırma

```bash
cd dart
dart pub get
dart run bin/demo.dart
```

Bu demo:
- Python modelinden gelmiş gibi davranan olasılıksal çıktıyı alır,
- iş kurallarıyla çelişkileri çözer,
- her adımı `ReasoningStep` olarak raporlar.

Örnek kurallar:
- Model "riskli" ve işlem `< 500 TL` ise: ONAY (düşük limit muafiyeti)
- Model "güvenli" olsa bile alıcı kara listedeyse: RED (kesin ihlal)
- GDPR onayı yoksa: INCELEME

---

## Bölüm 3 - Entegrasyon Köprüsü (Dart tarafı)

`dart/lib/onnx_inference.dart` dosyasında:
- `onnxruntime` ile ONNX model yükleme,
- tensör giriş/çıkışlarını Dart domain nesnelerine map etme
iskeleti bulunur.

> Not: Flutter tarafında cihaz üzerinde çalıştırma için ONNX genelde daha direkt; TFLite alternatifi için `tflite_flutter` tercih edilebilir. Bu repo ONNX hattını referans alır.

---

## Üretim Sertleştirme Önerileri

- Model giriş/çıkış şemasını versiyonlayın (`schema_version`) ve geriye dönük uyumluluk politikası belirleyin.
- Kural motorunda regülasyon kurallarını ayrı bir policy modülünde konfigüre edin.
- PII alanlarını loglamadan önce redakte edin (`dart/lib/security.dart`).
- Karar raporlarını denetime uygun olarak immutably saklayın (audit trail).
- Drift, threshold ve false-positive oranlarını düzenli izleyin.

---

## Model Registry ve A/B Paneli

Registry dizini: `python/artifacts/registry`

### Model Kaydetme

```bash
cd python
python -m src.register_model --version v2 --source-dir artifacts --registry-dir artifacts/registry --notes "candidate model" --set-active
```

### Registry API

- `GET /registry/models` -> kayıtlı modeller + aktif versiyon
- `POST /registry/register` -> API üzerinden model kaydı
- `POST /registry/activate` -> aktif versiyon seçimi
- `POST /ab/compare` -> aynı input için vA/vB tahmin farkı

### Flutter A/B Karar Paneli

`flutter_app` ekranında:
- `A Versiyon` ve `B Versiyon` girin (örn `v1`, `v2`)
- `A/B Karar Karsilastir` butonuna basın
- risk, güven, şüpheli sinyal ve delta farklarını görün

Winner hesaplama ağırlıkları (env):

- `AB_RISK_WEIGHT` (varsayılan `0.70`)
- `AB_CONFIDENCE_WEIGHT` (varsayılan `0.20`)
- `AB_SUSPICIOUS_WEIGHT` (varsayılan `0.10`)
- `AB_TIE_THRESHOLD` (varsayılan `0.02`)

