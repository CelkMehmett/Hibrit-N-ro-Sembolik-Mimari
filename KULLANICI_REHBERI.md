## Son Kullanıcı Rehberi

Bu proje teknik detaylarla uğraşmadan iki sonucu gösterir:
- AI modeli işlem için risk tahmini üretir.
- Kural motoru nihai kararı verir (Onay / Red / İnceleme).

## 1) Hızlı Başlat (Tek Komut)

Proje kök dizininde:

```bash
bash run_user_demo.sh
```

Bu komut sırasıyla:
- Python modelini kısa eğitimle hazırlar
- ONNX modelini üretir
- Örnek AI çıktısını verir
- Dart demo varsa kural motoru kararını gösterir

## 2) Beklenen Çıktı

- `Neural Çıktı`: `risk_seviyesi`, `islem_turu`, `supheli_aktivite`, `guven_skoru`
- `Sembolik Karar`: `ONAY`, `RED` veya `INCELEME`
- `Gerekçe`: “Model X dedi, ama Y kuralı nedeniyle Z kararı alındı”

## 3) Sizin İçin Ne İfade Ediyor?

- `ONAY`: İşlem otomatik geçer
- `RED`: Kesin kural ihlali vardır (ör: kara liste)
- `INCELEME`: Manuel kontrol gerekir

## 4) Sık Hata / Çözüm

- Dart çalışmıyorsa yalnızca Python kısmı yine çalışır.
- `dart pub get` izin hatası alırsanız normal kullanıcıyla tekrar çalıştırın.
- Python paketleri eksikse: `cd python && pip install -r requirements.txt`

