## Flutter Son Kullanıcı Ekranı

Bu uygulama son kullanıcı akışını sunar:
- İşlem verisini formdan alır
- Python `/predict` API'sini çağırır
- Neural çıktı + sembolik karar + gerekçe adımlarını ekranda gösterir

### Çalıştırma

```bash
cd flutter_app
flutter pub get
flutter run
```

Python API'yi ayrı terminalde başlatın:

```bash
cd python
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

