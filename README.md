# TidyCam App

Aplikasi web FastAPI untuk klasifikasi kerapian ruangan (`RAPI` / `BERANTAKAN`) menggunakan fitur citra klasik (HSV, GLCM, LBP) dan SVM linear.

## Struktur

- `web.py` - API FastAPI dan endpoint web.
- `classifier.py` - ekstraksi fitur dan utilitas training/prediksi.
- `static/` - antarmuka web.
- `model/model_klasifikasi_kerapian.joblib` - model yang dipakai saat startup.

## Jalankan Lokal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn web:app --host 127.0.0.1 --port 8000 --reload
```

Buka `http://127.0.0.1:8000`.

## Docker

```bash
docker build -t tidycam-app .
docker run --rm -p 8000:8000 tidycam-app
```

## Catatan Deploy

- Aplikasi memuat model dari `model/model_klasifikasi_kerapian.joblib`.
- Endpoint utama: `/`, `/api/health`, `/api/predict`, `/api/esp32/discover`, `/api/esp32/capture-predict`.
- Integrasi ESP32-CAM bersifat opsional dan hanya bekerja bila server dapat menjangkau perangkat ESP32 di jaringan yang sama.
