# TidyCam App

Aplikasi web FastAPI untuk klasifikasi kerapian ruangan (`RAPI` / `BERANTAKAN`) menggunakan fitur citra klasik (HSV, GLCM, LBP) dan SVM linear.

## Struktur

- `src/web.py` - API FastAPI dan endpoint web.
- `src/classifier.py` - ekstraksi fitur dan utilitas training/prediksi.
- `static/` - antarmuka web.
- `model/model_sepatu_upgrade.joblib` - model yang dipakai saat startup.
- `Dockerfile` & `docker-compose.yml` - konfigurasi container untuk deploy (default port `8067`).

## Jalankan Lokal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.web:app --host 127.0.0.1 --port 8067 --reload
```

Buka `http://127.0.0.1:8067`.

## Docker (Proxmox / Port 8067)

Menggunakan Docker Compose:

```bash
docker compose up -d --build
```

Atau menggunakan Docker CLI langsung:

```bash
docker build -t tidycam-app .
docker run -d --name tidycam-app --restart unless-stopped -p 8067:8067 tidycam-app
```

## Catatan Deploy

- Aplikasi memuat model dari `model/model_sepatu_upgrade.joblib`.
- Endpoint utama: `/`, `/api/health`, `/api/predict`, `/api/esp32/discover`, `/api/esp32/capture-predict`.
- Integrasi ESP32-CAM bersifat opsional dan hanya bekerja bila server dapat menjangkau perangkat ESP32 di jaringan yang sama.
