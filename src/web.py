"""FastAPI web interface for the classical room-tidiness classifier."""

from __future__ import annotations

import base64
import binascii
import io
import json
import socket
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import urlopen

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from .classifier import extract_features_from_array, extract_upgrade_features_from_array
except ImportError:  # Allows `uvicorn web:app` when run from inside app/src/.
    from classifier import extract_features_from_array, extract_upgrade_features_from_array

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
MODEL_CANDIDATES = [
    BASE_DIR / "model" / "model_sepatu_upgrade.joblib",
    BASE_DIR / "output" / "model_sepatu_upgrade.joblib",
    PROJECT_ROOT / "output" / "model_sepatu_upgrade.joblib",
    BASE_DIR / "model" / "model_klasifikasi_kerapian.joblib",
    BASE_DIR / "output" / "model_klasifikasi_kerapian.joblib",
    PROJECT_ROOT / "output" / "model_klasifikasi_kerapian.joblib",
]
MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.exists()), MODEL_CANDIDATES[0])
STATIC_DIR = BASE_DIR / "static"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ESP32_DEFAULT_URL = "http://192.168.4.1"
ESP32_DISCOVERY_PORT = 4210

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model tidak ditemukan. Letakkan model di {MODEL_CANDIDATES[0]} "
        "atau jalankan classifier.py untuk melatih model."
    )

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
CLASS_NAMES = tuple(artifact.get("class_names", ("BERANTAKAN", "RAPI")))
IMAGE_SIZE = tuple(artifact["image_size"]) if "image_size" in artifact else None
ACTIVE_FEATURE_INDICES = artifact.get("active_feature_indices")

app = FastAPI(title="TidyCam", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ImageRequest(BaseModel):
    image_base64: str


class Esp32Request(BaseModel):
    esp32_url: str = ESP32_DEFAULT_URL


def normalize_esp32_url(value: str) -> str:
    """Accept an ESP32 HTTP base URL and discard any accidental endpoint path."""
    raw_url = value.strip() or ESP32_DEFAULT_URL
    if "://" not in raw_url:
        raw_url = f"http://{raw_url}"
    parsed = urlparse(raw_url)
    if parsed.scheme != "http" or not parsed.netloc or parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Alamat ESP32 harus berupa URL HTTP, misalnya http://192.168.4.1.")
    return urlunparse(("http", parsed.netloc, "", "", "", "")).rstrip("/")


def esp32_request(url: str, endpoint: str, timeout: float = 6.0) -> bytes:
    try:
        with urlopen(f"{url}{endpoint}", timeout=timeout) as response:
            return response.read(MAX_IMAGE_BYTES + 1)
    except HTTPError as error:
        raise HTTPException(status_code=502, detail=f"ESP32 mengembalikan HTTP {error.code} pada {endpoint}.") from error
    except (URLError, TimeoutError, OSError) as error:
        raise HTTPException(status_code=502, detail=f"ESP32 tidak dapat dihubungi di {url}. Pastikan laptop terhubung ke ShoeSense-CAM.") from error


def esp32_status(url: str) -> dict[str, object]:
    try:
        status = json.loads(esp32_request(url, "/status", timeout=3.0))
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=502, detail="Respons /status ESP32 bukan JSON yang valid.") from error
    if not isinstance(status, dict) or status.get("service") != "shoesense-esp32":
        raise HTTPException(status_code=502, detail="Perangkat di alamat tersebut bukan ShoeSense ESP32-CAM.")
    if not status.get("camera_ready"):
        raise HTTPException(status_code=503, detail="ESP32 terhubung, tetapi kamera belum siap.")
    return status


def find_esp32() -> tuple[str, dict[str, object]]:
    """Discover the camera via its documented UDP broadcast, then HTTP fallbacks."""
    candidates: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            udp.settimeout(1.5)
            udp.bind(("", 0))
            udp.sendto(b"SHOESENSE_DISCOVER", ("255.255.255.255", ESP32_DISCOVERY_PORT))
            while True:
                try:
                    response, address = udp.recvfrom(2048)
                except TimeoutError:
                    break
                try:
                    payload = json.loads(response.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(payload, dict) and payload.get("service") == "shoesense-esp32":
                    candidates.append(f"http://{address[0]}:{payload.get('port', 80)}")
    except OSError:
        pass

    candidates.extend((ESP32_DEFAULT_URL, "http://shoesense-cam.local"))
    for candidate in dict.fromkeys(candidates):
        try:
            return candidate, esp32_status(candidate)
        except HTTPException:
            continue
    raise HTTPException(status_code=404, detail="ESP32-CAM tidak ditemukan. Sambungkan Wi-Fi ke ShoeSense-CAM lalu coba lagi.")


def decode_image(data: str) -> Image.Image:
    """Decode a browser data URL and reject malformed or oversized uploads."""
    encoded = data.split(",", 1)[1] if "," in data else data
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise HTTPException(status_code=400, detail="Data gambar base64 tidak valid.") from error
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar harus antara 1 byte hingga 10 MB.")
    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="File bukan gambar yang dapat dibaca.") from error


def classify(image: Image.Image) -> dict[str, object]:
    # Reuse exactly the feature extractor used during training without persisting uploads.
    if IMAGE_SIZE is not None or ACTIVE_FEATURE_INDICES is not None:
        features = extract_upgrade_features_from_array(
            np.asarray(image),
            image_size=IMAGE_SIZE or (224, 168),
        )
        if ACTIVE_FEATURE_INDICES is not None:
            features = features[ACTIVE_FEATURE_INDICES]
        vector = features.reshape(1, -1)
    else:
        vector = extract_features_from_array(np.asarray(image)).reshape(1, -1)

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(vector)[0], dtype=float)
        raw_pred = model.predict(vector)[0]
        if isinstance(raw_pred, (int, np.integer)) or str(raw_pred).isdigit():
            prediction = str(CLASS_NAMES[int(raw_pred)])
            decision_scores = {str(CLASS_NAMES[i]): float(probs[i]) for i in range(len(CLASS_NAMES))}
        else:
            prediction = str(raw_pred)
            decision_scores = {str(label): float(score) for label, score in zip(model.classes_, probs)}
    else:
        decision = np.atleast_1d(model.decision_function(vector)[0])
        if len(model.classes_) == 2 and decision.size == 1:
            decision = np.array([-decision[0], decision[0]])
        prediction = str(model.predict(vector)[0])
        decision_scores = {str(label): float(score) for label, score in zip(model.classes_, decision)}

    return {
        "prediction": prediction,
        "decision_scores": decision_scores,
        "message": "Ruangan terindikasi rapi." if prediction == "RAPI" else "Ruangan terindikasi berantakan.",
    }


def encode_preview(raw: bytes) -> str:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Foto dari ESP32 melebihi batas 10 MB.")
    return f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": str(MODEL_PATH.name)}


@app.post("/api/predict")
def predict(payload: ImageRequest) -> dict[str, object]:
    return classify(decode_image(payload.image_base64))


@app.post("/api/esp32/discover")
def discover_esp32() -> dict[str, object]:
    url, status = find_esp32()
    return {"esp32_url": url, "status": status}


@app.post("/api/esp32/capture-predict")
def capture_predict_esp32(payload: Esp32Request) -> dict[str, object]:
    url = normalize_esp32_url(payload.esp32_url)
    status = esp32_status(url)
    raw_image = esp32_request(url, "/capture", timeout=10.0)
    prediction = classify(decode_image(base64.b64encode(raw_image).decode("ascii")))
    # The shared ESP32 firmware maps "berantakan" to its alert LED/buzzer and "rapi" to LED off.
    led_state = "berantakan" if prediction["prediction"] == "BERANTAKAN" else "rapi"
    try:
        esp32_request(url, f"/led?state={led_state}", timeout=3.0)
        led_updated = True
    except HTTPException:
        # Classification remains useful even if the optional physical indicator is unavailable.
        led_updated = False
    return {
        **prediction,
        "image_base64": encode_preview(raw_image),
        "esp32_url": url,
        "esp32_status": status,
        "led_state": led_state,
        "led_updated": led_updated,
    }
