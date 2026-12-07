const fileInput = document.querySelector("#image-file");
const preview = document.querySelector("#preview");
const predictButton = document.querySelector("#predict");
const errorBox = document.querySelector("#error");
const video = document.querySelector("#camera");
const canvas = document.querySelector("#canvas");
const startCamera = document.querySelector("#start-camera");
const captureCamera = document.querySelector("#capture-camera");
const cameraNote = document.querySelector("#camera-note");
const cameraStreamInterval = document.querySelector("#camera-stream-interval");
const toggleCameraStream = document.querySelector("#toggle-camera-stream");
const esp32Url = document.querySelector("#esp32-url");
const esp32Status = document.querySelector("#esp32-status");
const discoverEsp32 = document.querySelector("#discover-esp32");
const captureEsp32 = document.querySelector("#capture-esp32");
const streamInterval = document.querySelector("#stream-interval");
const toggleEsp32Stream = document.querySelector("#toggle-esp32-stream");
let imageBase64 = null;
let stream = null;
let cameraStreaming = false;
let cameraStreamTimer = null;
let esp32Streaming = false;
let esp32StreamTimer = null;

function showImage(dataUrl) {
  imageBase64 = dataUrl;
  preview.src = dataUrl;
  preview.classList.add("visible");
  predictButton.disabled = false;
  errorBox.textContent = "";
}

function showError(message) {
  errorBox.textContent = message;
}

function renderResult(data) {
  document.querySelector("#result-empty").hidden = true;
  document.querySelector("#result").hidden = false;
  document.querySelector("#prediction").textContent = data.prediction;
  document.querySelector("#message").textContent = data.message;
  document.querySelector("#badge").textContent = data.prediction === "RAPI" ? "R" : "B";
  document.querySelector("#badge").className = `badge ${data.prediction === "RAPI" ? "tidy" : "messy"}`;
  document.querySelector("#score-messy").textContent = data.decision_scores.BERANTAKAN.toFixed(3);
  document.querySelector("#score-tidy").textContent = data.decision_scores.RAPI.toFixed(3);
}

function captureCameraFrame() {
  if (!video.videoWidth) {
    throw new Error("Kamera belum siap.");
  }
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function predictImage(dataUrl) {
  const response = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_base64: dataUrl }) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Prediksi gagal diproses.");
  return data;
}

fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) return showError("Ukuran gambar melebihi 10 MB.");
  const reader = new FileReader();
  reader.onload = () => showImage(reader.result);
  reader.onerror = () => showError("Gambar gagal dibaca.");
  reader.readAsDataURL(file);
});

startCamera.addEventListener("click", async () => {
  try {
    stream?.getTracks().forEach((track) => track.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    video.srcObject = stream;
    captureCamera.disabled = false;
    toggleCameraStream.disabled = false;
    cameraNote.textContent = "Kamera aktif. Arahkan ke ruangan lalu ambil foto.";
  } catch {
    showError("Kamera tidak dapat diakses. Periksa izin browser atau gunakan unggah foto.");
  }
});

captureCamera.addEventListener("click", () => {
  try {
    showImage(captureCameraFrame());
  } catch (error) {
    showError(error.message);
  }
});

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    if (button.dataset.tab !== "camera") stopCameraStream();
    if (button.dataset.tab !== "esp32") stopEsp32Stream();
    document.querySelectorAll(".tab, .source-pane").forEach((element) => element.classList.remove("active"));
    button.classList.add("active");
    document.querySelector(`#${button.dataset.tab}-pane`).classList.add("active");
  });
});

predictButton.addEventListener("click", async () => {
  if (!imageBase64) return;
  predictButton.disabled = true;
  predictButton.textContent = "Menganalisis...";
  try {
    renderResult(await predictImage(imageBase64));
  } catch (error) {
    showError(error.message);
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Analisis Ruangan";
  }
});

function updateCameraStreamButton() {
  toggleCameraStream.textContent = cameraStreaming ? "Hentikan Streaming" : "Mulai Streaming";
  toggleCameraStream.classList.toggle("streaming", cameraStreaming);
  cameraStreamInterval.disabled = cameraStreaming;
  captureCamera.disabled = cameraStreaming;
  startCamera.disabled = cameraStreaming;
}

function stopCameraStream() {
  cameraStreaming = false;
  window.clearTimeout(cameraStreamTimer);
  cameraStreamTimer = null;
  updateCameraStreamButton();
}

async function runCameraStream() {
  if (!cameraStreaming) return;
  try {
    cameraNote.textContent = "Streaming: mengambil dan menganalisis frame baru...";
    const frame = captureCameraFrame();
    showImage(frame);
    renderResult(await predictImage(frame));
  } catch (error) {
    showError(error.message);
    stopCameraStream();
    cameraNote.textContent = "Streaming dihentikan karena kamera atau prediksi tidak tersedia.";
    return;
  }
  if (!cameraStreaming) return;
  cameraNote.textContent = `Streaming aktif. Frame berikutnya dalam ${Number(cameraStreamInterval.value) / 1000} detik.`;
  cameraStreamTimer = window.setTimeout(runCameraStream, Number(cameraStreamInterval.value));
}

toggleCameraStream.addEventListener("click", async () => {
  if (cameraStreaming) {
    stopCameraStream();
    cameraNote.textContent = "Streaming dihentikan.";
    return;
  }
  if (!stream || !video.videoWidth) {
    showError("Nyalakan dan tunggu kamera hingga siap sebelum memulai streaming.");
    return;
  }
  cameraStreaming = true;
  updateCameraStreamButton();
  await runCameraStream();
});

discoverEsp32.addEventListener("click", async () => {
  discoverEsp32.disabled = true;
  discoverEsp32.textContent = "Mencari...";
  try {
    const response = await fetch("/api/esp32/discover", { method: "POST" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "ESP32-CAM tidak ditemukan.");
    esp32Url.value = data.esp32_url;
    esp32Status.textContent = `Terhubung ke ${data.esp32_url}. Kamera siap.`;
    errorBox.textContent = "";
  } catch (error) {
    showError(error.message);
  } finally {
    discoverEsp32.disabled = false;
    discoverEsp32.textContent = "Cari Otomatis";
  }
});

async function captureFromEsp32() {
  try {
    const response = await fetch("/api/esp32/capture-predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ esp32_url: esp32Url.value }) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Foto ESP32 gagal dianalisis.");
    showImage(data.image_base64);
    renderResult(data);
    esp32Status.textContent = data.led_updated ? `Kamera siap. LED disetel ke ${data.led_state}.` : "Prediksi berhasil, tetapi LED ESP32 tidak dapat diperbarui.";
    return true;
  } catch (error) {
    showError(error.message);
    return false;
  }
}

function updateStreamButton() {
  toggleEsp32Stream.textContent = esp32Streaming ? "Hentikan Streaming" : "Mulai Streaming";
  toggleEsp32Stream.classList.toggle("streaming", esp32Streaming);
  streamInterval.disabled = esp32Streaming;
  esp32Url.disabled = esp32Streaming;
  discoverEsp32.disabled = esp32Streaming;
  captureEsp32.disabled = esp32Streaming;
}

function stopEsp32Stream() {
  esp32Streaming = false;
  window.clearTimeout(esp32StreamTimer);
  esp32StreamTimer = null;
  updateStreamButton();
}

async function runEsp32Stream() {
  if (!esp32Streaming) return;
  esp32Status.textContent = "Streaming: mengambil dan menganalisis frame baru...";
  const succeeded = await captureFromEsp32();
  if (!esp32Streaming) return;
  if (!succeeded) {
    stopEsp32Stream();
    esp32Status.textContent = "Streaming dihentikan karena ESP32 tidak dapat dihubungi.";
    return;
  }
  esp32Status.textContent = `Streaming aktif. Frame berikutnya dalam ${Number(streamInterval.value) / 1000} detik.`;
  esp32StreamTimer = window.setTimeout(runEsp32Stream, Number(streamInterval.value));
}

captureEsp32.addEventListener("click", async () => {
  if (esp32Streaming) return;
  captureEsp32.disabled = true;
  captureEsp32.textContent = "Mengambil Foto...";
  await captureFromEsp32();
  captureEsp32.disabled = false;
  captureEsp32.textContent = "Ambil Foto & Analisis";
});

toggleEsp32Stream.addEventListener("click", async () => {
  if (esp32Streaming) {
    stopEsp32Stream();
    esp32Status.textContent = "Streaming dihentikan.";
    return;
  }
  esp32Streaming = true;
  captureEsp32.disabled = true;
  updateStreamButton();
  await runEsp32Stream();
  captureEsp32.disabled = esp32Streaming;
});

window.addEventListener("beforeunload", () => {
  stream?.getTracks().forEach((track) => track.stop());
  stopCameraStream();
  stopEsp32Stream();
});
