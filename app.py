import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from ultralytics import YOLO
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

model = YOLO(MODEL_PATH)
app = FastAPI(title="Fire Safety Equipment Detector")

HTML_PAGE = """
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Fire Safety Live Detector</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; align-items: center; padding: 14px; }
    h2 { margin: 6px 0 4px; font-size: 1.15rem; text-align: center; }
    p.sub { margin: 0 0 12px; font-size: 0.82rem; color: #94a3b8; text-align: center; }
    .viewer { position: relative; width: 100%; max-width: 720px; border-radius: 14px; overflow: hidden; background: #1e293b; border: 1px solid #334155; aspect-ratio: 4/3; }
    video, canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: cover; }
    .controls { width: 100%; max-width: 720px; margin-top: 12px; background: #1e293b; padding: 12px; border-radius: 12px; display: flex; flex-direction: column; gap: 10px; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; justify-content: space-between; }
    button { padding: 10px 14px; border-radius: 8px; border: none; font-weight: 600; font-size: 0.9rem; cursor: pointer; }
    #btnToggle { background: #10b981; color: #06281e; flex: 1; }
    #btnToggle.stop { background: #ef4444; color: white; }
    #btnSwitch { background: #334155; color: #f8fafc; }
    input[type="range"] { flex: 1; accent-color: #38bdf8; }
    .stats { display: flex; justify-content: space-between; font-size: 0.85rem; color: #cbd5e1; border-top: 1px solid #334155; padding-top: 8px; }
    .badge { background: #0ea5e9; color: #082f49; padding: 2px 8px; border-radius: 999px; font-weight: 700; }
  </style>
</head>
<body>
  <h2>Fire Safety Equipment Detection</h2>
  <p class="sub">YOLOv8n (imgsz=800) • Fire Extinguisher, Exit Sign, Hydrant Box</p>

  <div class="viewer">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
  </div>

  <div class="controls">
    <div class="row">
      <button id="btnToggle">Mulai Kamera</button>
      <button id="btnSwitch">Ganti Kamera</button>
    </div>

    <div class="row">
      <label for="confSlider" style="font-size:0.85rem;">Min Confidence: <strong id="confVal">0.55</strong></label>
      <input type="range" id="confSlider" min="0.25" max="0.90" step="0.05" value="0.55" />
    </div>

    <div class="stats">
      <span>Status: <strong id="statusTxt">Standby</strong></span>
      <span>Terdeteksi: <span id="detCount" class="badge">0</span></span>
      <span>Latency: <strong id="latTxt">- ms</strong></span>
    </div>
  </div>

  <script>
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const ctx = overlay.getContext("2d");
    const btnToggle = document.getElementById("btnToggle");
    const btnSwitch = document.getElementById("btnSwitch");
    const confSlider = document.getElementById("confSlider");
    const confVal = document.getElementById("confVal");
    const statusTxt = document.getElementById("statusTxt");
    const detCount = document.getElementById("detCount");
    const latTxt = document.getElementById("latTxt");

    const COLORS = {
      "fire_estinguisher": "#ef4444",
      "emergency_exit_sign": "#22c55e",
      "hydrant_box": "#f59e0b"
    };

    let stream = null;
    let running = false;
    let facingMode = "environment";
    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    confSlider.oninput = () => { confVal.textContent = parseFloat(confSlider.value).toFixed(2); };

    async function startCamera() {
      stopCamera();
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: facingMode, width: { ideal: 800 }, height: { ideal: 600 } },
          audio: false
        });
        video.srcObject = stream;
        await video.play();
        running = true;
        btnToggle.textContent = "Stop Kamera";
        btnToggle.classList.add("stop");
        statusTxt.textContent = "Live";
        loopDetect();
      } catch (err) {
        alert("Gagal mengakses kamera: " + err.message);
      }
    }

    function stopCamera() {
      running = false;
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
      }
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      btnToggle.textContent = "Mulai Kamera";
      btnToggle.classList.remove("stop");
      statusTxt.textContent = "Stopped";
    }

    btnToggle.onclick = () => running ? stopCamera() : startCamera();
    btnSwitch.onclick = () => {
      facingMode = (facingMode === "environment") ? "user" : "environment";
      if (running) startCamera();
    };

    async function loopDetect() {
      if (!running) return;
      if (video.videoWidth === 0) {
        requestAnimationFrame(loopDetect);
        return;
      }

      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;
      captureCanvas.width = video.videoWidth;
      captureCanvas.height = video.videoHeight;
      captureCtx.drawImage(video, 0, 0);

      const t0 = performance.now();
      captureCanvas.toBlob(async (blob) => {
        if (!running || !blob) return;
        const formData = new FormData();
        formData.append("file", blob, "frame.jpg");
        formData.append("conf", confSlider.value);

        try {
          const res = await fetch("/predict", { method: "POST", body: formData });
          const data = await res.json();
          const dt = Math.round(performance.now() - t0);
          latTxt.textContent = dt + " ms";
          drawBoxes(data.detections || []);
        } catch (e) {
          statusTxt.textContent = "Koneksi terputus";
        }
        if (running) setTimeout(loopDetect, 30);
      }, "image/jpeg", 0.80);
    }

    function drawBoxes(dets) {
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      detCount.textContent = dets.length;

      dets.forEach(d => {
        const [x1, y1, x2, y2] = d.box;
        const color = COLORS[d.label] || "#38bdf8";
        const text = `${d.label} ${(d.conf * 100).toFixed(0)}%`;

        ctx.strokeStyle = color;
        ctx.lineWidth = 4;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.font = "bold 16px system-ui, sans-serif";
        const tw = ctx.measureText(text).width;
        const ty = y1 > 26 ? y1 - 24 : y1;
        ctx.fillStyle = color;
        ctx.fillRect(x1, ty, tw + 12, 24);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, x1 + 6, ty + 17);
      });
    }
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = Form(0.55)):
    img_bytes = await file.read()
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model.predict(frame, imgsz=800, conf=conf, verbose=False)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            detections.append({
                "label": model.names[cls_id],
                "conf": round(score, 3),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            })

    return JSONResponse({"detections": detections})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)