import json
import os
from http.server import BaseHTTPRequestHandler

import joblib
import pandas as pd

MODEL = None
LOAD_ERROR = None

def get_model():
    global MODEL, LOAD_ERROR
    if MODEL is not None:
        return MODEL
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "model.joblib"),
        os.path.join(os.getcwd(), "model.joblib"),
        "model.joblib",
    ]
    for path in candidates:
        if os.path.exists(path):
            MODEL = joblib.load(path)
            return MODEL
    LOAD_ERROR = f"model.joblib not found. Tried: {candidates}"
    raise FileNotFoundError(LOAD_ERROR)


NUMERICAL_COLS = [
    "CpuNumberOfCores",
    "CpuNumberOfThreads",
    "CpuBaseClock",
    "CpuTurboClock",
    "CpuCacheL3",
    "GpuMemorySize",
    "GpuMemoryBus",
    "GpuBandwidth",
    "GpuBoostClock",
    "GpuFP32Performance",
    "GameResolution",
]

CATEGORICAL_COLS = [
    "GameName",
    "GameSetting",
    "GpuMemoryType",
]


def get_tier(fps):
    if fps >= 144:
        return "Competitive (144+ FPS)"
    if fps >= 60:
        return "Smooth (60–143 FPS)"
    if fps >= 30:
        return "Playable (30–59 FPS)"
    return "Heavy Load (<30 FPS)"


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        try:
            get_model()
            self._send_json(200, {"status": "ok", "model": "RandomForestRegressor Pipeline"})
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def do_POST(self):
        try:
            model = get_model()
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            row = {}
            for col in NUMERICAL_COLS:
                row[col] = float(body[col])
            for col in CATEGORICAL_COLS:
                row[col] = str(body[col])

            df = pd.DataFrame([row])
            pred = max(0.0, float(model.predict(df)[0]))

            self._send_json(200, {
                "predicted_fps": round(pred, 1),
                "tier": get_tier(pred),
            })
        except Exception as e:
            self._send_json(500, {"error": str(e)})
