import os
import cv2
import numpy as np
import base64

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ai_pipeline import SuperAIDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

# STATIC
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "static")),
    name="static"
)

# TEMPLATE (SAFE MODE)
templates = Jinja2Templates(
    directory=os.path.join(BASE_DIR, "templates")
)

# ===== AI (KHÔNG LOAD NGAY) =====
ai_detector = None


@app.on_event("startup")
def load_model():
    global ai_detector
    ai_detector = SuperAIDetector()


# ===== ROUTE =====
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


# ===== WEBSOCKET =====
@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()

    global ai_detector

    try:
        while True:
            data = await websocket.receive_text()
            encoded = data.split(",")[1]

            nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            frame, is_drowsy, score = ai_detector.process_frame(frame)

            _, buffer = cv2.imencode(".jpg", frame)
            b64 = base64.b64encode(buffer).decode()

            await websocket.send_json({
                "image": "data:image/jpeg;base64," + b64,
                "status": "NGỦ GẬT" if is_drowsy else "Tỉnh táo",
                "score": f"{score*100:.1f}%"
            })

    except WebSocketDisconnect:
        print("Client disconnected")