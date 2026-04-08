import cv2
import numpy as np
import base64
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from ai_pipeline import SuperAIDetector

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Tải AI 1 lần duy nhất khi bật server
ai_detector = SuperAIDetector()

@app.get("/")
async def trang_chu(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.websocket("/ws")
async def video_feed(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # 1. Nhận ảnh từ Web
            data = await websocket.receive_text()
            encoded_data = data.split(',')[1]
            nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # 2. Đưa ảnh qua AI xử lý
            processed_frame, is_drowsy, lstm_score = ai_detector.process_frame(frame)

            # 3. Nén ảnh đã vẽ khung thành Base64 để gửi về Web
            _, buffer = cv2.imencode('.jpg', processed_frame)
            b64_img = base64.b64encode(buffer).decode('utf-8')

            status_text = "NGỦ GẬT!" if is_drowsy else "Tỉnh táo"

            # 4. Gửi kết quả về Web
            await websocket.send_json({
                "image": "data:image/jpeg;base64," + b64_img,
                "status": status_text,
                "score": f"{lstm_score*100:.1f}%"
            })
    except WebSocketDisconnect:
        print("Trình duyệt đã đóng kết nối.")