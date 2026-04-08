import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import config

class SuperAIDetector:
    def __init__(self):
        print("⏳ Đang khởi động lõi AI (YOLO + CNN + LSTM)...")
        self.yolo = YOLO(config.YOLO_MODEL_PATH)
        self.cnn = load_model(config.CNN_MODEL_PATH)
        self.lstm = load_model(config.LSTM_MODEL_PATH)
        self.memory = deque(maxlen=config.TIME_STEPS)
        print("✅ Khởi động lõi AI thành công!")

    def process_frame(self, frame):
        drawn_frame = frame.copy()
        results = self.yolo(frame, conf=config.YOLO_CONFIDENCE, verbose=False)
        frame_status_list = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            eye_crop = frame[y1:y2, x1:x2]
            
            if eye_crop.size != 0:
                eye_resized = cv2.resize(eye_crop, (64, 64))
                eye_normalized = eye_resized / 255.0
                eye_input = np.expand_dims(eye_normalized, axis=0)
                
                cnn_score = self.cnn.predict(eye_input, verbose=0)[0][0]
                frame_status_list.append(cnn_score)
                
                color = (0, 0, 255) if cnn_score > config.CNN_THRESHOLD else (0, 255, 0)
                cv2.rectangle(drawn_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(drawn_frame, f"CNN:{cnn_score:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        current_score = np.mean(frame_status_list) if frame_status_list else 0.0
        self.memory.append([current_score])

        is_drowsy = False
        lstm_score = 0.0

        if len(self.memory) == config.TIME_STEPS:
            lstm_input = np.expand_dims(np.array(self.memory), axis=0)
            lstm_score = self.lstm.predict(lstm_input, verbose=0)[0][0]
            if lstm_score > config.LSTM_THRESHOLD:
                is_drowsy = True

        return drawn_frame, is_drowsy, lstm_score