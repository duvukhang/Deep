# --- ĐƯỜNG DẪN MÔ HÌNH ---
YOLO_MODEL_PATH = 'models/best.pt'
CNN_MODEL_PATH = 'models/eye_cnn_model.h5'
LSTM_MODEL_PATH = 'models/lstm_drowsy_model.h5'

# --- THÔNG SỐ AI ---
TIME_STEPS = 20         # Số khung hình cần để LSTM ra quyết định
CNN_THRESHOLD = 0.5     # > 0.5 là nhắm mắt
LSTM_THRESHOLD = 0.5    # > 0.5 là ngủ gật
YOLO_CONFIDENCE = 0.5   # Độ tự tin để YOLO cắt mắt