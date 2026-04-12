# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
from ultralytics import YOLO

# ==========================================
# 🔥 CHỌN MODE
# ==========================================
MODE = "ngu_gat"   # đổi thành "ngu_gat" khi cần

# ==========================================
# 📁 CHỌN THƯ MỤC LƯU
# ==========================================
if MODE == "tinh_tao":
    save_dir = "DuLieu_Transformer/Tinh_Tao"
else:
    save_dir = "DuLieu_Transformer/Ngu_Gat"

os.makedirs(save_dir, exist_ok=True)

# ==========================================
# 1. Load model YOLO
# ==========================================
model_yolo = YOLO('Web/model/best.pt') 

# ==========================================
# 2. Cấu hình chuỗi
# ==========================================
SO_KHUNG_HINH = 30
du_lieu_chuoi = []

# ==========================================
# 3. Camera
# ==========================================
cap = cv2.VideoCapture(0)

print(f"🚀 Đang thu dữ liệu: {MODE.upper()}")
print("Nhấn Q để dừng...")

sequence_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model_yolo(frame, verbose=False)
    boxes = results[0].boxes
    
    if len(boxes) > 0:
        box = boxes[0].xywh[0].cpu().numpy()
        conf = boxes[0].conf[0].cpu().numpy()
        dac_trung = np.array([box[0], box[1], box[2], box[3], conf])
    else:
        dac_trung = np.zeros(5)

    du_lieu_chuoi.append(dac_trung)

    # Hiển thị
    cv2.imshow("Thu thap du lieu", results[0].plot())

    # Đủ 30 frame → lưu
    if len(du_lieu_chuoi) == SO_KHUNG_HINH:
        mang_30_khung_hinh = np.array(du_lieu_chuoi)

        ten_file = os.path.join(save_dir, f"chuoi_{sequence_count}.npy")
        np.save(ten_file, mang_30_khung_hinh)

        print(f"✅ Đã lưu {ten_file} - Shape: {mang_30_khung_hinh.shape}")

        sequence_count += 1
        du_lieu_chuoi = []

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"🎉 Hoàn tất thu thập {MODE}!")