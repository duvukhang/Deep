# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
from ultralytics import YOLO

# 1. Nạp bộ não YOLO của bạn vào
# Nhớ trỏ đúng đường dẫn tới file best.pt của bạn nha
model_yolo = YOLO('Web/model/best.pt') 

# 2. Cấu hình chuỗi thời gian
SO_KHUNG_HINH = 30 # Transformer cần nhìn 30 khung hình liên tiếp
du_lieu_chuoi = []

# Tạo thư mục lưu kết quả
os.makedirs('DuLieu_Transformer', exist_ok=True)

# 3. Mở Camera (hoặc thay số 0 bằng đường dẫn file video .mp4 của bạn)
cap = cv2.VideoCapture(0)

print("Bật camera lên! Hãy chớp mắt và gục đầu thử nào...")

frame_count = 0
sequence_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Cho YOLO quét qua khung hình
    results = model_yolo(frame, verbose=False)
    
    # Lấy thông số (Tọa độ X, Y, W, H và Độ tự tin) của khuôn mặt/mắt
    boxes = results[0].boxes
    
    if len(boxes) > 0:
        # Nếu thấy mắt/mặt, lấy cái đầu tiên
        box = boxes[0].xywh[0].cpu().numpy() # [tâm_x, tâm_y, rộng, cao]
        conf = boxes[0].conf[0].cpu().numpy() # Độ tự tin
        
        # Gom lại thành 1 mảng 5 con số đại diện cho khung hình này
        dac_trung = np.array([box[0], box[1], box[2], box[3], conf])
    else:
        # Nếu bị che mất không thấy gì, điền số 0
        dac_trung = np.zeros(5)

    # Nhét khung hình này vào chuỗi
    du_lieu_chuoi.append(dac_trung)
    frame_count += 1
    
    # Hiển thị lên màn hình cho dễ nhìn
    cv2.imshow("Thu thap du lieu", results[0].plot())

    # Khi gom đủ 30 khung hình -> Lưu thành 1 file .npy cho Transformer học
    if len(du_lieu_chuoi) == SO_KHUNG_HINH:
        # Chuyển list thành mảng numpy
        mang_30_khung_hinh = np.array(du_lieu_chuoi)
        
        # Lưu file
        ten_file = f'DuLieu_Transformer/chuoi_{sequence_count}.npy'
        np.save(ten_file, mang_30_khung_hinh)
        
        print(f"Đã lưu {ten_file} - Kích thước: {mang_30_khung_hinh.shape}")
        
        sequence_count += 1
        # Reset chuỗi để gom 30 khung hình tiếp theo
        du_lieu_chuoi = []

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Hoàn tất thu thập!")