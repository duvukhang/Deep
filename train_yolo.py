# -*- coding: utf-8 -*-
from ultralytics import YOLO
import os

if __name__ == '__main__':
    # 1. Tải bộ não YOLOv8 bản Small
    model = YOLO('yolov8s.pt') 

    # 2. Khai báo đúng thư mục chứa dữ liệu (thay chữ dataset bằng tên thư mục thật của bạn)
    duong_dan_yaml = os.path.abspath('HuanLuyen/data.yaml')

    print("Bat dau qua trinh huan luyen AI...")
    
    # 3. Tiến hành Training
    results = model.train(
        data=duong_dan_yaml,
        epochs=50,             
        imgsz=640,             
        batch=16,              
        project='KetQua_Train',
        name='MoHinh_Mat'      
    )
    
    print("HOAN TAT! File nao AI duoc luu tai: KetQua_Train/MoHinh_Mat/weights/best.pt")