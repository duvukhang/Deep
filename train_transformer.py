# -*- coding: utf-8 -*-
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split

# ==========================================
# 1. HÀM TẢI DỮ LIỆU TỪ 2 THƯ MỤC
# ==========================================
def nap_du_lieu(thu_muc_tinh_tao, thu_muc_ngu_gat):
    X, y = [], []
    
    # Gom dữ liệu TỈNH TÁO (Gán nhãn là 0)
    if os.path.exists(thu_muc_tinh_tao):
        for file in os.listdir(thu_muc_tinh_tao):
            if file.endswith('.npy'):
                X.append(np.load(os.path.join(thu_muc_tinh_tao, file)))
                y.append(0) 
                
    # Gom dữ liệu NGỦ GẬT (Gán nhãn là 1)
    if os.path.exists(thu_muc_ngu_gat):
        for file in os.listdir(thu_muc_ngu_gat):
            if file.endswith('.npy'):
                X.append(np.load(os.path.join(thu_muc_ngu_gat, file)))
                y.append(1)
                
    return np.array(X), np.array(y)

# ==========================================
# 2. XÂY DỰNG KHỐI LÕI TRANSFORMER
# ==========================================
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Lớp Self-Attention: Nhìn bao quát 30 khung hình để tìm sự liên kết
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Lớp phân tích chuyên sâu
    x = layers.Dense(ff_dim, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(inputs.shape[-1])(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res

# ==========================================
# 3. RÁP THÀNH MÔ HÌNH HOÀN CHỈNH
# ==========================================
def build_transformer(input_shape):
    inputs = layers.Input(shape=input_shape)
    
    # Vì dữ liệu của ta chỉ có 5 con số (x, y, w, h, conf) mỗi khung hình
    # Ta phải phóng to nó lên thành 32 chiều để Transformer đủ chỗ "suy nghĩ"
    x = layers.Dense(32)(inputs)
    
    # Cho đi qua 2 khối Transformer
    x = transformer_encoder(x, head_size=32, num_heads=2, ff_dim=64, dropout=0.1)
    x = transformer_encoder(x, head_size=32, num_heads=2, ff_dim=64, dropout=0.1)
    
    # Gom kết luận của 30 khung hình lại làm 1
    x = layers.GlobalAveragePooling1D()(x)
    
    # Lớp đưa ra quyết định cuối cùng
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation="softmax")(x) # Xuất ra 2 cửa: 0 (Tỉnh) hoặc 1 (Ngủ)
    
    return Model(inputs, outputs)

# ==========================================
# 4. CHẠY HUẤN LUYỆN
# ==========================================
if __name__ == "__main__":
    # ĐƯỜNG DẪN ĐẾN THƯ MỤC CHỨA FILE .NPY CỦA BẠN
    # (Nhớ đảm bảo bạn đã tạo 2 thư mục này và bỏ file .npy vào nhé)
    DIR_TINH_TAO = "DuLieu_Transformer/Tinh_Tao"
    DIR_NGU_GAT = "DuLieu_Transformer/Ngu_Gat"
    
    print("⏳ Đang nạp dữ liệu từ thư mục...")
    X, y = nap_du_lieu(DIR_TINH_TAO, DIR_NGU_GAT)
    
    if len(X) == 0:
        print("❌ LỖI: Không tìm thấy file .npy nào! Bạn phải chạy file YOLO thu thập dữ liệu trước nhé.")
        exit()
        
    print(f"✅ Đã nạp xong {len(X)} chuỗi video. Kích thước ma trận: {X.shape}")
    
    # Xáo trộn và chia 80% để Học, 20% để Thi thử
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Khởi tạo mô hình Transformer với đầu vào là (30 khung hình, 5 thông số)
    model = build_transformer(input_shape=(30, 5))
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    
    # Lệnh này giúp máy tự động lưu lại phiên bản tốt nhất vào thư mục Web
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    thu_muc_luu = os.path.join(BASE_DIR, "Web", "model", "transformer_model.h5")    
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=thu_muc_luu, 
        monitor="val_accuracy", 
        save_best_only=True, 
        verbose=1
    )

    print("\n🚀 BẮT ĐẦU HUẤN LUYỆN TRANSFORMER 🚀")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,       # Chạy 50 vòng (nhanh lắm, vài phút là xong)
        batch_size=16,
        callbacks=[checkpoint]
    )
    
    print(f"\n🎉 HOÀN TẤT! Đã lưu 'Não' Transformer xịn xò vào: {thu_muc_luu}")