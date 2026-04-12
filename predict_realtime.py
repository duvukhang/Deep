import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf

# Load model
model_yolo = YOLO("Web/model/best.pt")
model_tf = tf.keras.models.load_model("Web/model/transformer_model.h5")

SO_KHUNG_HINH = 30
du_lieu_chuoi = []

cap = cv2.VideoCapture(0)

print("🚀 Bắt đầu nhận diện...")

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

    # Khi đủ 30 frame → predict
    if len(du_lieu_chuoi) == SO_KHUNG_HINH:
        X = np.array(du_lieu_chuoi)
        X = np.expand_dims(X, axis=0)

        pred = model_tf.predict(X, verbose=0)
        label = np.argmax(pred)

        if label == 1:
            text = "NGU GAT 😴"
            color = (0, 0, 255)
        else:
            text = "TINH TAO 😎"
            color = (0, 255, 0)

        print("Predict:", text)

        cv2.putText(frame, text, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        du_lieu_chuoi = []

    cv2.imshow("AI Driver Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()