import numpy as np
import cv2
import os
from ultralytics import YOLO
import tensorflow as tf
from tensorflow.keras import layers, Model


# =========================
# TRANSFORMER MODEL
# =========================
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
    x = layers.MultiHeadAttention(
        key_dim=head_size,
        num_heads=num_heads,
        dropout=dropout
    )(inputs, inputs)

    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    x = layers.Dense(ff_dim, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(inputs.shape[-1])(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    return x + res


def build_transformer(input_shape):
    inputs = layers.Input(shape=input_shape)

    x = layers.Dense(32)(inputs)

    x = transformer_encoder(x, 32, 2, 64, 0.1)
    x = transformer_encoder(x, 32, 2, 64, 0.1)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation="softmax")(x)

    return Model(inputs, outputs)


# =========================
# DETECTOR CLASS
# =========================
class SuperAIDetector:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # CLEAR TF SESSION (FIX CRASH)
        tf.keras.backend.clear_session()

        # YOLO
        self.yolo = YOLO(os.path.join(BASE_DIR, "model", "best.pt"))

        # TRANSFORMER
        self.transformer = build_transformer((30, 5))

        weights_path = os.path.join(BASE_DIR, "model", "transformer_model.h5")

        if os.path.exists(weights_path):
            self.transformer.load_weights(weights_path)
            print("✅ Load weights thành công")
        else:
            print("❌ Không tìm thấy weights")
            self.transformer = None

        # BUFFER
        self.sequence = []
        self.SEQ_LEN = 30

    def process_frame(self, frame):
        results = self.yolo(frame, verbose=False)
        boxes = results[0].boxes

        if len(boxes) > 0:
            box = boxes[0].xywh[0].cpu().numpy()
            conf = boxes[0].conf[0].cpu().numpy()
            feature = np.array(
                [box[0], box[1], box[2], box[3], conf],
                dtype=np.float32
            )
        else:
            feature = np.zeros(5, dtype=np.float32)

        self.sequence.append(feature)

        if len(self.sequence) > self.SEQ_LEN:
            self.sequence.pop(0)

        is_drowsy = False
        score = 0.0

        if self.transformer is not None and len(self.sequence) == self.SEQ_LEN:
            input_data = np.expand_dims(self.sequence, axis=0)
            preds = self.transformer.predict(input_data, verbose=0)[0]

            score = float(preds[1])
            is_drowsy = score > 0.5

        label = "NGỦ GẬT" if is_drowsy else "Tỉnh táo"
        color = (0, 0, 255) if is_drowsy else (0, 255, 0)

        cv2.putText(
            frame,
            f"{label} ({score:.2f})",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        return frame, is_drowsy, score