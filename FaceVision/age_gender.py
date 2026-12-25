from pathlib import Path
import cv2
import numpy as np
from detector import ASSETS


class AgeGender:
    def __init__(self, path=""):
        if path:
            source = Path(path)
        else:
            source = ASSETS / "age_gender.onnx"
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(source.read_bytes(), np.uint8))
        self.estimate(np.zeros((62, 62, 3), np.uint8))

    def estimate(self, crop):
        blob = cv2.dnn.blobFromImage(crop, size=(62, 62), swapRB=False)
        self.net.setInput(blob)
        age, gender = self.net.forward(["age", "gender"])
        if age.size != 1 or gender.size != 2 or not np.isfinite(gender).all():
            raise ValueError("Неверные выходы модели.")
        years = round(float(age.item()) * 100)
        if gender.argmax() == 0:
            label = "Ж"
        else:
            label = "М"
        return f"{label}  ·  ≈ {years} г."
