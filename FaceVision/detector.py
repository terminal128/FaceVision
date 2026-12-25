from pathlib import Path
from operator import itemgetter
import cv2
import numpy as np
from eigenfaces import SIZE

ASSETS = Path(__file__).resolve().parent / "assets"
cv2.setNumThreads(2)


def read_image(path):
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = None
    if data.size:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать изображение. Проверьте формат файла.")
    return image


def prepare(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    normalized = 128 + (small.astype(np.float32) - small.mean()) * 48 / max(small.std(), 12)
    return normalized.clip(0, 255).astype(np.uint8)


class Face:
    def __init__(self, box, crop, sample, attributes=""):
        self.box = box
        self.crop = crop
        self.sample = sample
        self.attributes = attributes

    def recognize(self, model, people, limit):
        self.person = None
        self.distances = None
        self.name = "Нет модели"
        if model is not None:
            self.person, self.distances, self.residual = model.compare(self.sample, limit)
            self.name = people.get(self.person, "Неизвестный")


class Detector:
    def __init__(self):

        xml = (ASSETS / "haar.xml").read_text(encoding="utf-8")
        storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        self.cascade = cv2.CascadeClassifier()
        if not self.cascade.read(storage.getFirstTopLevelNode()):
            raise ValueError("Не удалось загрузить каскад Хаара.")
        storage.release()

        weights = np.frombuffer((ASSETS / "yunet.onnx").read_bytes(), np.uint8)
        self.verifier = cv2.FaceDetectorYN.create(
            "onnx", weights, np.empty(0, np.uint8), (160, 160), 0.65
        )

    def confirmed(self, frame, box):
        x, y, w, h = box

        center = (x + w / 2, y + h / 2)
        region = cv2.getRectSubPix(frame, (2 * w, 2 * h), center)
        _, detections = self.verifier.detect(cv2.resize(region, (160, 160)))
        if detections is None:
            return False
        for left, top, width, height in detections[:, :4]:
            dx = abs(left + width / 2 - 80)
            dy = abs(top + height / 2 - 80)
            if dx <= 24 and dy <= 24 and 40 <= width <= 132 and 44 <= height <= 155:
                return True
        return False

    def find(self, frame, attributes=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1, 1440 / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = self.cascade.detectMultiScale(cv2.equalizeHist(gray), 1.1, 2, minSize=(40, 40))
        faces = []
        for box in sorted(boxes, key=itemgetter(0)):
            x, y, w, h = [round(float(n) / scale) for n in box]
            if not self.confirmed(frame, (x, y, w, h)):
                continue
            crop = frame[y : y + h, x : x + w].copy()
            description = ""
            if attributes:
                description = attributes.estimate(crop)
            faces.append(Face((x, y, w, h), crop, prepare(crop), description))
        return faces
