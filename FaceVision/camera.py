import threading
import time
import cv2
from detector import Detector
from age_gender import AgeGender


class Camera:
    def __init__(self, index, enabled, path):
        self.stop = threading.Event()
        self.latest = None
        self.error = ""
        self.thread = threading.Thread(target=self.run, args=(index, enabled, path), daemon=True)
        self.thread.start()

    def run(self, index, enabled, path):
        stream = None
        try:
            detector = Detector()
            attributes = None
            if enabled:
                attributes = AgeGender(path)
            stream = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not stream.isOpened():
                stream.release()
                stream = cv2.VideoCapture(index)
            if not stream.isOpened():
                self.error = (
                    "Камера недоступна. Проверьте её номер, разрешения Windows и другие приложения."
                )
                return
            stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            previous = time.monotonic()
            while not self.stop.is_set():
                ok, frame = stream.read()
                if not ok:
                    self.error = "Не удалось получить кадр. Подключите камеру и повторите запуск."
                    break
                faces = detector.find(frame, attributes)
                now = time.monotonic()
                self.latest = frame, faces, 1 / max(0.001, now - previous)
                previous = now
        except Exception as error:
            self.error = f"Ошибка обработки видеопотока. {error}"
        finally:
            if stream is not None:
                stream.release()
