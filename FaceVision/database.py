import json
import hashlib
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from eigenfaces import Eigenfaces, SIZE


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class Database:
    def __init__(self, path):
        self.home = Path(path)
        self.faces = self.home / "faces"
        self.faces.mkdir(parents=True, exist_ok=True)
        self.index = self.home / "people.json"
        self.cache = self.home / "model.npz"
        self.people = {}
        if self.index.exists():
            self.people = json.loads(self.index.read_text("utf-8"))
        if not isinstance(self.people, dict):
            raise ValueError("Повреждён список людей.")
        for key, name in self.people.items():
            if len(key) != 32 or not key.isalnum() or not isinstance(name, str):
                raise ValueError("Повреждён список людей.")
        self.reload()

    def reload(self):
        self.model = None
        self.entries = []
        self.broken = 0
        signature = hashlib.sha256(b"FaceVision-v1")
        for key in self.people:
            for path in sorted((self.faces / key).glob("*.png")):
                try:
                    data = path.read_bytes()
                    sample = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if sample is None or sample.shape != (SIZE, SIZE):
                        raise ValueError()
                except (ValueError, OSError, cv2.error):
                    self.broken += 1
                    continue
                self.entries.append((key, path, sample))
                signature.update(key.encode() + path.name.encode() + data)
        if len(self.entries) < 2:
            self.cache.unlink(missing_ok=True)
            return
        labels = []
        samples = []
        for key, path, sample in self.entries:
            labels.append(key)
            samples.append(sample)
        fingerprint = signature.hexdigest()
        if self.cache.exists():
            try:
                with np.load(self.cache, allow_pickle=False) as saved:
                    mean, basis, projections = saved["mean"], saved["basis"], saved["projections"]
                    k = len(basis)
                    if (
                        str(saved["fingerprint"]) == fingerprint
                        and np.array_equal(saved["labels"], labels)
                        and mean.shape == (SIZE * SIZE,)
                        and 0 < k < len(labels)
                        and basis.shape == (k, SIZE * SIZE)
                        and projections.shape == (len(labels), k)
                        and np.isfinite(mean).all()
                        and np.isfinite(basis).all()
                        and np.isfinite(projections).all()
                    ):
                        self.model = Eigenfaces(mean, basis, projections, saved["labels"])
                        return
            except Exception:
                pass
        self.cache.unlink(missing_ok=True)
        self.model = Eigenfaces.train(samples, labels)
        if self.model:
            temp = self.home / "model.tmp.npz"
            np.savez(
                temp,
                fingerprint=fingerprint,
                mean=self.model.mean,
                basis=self.model.basis,
                projections=self.model.projections,
                labels=self.model.labels,
            )
            temp.replace(self.cache)

    def save(self, name, samples, key=None):
        name = " ".join(name.split())
        if not 1 <= len(name) <= 40:
            raise ValueError("Введите имя длиной от 1 до 40 символов.")
        for other, value in self.people.items():
            if other != key and value.casefold() == name.casefold():
                raise ValueError("Имя уже есть. Выберите его из списка или уточните фамилию.")
        if key is None:
            if not samples:
                raise ValueError("Добавьте хотя бы один снимок.")
            key = uuid4().hex
        elif key not in self.people:
            raise ValueError("Человек отсутствует в базе.")
        folder = self.faces / key
        folder.mkdir(exist_ok=True)
        existing = set()
        for person, path, sample in self.entries:
            if person == key:
                existing.add(sample.tobytes())
        added = []
        try:
            for sample in samples:
                if sample.tobytes() in existing:
                    continue
                path = folder / (uuid4().hex + ".png")
                added.append(path)
                path.write_bytes(cv2.imencode(".png", sample)[1].tobytes())
                existing.add(sample.tobytes())
            updated = self.people.copy()
            updated[key] = name
            write_json(self.index, updated)
        except Exception:
            for path in added:
                path.unlink(missing_ok=True)
            raise
        self.people = updated
        self.reload()
        return key

    def remove(self, key, photo=None):
        if key not in self.people:
            return
        folder = self.faces / key
        if photo is not None:
            found = False
            for person, path, sample in self.entries:
                if person == key and path == photo:
                    found = True
                    break
            if not found:
                raise ValueError("Снимок не найден.")
            photo.unlink()
        else:
            for path in folder.glob("*.png"):
                path.unlink()
        if not any(folder.glob("*.png")):
            del self.people[key]
            write_json(self.index, self.people)
        self.reload()
