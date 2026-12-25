from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import tempfile
import time
import numpy as np
from database import Database
from detector import Detector, prepare, read_image
from camera import Camera
from age_gender import AgeGender
from eigenfaces import Eigenfaces


class Tests(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a, self.b, self.c = np.random.default_rng(42).integers(
            0, 256, (3,100,100), dtype=np.uint8)

    def test_empty_and_duplicates(self):
        self.assertIsNone(Eigenfaces.train([],[]))
        self.assertIsNone(Eigenfaces.train([self.a,self.a], ["a","a"]))

    def test_recognition(self):
        model = Eigenfaces.train([self.a,self.b],["a","b"])
        self.assertEqual(model.compare(self.a,3000)[0], "a")
        self.assertEqual(model.compare(self.b,3000)[0], "b")
        self.assertIsNone(model.compare(self.c,3000)[0])
        self.assertAlmostEqual(float(np.linalg.norm(model.basis[0])),1, places=5)

    def test_retrain(self):
        db = Database(self.root)
        key = db.save("Тест", [self.a,self.a])
        self.assertIsNone(db.model)
        self.assertEqual(len(db.entries),1)
        db.save("Тест",[self.b],key)
        self.assertIsNotNone(db.model)
        with patch.object(Eigenfaces, "train", side_effect=AssertionError):
            again = Database(self.root)
            self.assertEqual(again.model.compare(self.a,3000)[0],key)
        db.cache.write_bytes(b"damaged")
        again = Database(self.root)
        self.assertEqual(again.model.compare(self.a,3000)[0],key)
        again.remove(key,again.entries[0][1])
        self.assertIsNone(again.model)
        self.assertFalse(again.cache.exists())
        again.remove(key)
        self.assertEqual(Database(self.root).people,{})

    def test_multiple_people(self):
        db = Database(self.root)
        key = db.save("Иван",[self.a])
        other = db.save("Анна",[self.b,self.c])
        db.save("Пётр",[],key)
        self.assertEqual(db.model.compare(self.b,3000)[0],other)
        self.assertRaises(ValueError,db.save,"Анна",[self.c])
        db.remove(other)
        self.assertEqual(db.people,{key:"Пётр"})

    def test_detector(self):
        frame = np.zeros((240,320,3),np.uint8)
        self.assertEqual(Detector().find(frame),[])
        self.assertEqual(prepare(frame).shape,(100,100))
        self.assertIn("≈",AgeGender().estimate(frame))
        file = self.root / "Ошибка.png"
        file.write_bytes(b"not an image")
        self.assertRaises(ValueError,read_image,file)

    @patch("camera.cv2.VideoCapture")
    def test_camera(self, video):
        stream = video.return_value
        stream.read.return_value = True,np.zeros((240,320,3),np.uint8)
        for _ in range(2):
            cam = Camera(0,True,"")
            for attempt in range(100):
                if cam.latest or cam.error:
                    break
                time.sleep(.02)
            cam.stop.set()
            cam.thread.join(3)
            self.assertFalse(cam.error)
            self.assertIsNotNone(cam.latest)
        self.assertEqual(stream.release.call_count,2)

    @patch("camera.cv2.VideoCapture")
    def test_missing_camera(self,video):
        video.return_value.isOpened.return_value=False
        cam = Camera(0,False,"")
        cam.thread.join(3)
        self.assertIn("недоступна",cam.error)
