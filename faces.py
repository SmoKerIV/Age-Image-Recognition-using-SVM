"""Find faces and turn each one into a feature vector with pretrained models."""
import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).parent / "models"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
DETECTOR = (
    f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
RECOGNIZER = (
    f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)
MAX_SIDE = 1024


def fetch_model(url, sha256):
    """Return the local path of a model, downloading it the first time."""
    path = MODELS_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"Downloading {path.name}...")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{path.name} does not match its expected checksum")
        MODELS_DIR.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)
    return str(path)


def read_image(path):
    """Read an image as BGR, or return None if it can't be read.

    cv2.imread fails on Windows when the path has Arabic letters in it,
    so read the bytes first.
    """
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class FaceReader:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            fetch_model(*DETECTOR), "", (320, 320), score_threshold=0.8
        )
        self.recognizer = cv2.FaceRecognizerSF.create(fetch_model(*RECOGNIZER), "")

    def read(self, image):
        """Return (boxes, features): one (x, y, w, h) and one vector per face."""
        scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, found = self.detector.detect(image)

        boxes, features = [], []
        for face in found if found is not None else []:
            aligned = self.recognizer.alignCrop(image, face)
            vector = self.recognizer.feature(aligned).flatten()
            features.append(vector / np.linalg.norm(vector))
            boxes.append(tuple(int(round(v / scale)) for v in face[:4]))
        return boxes, np.array(features, dtype=np.float32)
