"""Predict the age of every face in an image with the trained model."""
from pathlib import Path

import numpy as np
from joblib import load

from dataset import MAX_AGE, MIN_AGE
from faces import FaceReader

MODEL_PATH = Path(__file__).parent / "age_model.joblib"


class AgePredictor:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise SystemExit("No trained model yet. Run: python train.py path/to/images")
        self.model = load(model_path)["model"]
        self.reader = FaceReader()

    def predict(self, image):
        """Return a list of ((x, y, w, h), age) for a BGR image."""
        boxes, features = self.reader.read(image)
        if not boxes:
            return []
        ages = np.clip(self.model.predict(features), MIN_AGE, MAX_AGE)
        return [(box, int(round(age))) for box, age in zip(boxes, ages)]
