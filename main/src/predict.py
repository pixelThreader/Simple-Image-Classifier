from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from data_loader import preprocess_shape_image

IMAGE_PATH = Path("main/data/test/Screenshot_2.jpg")
MODEL_PATH = Path("main/models/best_model.joblib")
CLASSES_PATH = Path("main/models/classes.json")
IMAGE_SIZE = 64


def load_image(image_path: str | Path, image_size: int) -> np.ndarray:
    img = Image.open(image_path)
    arr = preprocess_shape_image(img, (image_size, image_size))
    return arr[None, ...]


def main() -> None:
    model = joblib.load(MODEL_PATH)

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    x = load_image(IMAGE_PATH, image_size=IMAGE_SIZE)
    pred_id = int(model.predict(x)[0])
    pred_name = class_names[pred_id]

    print(f"Image: {IMAGE_PATH}")
    print(f"Predicted class: {pred_name} (id={pred_id})")

    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        print("Decision scores:", scores)
    elif hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)
        print("Probabilities:", probs)


if __name__ == "__main__":
    main()
