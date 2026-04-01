from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from sklearn.model_selection import train_test_split

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class LoadedDataset:
    images: np.ndarray
    labels: np.ndarray
    class_names: List[str]
    image_paths: List[str]


def _list_class_dirs(data_dir: Path) -> List[Path]:
    return sorted([p for p in data_dir.iterdir() if p.is_dir()])


def preprocess_shape_image(
    img: Image.Image, image_size: Tuple[int, int]
) -> NDArray[np.float32]:
    arr = np.asarray(img.convert("L").resize(image_size), dtype=np.float32) / 255.0

    # Keep strong edge-like strokes and suppress background/noise.
    threshold = float(min(0.7, arr.mean() + 1.5 * arr.std()))
    binary = (arr >= threshold).astype(np.float32)

    # Small dilation to make thin outlines more robust across image styles.
    dilated = binary.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        dilated = np.maximum(dilated, np.roll(binary, shift=(dy, dx), axis=(0, 1)))

    return dilated.astype(np.float32)


def load_images_from_class_folders(
    data_dir: str | Path, image_size: Tuple[int, int] = (64, 64)
) -> LoadedDataset:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")

    class_dirs = _list_class_dirs(root)
    if not class_dirs:
        raise ValueError(f"No class folders found in {root}")

    images: List[np.ndarray] = []
    labels: List[int] = []
    image_paths: List[str] = []
    class_names = [d.name for d in class_dirs]

    for class_id, class_dir in enumerate(class_dirs):
        files = sorted(
            [p for p in class_dir.rglob("*") if p.suffix.lower() in VALID_EXTENSIONS]
        )
        for file_path in files:
            img = Image.open(file_path)
            arr = preprocess_shape_image(img, image_size)
            images.append(arr)
            labels.append(class_id)
            image_paths.append(str(file_path))

    if not images:
        raise ValueError(f"No valid images found under {root}")

    return LoadedDataset(
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.int64),
        class_names=class_names,
        image_paths=image_paths,
    )


def split_dataset(
    dataset: LoadedDataset,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[
    NDArray[np.float32], NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]
]:
    x_train, x_val, y_train, y_val = train_test_split(
        dataset.images,
        dataset.labels,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.labels,
    )

    return (
        cast(NDArray[np.float32], np.asarray(x_train, dtype=np.float32)),
        cast(NDArray[np.float32], np.asarray(x_val, dtype=np.float32)),
        cast(NDArray[np.int64], np.asarray(y_train, dtype=np.int64)),
        cast(NDArray[np.int64], np.asarray(y_val, dtype=np.int64)),
    )
