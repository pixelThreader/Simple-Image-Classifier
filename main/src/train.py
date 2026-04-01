from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_loader import load_images_from_class_folders, split_dataset
from features import FlattenPixels

# Edit these values directly, then run: uv run .\main\src\train.py
DATA_DIR = "data/sample"
IMAGE_SIZE = 64
TEST_SIZE = 0.2
MODELS_DIR = "models"
REPORTS_DIR = "reports"
ALLOW_SAMPLE_FALLBACK = False


def _resolve_project_path(input_path: str, project_root: Path) -> Path:
    path = Path(input_path)
    if path.is_absolute():
        return path

    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate

    return project_root / path


def _has_class_dirs(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(child.is_dir() for child in path.iterdir())


def _resolve_data_dir(
    input_path: str,
    project_root: Path,
    allow_sample_fallback: bool,
) -> Path:
    data_dir = _resolve_project_path(input_path, project_root)
    if input_path != "data/raw" and data_dir.exists():
        return data_dir

    if input_path == "data/raw" and _has_class_dirs(data_dir):
        return data_dir

    if input_path == "data/raw" and allow_sample_fallback:
        fallback = project_root / "data" / "sample"
        if _has_class_dirs(fallback):
            print(f"[info] {data_dir} missing/empty, using sample dataset: {fallback}")
            return fallback

    raise FileNotFoundError(
        f"Data directory missing/empty: {data_dir}. "
        "Add class folders and images, or pass --allow-sample-fallback for demo data."
    )


def build_models(random_state: int = 42) -> dict[str, tuple[Pipeline, dict]]:
    mlp_pipeline = Pipeline(
        [
            ("features", FlattenPixels()),
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    max_iter=800,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=random_state,
                ),
            ),
        ]
    )

    return {
        "raw_pixels_mlp": (
            mlp_pipeline,
            {
                "clf__hidden_layer_sizes": [(64,), (128,), (128, 64)],
                "clf__alpha": [0.0001, 0.001],
            },
        ),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    data_dir = _resolve_data_dir(
        DATA_DIR,
        project_root,
        allow_sample_fallback=ALLOW_SAMPLE_FALLBACK,
    )
    models_dir = _resolve_project_path(MODELS_DIR, project_root)
    reports_dir = _resolve_project_path(REPORTS_DIR, project_root)

    dataset = load_images_from_class_folders(
        data_dir, image_size=(IMAGE_SIZE, IMAGE_SIZE)
    )

    print(f"Using dataset: {data_dir}")
    print(f"Classes: {dataset.class_names}")

    X_train, X_val, y_train, y_val = split_dataset(dataset, test_size=TEST_SIZE)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    best_name = ""
    best_estimator = None
    best_f1 = -1.0
    leaderboard: list[dict[str, float | str]] = []

    for model_name, (pipeline, param_grid) in build_models().items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)

        y_pred = search.best_estimator_.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average="macro")

        leaderboard.append(
            {
                "model": model_name,
                "val_accuracy": round(float(acc), 4),
                "val_macro_f1": round(float(f1), 4),
            }
        )

        if f1 > best_f1:
            best_f1 = float(f1)
            best_name = model_name
            best_estimator = search.best_estimator_

    assert best_estimator is not None

    y_best = best_estimator.predict(X_val)
    report_text = str(
        classification_report(y_val, y_best, target_names=dataset.class_names)
    )

    print("Best model:", best_name)
    print("Validation macro F1:", round(best_f1, 4))
    print("\nClassification report:\n")
    print(report_text)

    joblib.dump(best_estimator, models_dir / "best_model.joblib")

    with open(models_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(dataset.class_names, f, indent=2)

    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "leaderboard": leaderboard,
                "best_macro_f1": best_f1,
            },
            f,
            indent=2,
        )

    with open(reports_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_val, y_best, display_labels=dataset.class_names, ax=ax
    )
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
