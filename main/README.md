# Main Project Guide

This folder contains the runnable image classification project.

## Current Behavior

- Training script uses config variables inside [src/train.py](src/train.py)
- Prediction script uses config variables inside [src/predict.py](src/predict.py)
- Both scripts run without CLI arguments

## Run From Repo Root

```powershell
uv run .\main\src\generate_sample_data.py
uv run .\main\src\train.py
uv run .\main\src\predict.py
```

## Train On Your Own Images

Use this structure:

```text
main/data/raw/
  circle/
    001.jpg
  square/
    001.jpg
  triangle/
    001.jpg
```

Then edit [src/train.py](src/train.py):

- DATA_DIR = "data/raw"
- ALLOW_SAMPLE_FALLBACK = False

Run:

```powershell
uv run .\main\src\train.py
```

## Predict Your Image

Edit [src/predict.py](src/predict.py):

- IMAGE_PATH = Path("main/data/test/your_image.jpg")

Run:

```powershell
uv run .\main\src\predict.py
```

## Generated Files

- [models/best_model.joblib](models/best_model.joblib)
- [models/classes.json](models/classes.json)
- [reports/metrics.json](reports/metrics.json)
- [reports/classification_report.txt](reports/classification_report.txt)
- [reports/confusion_matrix.png](reports/confusion_matrix.png)
