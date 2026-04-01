# Lightweight Image Classifier (scikit-learn)

This repo contains a simple image classifier in [main](main) using lightweight libraries only.

## What It Uses

- numpy
- pillow
- scikit-learn
- matplotlib
- joblib

## Folder Layout

- [main/src/train.py](main/src/train.py): trains model
- [main/src/predict.py](main/src/predict.py): predicts one image
- [main/src/generate_sample_data.py](main/src/generate_sample_data.py): creates demo circle/square/triangle data
- [main/models](main/models): saved model files (auto-generated)
- [main/reports](main/reports): metrics and confusion matrix (auto-generated)

## Run Steps

From repo root:

```powershell
uv run .\main\src\generate_sample_data.py
uv run .\main\src\train.py
uv run .\main\src\predict.py
```

## Use Your Own Data

Put images in class folders:

```text
main/data/raw/
	class_1/
		img1.jpg
		img2.jpg
	class_2/
		img3.jpg
```

Then edit [main/src/train.py](main/src/train.py):

- set DATA_DIR = "data/raw"
- set ALLOW_SAMPLE_FALLBACK = False

Run training again:

```powershell
uv run .\main\src\train.py
```

Then edit [main/src/predict.py](main/src/predict.py):

- set IMAGE_PATH to your test image path

Run prediction:

```powershell
uv run .\main\src\predict.py
```

## Notes

- If prediction keeps returning one class, retrain after confirming DATA_DIR points to your real dataset.
- The model is overwritten each time you run training.
