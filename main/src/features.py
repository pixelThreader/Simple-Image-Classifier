from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class FlattenPixels(BaseEstimator, TransformerMixin):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FlattenPixels":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.reshape(X.shape[0], -1)


class IntensityHistogram(BaseEstimator, TransformerMixin):
    def __init__(self, bins: int = 32):
        self.bins = bins

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "IntensityHistogram":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        features = []
        for image in X:
            hist, _ = np.histogram(
                image, bins=self.bins, range=(0.0, 1.0), density=True
            )
            features.append(hist.astype(np.float32))
        return np.asarray(features)
