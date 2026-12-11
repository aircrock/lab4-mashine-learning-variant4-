"""Извлечение признаков для классических и ансамблевых ML-алгоритмов."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from config import HISTOGRAM_BINS, PCA_COMPONENTS, SEED

def color_histograms(images: np.ndarray, bins: int = HISTOGRAM_BINS) -> np.ndarray:
    rows = []
    for image in images:
        parts = []
        for channel in range(3):
            hist, _ = np.histogram(image[:, :, channel], bins=bins, range=(0, 256))
            parts.extend((hist / max(1, hist.sum())).tolist())
        rows.append(parts)
    return np.asarray(rows, dtype=np.float32)


def extract_ml_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PCA по нормализованным пикселям + нормированные RGB-гистограммы."""
    flat_train = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    flat_test = X_test.reshape(len(X_test), -1).astype(np.float32) / 255.0
    scaler = StandardScaler()
    flat_train = scaler.fit_transform(flat_train)
    flat_test = scaler.transform(flat_test)
    n_components = min(PCA_COMPONENTS, len(X_train) - 1)
    pca = PCA(n_components=n_components, random_state=SEED, svd_solver="randomized")
    pca_train = pca.fit_transform(flat_train)
    pca_test = pca.transform(flat_test)

    hist_scaler = StandardScaler()
    hist_train = hist_scaler.fit_transform(color_histograms(X_train))
    hist_test = hist_scaler.transform(color_histograms(X_test))
    return np.hstack([pca_train, hist_train]).astype(np.float32), np.hstack([pca_test, hist_test]).astype(np.float32)
