"""Dataset loading and preprocessing.

Two binary classification tasks:
  - make_moons (2 features)
  - digits 3-vs-8, reduced to 4 features with PCA

Features are scaled to [0, pi] because they are consumed as rotation angles
by the angle-encoding circuit (a full period of RY is 2*pi; [0, pi] keeps
distinct inputs from wrapping onto the same state).
"""

import numpy as np
from sklearn.datasets import load_digits, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def _scale_and_pack(X_train, X_test, y_train, y_test):
    # Fit the scaler on the training set only — no test-set leakage.
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return (
        X_train.astype(np.float32),
        X_test.astype(np.float32),
        y_train.astype(np.float32),
        y_test.astype(np.float32),
    )


def load_moons(seed: int, n_samples: int = 200, noise: float = 0.2):
    """Two-moons dataset, 2 features, 70/30 split. Returns float32 arrays."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    return _scale_and_pack(X_train, X_test, y_train, y_test)


def load_digits_3v8(seed: int, n_components: int = 4):
    """Digits restricted to classes 3 and 8, PCA to 4 dims, 70/30 split."""
    digits = load_digits()
    mask = (digits.target == 3) | (digits.target == 8)
    X = digits.data[mask]
    y = (digits.target[mask] == 8).astype(int)  # 3 -> 0, 8 -> 1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    # PCA is fit on the training set only, like the scaler.
    pca = PCA(n_components=n_components, random_state=seed)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    return _scale_and_pack(X_train, X_test, y_train, y_test)


DATASETS = {"moons": load_moons, "digits_3v8": load_digits_3v8}
