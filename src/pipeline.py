"""Training normal-only SVM, evaluasi label uji, dan inferensi."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .features import feature_vector, patch_features, read_rgb, build_heatmap

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"


def category_paths(category: str, dataset_dir: Path = DATASET_DIR) -> tuple[Path, Path]:
    root = dataset_dir / category
    return root / "train" / "good", root / "test"


def category_names(dataset_dir: Path = DATASET_DIR) -> list[str]:
    if not dataset_dir.exists():
        return []
    return sorted(p.name for p in dataset_dir.iterdir()
                  if p.is_dir() and (p / "train" / "good").is_dir() and (p / "test").is_dir())


def images_in(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def all_test_samples(test_dir: Path) -> list[tuple[Path, int]]:
    if not test_dir.exists():
        return []
    pairs = []
    for folder in sorted(test_dir.iterdir()):
        if folder.is_dir():
            label = 0 if folder.name == "good" else 1
            for path in images_in(folder):
                pairs.append((path, label))
    return pairs


def fit(category: str, wavelet: str = "haar", level: int = 2,
        false_alarm_rate: float = 0.05, seed: int = 42) -> tuple[dict, dict]:
    train_dir, test_dir = category_paths(category)
    paths = images_in(train_dir)
    if len(paths) < 12:
        raise ValueError(f"Minimal 12 gambar train/good dibutuhkan; ditemukan {len(paths)}.")
    train_paths, val_paths = train_test_split(paths, test_size=0.2, random_state=seed)

    def features_for(paths_):
        return np.vstack([feature_vector(read_rgb(p), wavelet, level)[0] for p in paths_])

    X_train = features_for(train_paths)
    X_val = features_for(val_paths)
    model = make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"))
    model.fit(X_train)
    val_margins = model.decision_function(X_val).ravel()
    threshold = float(np.quantile(val_margins, false_alarm_rate))

    # Model patch terpisah: hanya menggunakan gambar normal train, bukan data uji.
    # Cap sampel untuk One-Class SVM agar tetap realistis di laptop biasa.
    patch_rng = np.random.default_rng(seed)
    p_vectors = []
    for p in train_paths:
        vec = patch_features(read_rgb(p), wavelet=wavelet)
        take = min(len(vec), 8)
        indices = patch_rng.choice(len(vec), size=take, replace=False)
        p_vectors.append(vec[indices])
    patch_X = np.vstack(p_vectors)
    if len(patch_X) > 1200:
        indices = patch_rng.choice(len(patch_X), size=1200, replace=False)
        patch_X = patch_X[indices]
    patch_model = make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"))
    patch_model.fit(patch_X)

    artifact = dict(category=category, wavelet=wavelet, level=level, image_size=256,
                    model=model, threshold=threshold, patch_model=patch_model,
                    train_count=len(train_paths), validation_count=len(val_paths),
                    seed=seed, false_alarm_rate=false_alarm_rate)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path(category))
    metrics = evaluate(artifact, test_dir)
    metrics.update(category=category, wavelet=wavelet, level=level,
                   train_count=len(train_paths), validation_count=len(val_paths))
    (MODEL_DIR / f"{category}_evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return artifact, metrics


def model_path(category: str) -> Path:
    return MODEL_DIR / f"{category}_oneclass_svm.joblib"


def load_model(category: str) -> dict:
    path = model_path(category)
    if not path.exists():
        raise FileNotFoundError(f"Model {category} belum ada. Latih terlebih dahulu.")
    # joblib hanya boleh dipakai untuk model yang dibuat sendiri (bukan upload tidak tepercaya).
    return joblib.load(path)


def predict(artifact: dict, rgb: np.ndarray, compute_heatmap: bool = True) -> dict:
    vec, energies = feature_vector(rgb, artifact["wavelet"], artifact["level"])
    margin = float(artifact["model"].decision_function(vec[None, :]).item())
    anomaly_score = float(artifact["threshold"] - margin)
    result = dict(prediction=1 if anomaly_score > 0 else 0,
                  score=anomaly_score, margin=margin, energies=energies)
    if compute_heatmap and artifact.get("patch_model") is not None:
        patch_vec = patch_features(rgb, wavelet=artifact["wavelet"])
        patch_anomaly = -artifact["patch_model"].decision_function(patch_vec).ravel()
        overlay, mask = build_heatmap(rgb, patch_anomaly)
        result.update(overlay=overlay, patch_mask=mask)
    return result


def evaluate(artifact: dict, test_dir: Path) -> dict:
    samples = all_test_samples(test_dir)
    if not samples:
        return dict(test_count=0, confusion_matrix=None, accuracy=None, precision=None,
                    recall=None, f1=None, roc_auc=None, support_good=0, support_anomaly=0)
    y_true, y_pred, scores = [], [], []
    for path, target in samples:
        prediction = predict(artifact, read_rgb(path), compute_heatmap=False)
        y_true.append(target)
        y_pred.append(prediction["prediction"])
        scores.append(prediction["score"])
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    auc = float(roc_auc_score(y_true, scores)) if len(set(y_true)) == 2 else None
    return dict(test_count=len(samples), confusion_matrix=confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
                accuracy=float(accuracy_score(y_true, y_pred)), precision=float(p[0]),
                recall=float(r[0]), f1=float(f1[0]), roc_auc=auc,
                support_good=int(sum(y == 0 for y in y_true)), support_anomaly=int(sum(y == 1 for y in y_true)))
