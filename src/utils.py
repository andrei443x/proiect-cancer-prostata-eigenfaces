"""Utilitare pentru încărcarea, preprocesarea și împărțirea setului de date."""

import os
from typing import Tuple, List
import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
LABEL_NAMES = {0: "Benign", 1: "Malign"}


def load_single_image(path: str, img_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """Încarcă o imagine, o convertește în alb-negru (grayscale), o redimensionează și o aplatizează."""
    with Image.open(path) as img:
        gray = img.convert("L").resize(img_size, Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float64) / 255.0
    return arr.flatten()


def load_dataset(
    data_dir: str = "data",
    img_size: Tuple[int, int] = (64, 64),
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Încarcă imaginile din folderele `data/benign` (eticheta 0) și `data/malign` (eticheta 1).

    Returns:
        X: matricea imaginilor, dimensiune (n, d), unde d = img_size[0] * img_size[1]
        y: vectorul etichetelor (0 = Benign, 1 = Malign), dimensiune (n,)
        paths: lista căilor către fișierele încărcate
    """
    class_folders = [("benign", 0), ("malign", 1)]
    images: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[str] = []

    for folder_name, label in class_folders:
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(
                f"Nu am găsit folderul '{folder_path}'. "
                "Asigură-te că ai structura data/benign și data/malign."
            )

        files = sorted(
            f for f in os.listdir(folder_path)
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
        )
        for filename in files:
            full_path = os.path.join(folder_path, filename)
            vec = load_single_image(full_path, img_size=img_size)
            images.append(vec)
            labels.append(label)
            paths.append(full_path)

    if not images:
        raise ValueError(f"Nu au fost găsite imagini valide în '{data_dir}'.")

    return np.array(images, dtype=np.float64), np.array(labels, dtype=np.int64), paths


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    paths: List[str],
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """Împărțire stratificată în set de antrenare și set de testare (păstrează proporția claselor)."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_ratio)))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    paths_arr = np.array(paths)
    return (
        X[train_idx],
        X[test_idx],
        y[train_idx],
        y[test_idx],
        paths_arr[train_idx].tolist(),
        paths_arr[test_idx].tolist(),
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculează matricea de confuzie și metricile de clasificare binară (0=Benign, 1=Malign)."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }
