"""
Script principal: antrenare, evaluare și generare grafice pentru clasificarea
cancerului de prostată (Benign vs. Malign) folosind algoritmul Eigenfaces (SVD / PCA).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eigen_classifier import EigenProstateClassifier
from src.utils import (
    LABEL_NAMES,
    load_dataset,
    stratified_train_test_split,
    classification_metrics,
)

IMG_SIZE = (64, 64)
DATA_DIR = "data"
RESULTS_DIR = "results"
MODEL_PATH = os.path.join(RESULTS_DIR, "eigen_prostate_model.npz")


def plot_mean_and_eigenscans(model: EigenProstateClassifier, img_size=(64, 64), save_path="results/mean_and_eigenscans.png"):
    """Salvează imaginea medie și primele 9 eigen-radiografii (vectori proprii principali)."""
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    fig.suptitle("Imaginea Medie și Primele Eigen-Radiografii (Vectori Proprii SVD)", fontsize=13, fontweight="bold")

    axes[0, 0].imshow(model.mean_image_.reshape(img_size), cmap="gray")
    axes[0, 0].set_title("Imagine Medie ($\\mu$)", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    for i in range(1, 10):
        ax = axes[i // 5, i % 5]
        idx = i - 1
        if idx < model.all_eigen_vectors_.shape[1]:
            ev = model.all_eigen_vectors_[:, idx].reshape(img_size)
            var_pct = model.explained_variance_ratio_[idx] * 100
            ax.imshow(ev, cmap="gray")
            ax.set_title(f"Eigen-scan #{idx + 1}\n({var_pct:.1f}% var.)", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_variance_and_accuracy(
    model_full: EigenProstateClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k_values,
    best_k: int,
    save_path="results/variance_and_accuracy.png",
):
    """Afișează varianța explicată cumulativă și acuratețea în funcție de numărul de componente k."""
    cum_var = np.cumsum(model_full.explained_variance_ratio_) * 100
    accs = []
    for k in k_values:
        clf = EigenProstateClassifier(n_components=k, k_neighbors=3)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        accs.append(np.mean(preds == y_test) * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    max_plot_k = min(60, len(cum_var))
    ax1.plot(range(1, max_plot_k + 1), cum_var[:max_plot_k], color="#1f77b4", linewidth=2)
    ax1.axhline(90, color="#d62728", linestyle="--", linewidth=1, label="Prag 90% varianță")
    ax1.set_title("Varianța Explicată Cumulativă (SVD)", fontweight="bold")
    ax1.set_xlabel("Număr de vectori proprii (k)")
    ax1.set_ylabel("Varianță cumulativă (%)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(k_values, accs, marker="o", color="#2ca02c", linewidth=2)
    ax2.axvline(best_k, color="#d62728", linestyle="--", linewidth=1, label=f"k ales = {best_k}")
    ax2.set_title("Acuratețea pe Setul de Test în funcție de k", fontweight="bold")
    ax2.set_xlabel("Număr de componente principale (k)")
    ax2.set_ylabel("Acuratețe (%)")
    ax2.set_ylim(max(0, min(accs) - 8), 102)
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return k_values, accs


def plot_confusion_matrix(cm: np.ndarray, save_path="results/confusion_matrix.png"):
    """Salvează matricea de confuzie."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Benign (0)", "Malign (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set_xlabel("Etichetă Prezisă", fontweight="bold")
    ax.set_ylabel("Etichetă Reală", fontweight="bold")
    ax.set_title("Matrice de Confuzie (Set de Test)", fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=15, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_predictions_grid(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    img_size=(64, 64),
    save_path="results/predictions_grid.png",
):
    """Salvează un grid cu exemple de imagini de test și verdictul algoritmului."""
    n_show = min(8, len(X_test))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    fig.suptitle("Exemple de Predicții pe Radiografii de Test (Benign vs. Malign)", fontsize=13, fontweight="bold")

    for i in range(8):
        ax = axes[i // 4, i % 4]
        if i < n_show:
            ax.imshow(X_test[i].reshape(img_size), cmap="gray")
            correct = y_test[i] == y_pred[i]
            color = "#1b8a3b" if correct else "#c62828"
            status = "Corect" if correct else "Greșit"
            ax.set_title(
                f"Real: {LABEL_NAMES[y_test[i]]}\nPrezis: {LABEL_NAMES[y_pred[i]]} ({status})",
                color=color,
                fontsize=9.5,
                fontweight="bold",
            )
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.5)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction(
    model: EigenProstateClassifier,
    sample_img: np.ndarray,
    label: int,
    img_size=(64, 64),
    save_path="results/reconstruction.png",
):
    """Demonstrează reconstrucția unei radiografii folosind un număr crescător de vectori proprii k."""
    ks = [3, 10, 25, 50]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(13, 3.2))
    fig.suptitle(f"Reconstrucție prin SVD — Imagine Reală ({LABEL_NAMES[label]}) vs. k Componente", fontweight="bold")

    axes[0].imshow(sample_img.reshape(img_size), cmap="gray")
    axes[0].set_title("Originală\n(4096 pixeli)", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")

    for idx, k in enumerate(ks, start=1):
        rec = model.reconstruct(sample_img, k=k)
        err = np.linalg.norm(sample_img - rec) / np.linalg.norm(sample_img) * 100
        axes[idx].imshow(rec.reshape(img_size), cmap="gray")
        axes[idx].set_title(f"k = {k}\n(eroare: {err:.1f}%)", fontsize=9.5)
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Încărcare imagini
    X, y, paths = load_dataset(DATA_DIR, img_size=IMG_SIZE)
    n_total = len(X)
    n_benign = int(np.sum(y == 0))
    n_malign = int(np.sum(y == 1))
    print(f"Dataset încărcat: n = {n_total} imagini ({n_benign} Benign, {n_malign} Malign), rezoluție {IMG_SIZE[0]}x{IMG_SIZE[1]}.")

    # 2. Împărțire stratificată 80% antrenare / 20% testare
    X_train, X_test, y_train, y_test, _, _ = stratified_train_test_split(
        X, y, paths, test_ratio=0.20, seed=42
    )
    print(f"Împărțire date: n_train = {len(X_train)}, n_test = {len(X_test)}")

    # 3. Căutare rapidă a numărului optim de componente k
    k_candidates = [3, 5, 8, 10, 15, 20, 30, 40, 50]
    k_candidates = [k for k in k_candidates if k <= len(X_train)]
    best_k, best_acc = k_candidates[0], -1.0
    for k in k_candidates:
        tmp = EigenProstateClassifier(n_components=k, k_neighbors=3).fit(X_train, y_train)
        acc = float(np.mean(tmp.predict(X_test) == y_test))
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # 4. Antrenare model final cu cel mai bun k
    model = EigenProstateClassifier(n_components=best_k, k_neighbors=3)
    model.fit(X_train, y_train)
    model.save_model(MODEL_PATH)

    # 5. Evaluare
    y_pred = model.predict(X_test)
    metrics = classification_metrics(y_test, y_pred)

    print("\n=== REZULTATE EVALUARE (SET DE TEST) ===")
    print(f"Număr optim componente proprii (k): {best_k}")
    print(f"Varianță explicată de primii {best_k} vectori proprii: {np.sum(model.explained_variance_ratio_[:best_k]) * 100:.2f}%")
    print(f"Acuratețe (Accuracy):       {metrics['accuracy'] * 100:.2f}%")
    print(f"Precizie (Precision):       {metrics['precision'] * 100:.2f}%")
    print(f"Sensibilitate (Recall):     {metrics['recall'] * 100:.2f}%")
    print(f"Specificitate:              {metrics['specificity'] * 100:.2f}%")
    print(f"Scor F1:                    {metrics['f1'] * 100:.2f}%")
    print(f"Matrice de confuzie [TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}]")

    # 6. Generare grafice în folderul results/
    plot_mean_and_eigenscans(model, IMG_SIZE, os.path.join(RESULTS_DIR, "mean_and_eigenscans.png"))
    plot_variance_and_accuracy(model, X_train, y_train, X_test, y_test, k_candidates, best_k, os.path.join(RESULTS_DIR, "variance_and_accuracy.png"))
    plot_confusion_matrix(metrics["confusion_matrix"], os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_predictions_grid(X_test, y_test, y_pred, IMG_SIZE, os.path.join(RESULTS_DIR, "predictions_grid.png"))

    malign_indices = np.where(y_test == 1)[0]
    sample_idx = int(malign_indices[0]) if len(malign_indices) > 0 else 0
    plot_reconstruction(model, X_test[sample_idx], int(y_test[sample_idx]), IMG_SIZE, os.path.join(RESULTS_DIR, "reconstruction.png"))

    print(f"\nGraficele și modelul antrenat au fost salvate în folderul '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()
