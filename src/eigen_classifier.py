"""
Implementare pură (Algebră Liniară / NumPy) a algoritmului Eigenfaces (PCA prin SVD)
adaptat pentru clasificarea radiografiilor / scanărilor alb-negru de prostată (Benign vs. Malign).
"""

from typing import Tuple, Optional
import numpy as np


class EigenProstateClassifier:
    """
    Clasificator bazat pe subspații proprii (Eigenfaces / PCA prin Descompunerea Valorilor Singulare).

    Etape matematice:
      1. Se construiește matricea imaginilor X (d x n), fiecare coloană fiind o imagine aplatizată.
      2. Se calculează imaginea medie mu = (1/n) * sum(x_i) și matricea centrată A = X - mu.
      3. Se aplică Descompunerea Valorilor Singulare: A = U * Sigma * V^T.
         Coloanele lui U sunt vectorii proprii ai matricei de covarianță C = (1/(n-1)) * A * A^T,
         evitând calculul direct pe o matrice uriașă de dimensiune (d x d).
      4. Se rețin primii k vectori proprii (U_k) — „eigen-radiografiile” (echivalentul eigenfaces).
      5. Fiecare imagine se proiectează în subspațiul de dimensiune k: w = U_k^T * (x - mu).
      6. O imagine nouă se clasifică prin distanța euclidiană (k-NN ponderat) în spațiul proiectat.
    """

    def __init__(self, n_components: int = 20, k_neighbors: int = 3):
        self.n_components = n_components
        self.k_neighbors = k_neighbors

        self.mean_image_: Optional[np.ndarray] = None
        self.eigen_vectors_: Optional[np.ndarray] = None
        self.all_eigen_vectors_: Optional[np.ndarray] = None
        self.singular_values_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.train_projections_: Optional[np.ndarray] = None
        self.train_labels_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "EigenProstateClassifier":
        """Antrenează modelul pe setul de imagini X_train (dimensiune n x d)."""
        X_col = X_train.T  # fiecare coloană este o imagine: (d, n)
        n_samples = X_col.shape[1]

        # Pas 1: Imaginea medie și centrarea datelor
        self.mean_image_ = np.mean(X_col, axis=1, keepdims=True)
        A = X_col - self.mean_image_

        # Pas 2: Descompunerea Valorilor Singulare (SVD economic)
        U, S, _ = np.linalg.svd(A, full_matrices=False)

        self.all_eigen_vectors_ = U
        self.singular_values_ = S

        # Varianța explicată de fiecare componentă proprie (proporțională cu sigma_i^2)
        variances = (S ** 2) / max(1, n_samples - 1)
        total_var = np.sum(variances)
        self.explained_variance_ratio_ = variances / total_var if total_var > 0 else np.zeros_like(variances)

        # Pas 3: Selectarea primilor k vectori proprii
        k = min(self.n_components, U.shape[1])
        self.n_components = k
        self.eigen_vectors_ = U[:, :k]

        # Pas 4: Proiecția setului de antrenare în subspațiul propriu: W = U_k^T @ A  -> (k, n)
        self.train_projections_ = self.eigen_vectors_.T @ A
        self.train_labels_ = y_train.copy()
        return self

    def project(self, X: np.ndarray) -> np.ndarray:
        """Proiectează una sau mai multe imagini (n_samples, d) în subspațiul propriu (k, n_samples)."""
        if self.mean_image_ is None or self.eigen_vectors_ is None:
            raise RuntimeError("Modelul trebuie antrenat înainte de proiecție (apelează .fit()).")
        X_col = X.T if X.ndim == 2 else X.reshape(-1, 1)
        centered = X_col - self.mean_image_
        return self.eigen_vectors_.T @ centered

    def reconstruct(self, image_vec: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """
        Reconstruiește o imagine folosind primii k vectori proprii:
            x_rec = mu + U_k @ (U_k^T @ (x - mu))
        """
        if self.mean_image_ is None or self.all_eigen_vectors_ is None:
            raise RuntimeError("Modelul trebuie antrenat înainte de reconstrucție.")
        k_use = self.n_components if k is None else min(k, self.all_eigen_vectors_.shape[1])
        U_k = self.all_eigen_vectors_[:, :k_use]
        x_col = image_vec.reshape(-1, 1)
        weights = U_k.T @ (x_col - self.mean_image_)
        rec = self.mean_image_ + U_k @ weights
        return np.clip(rec.flatten(), 0.0, 1.0)

    def predict_with_details(self, image_vec: np.ndarray) -> Tuple[int, float, float, float]:
        """
        Clasifică o singură imagine și returnează detalii:
        (eticheta_prezisa, scor_incredere, distanta_minima_benign, distanta_minima_malign).
        """
        proj = self.project(image_vec)  # (k, 1)
        distances = np.linalg.norm(self.train_projections_ - proj, axis=0)

        k_nn = min(self.k_neighbors, len(distances))
        nearest_idx = np.argsort(distances)[:k_nn]
        nearest_dists = distances[nearest_idx]
        nearest_labels = self.train_labels_[nearest_idx]

        eps = 1e-8
        weights = 1.0 / (nearest_dists + eps)
        score_benign = float(np.sum(weights[nearest_labels == 0]))
        score_malign = float(np.sum(weights[nearest_labels == 1]))

        pred = 1 if score_malign > score_benign else 0
        confidence = max(score_benign, score_malign) / (score_benign + score_malign)

        dist_benign = float(np.min(distances[self.train_labels_ == 0]))
        dist_malign = float(np.min(distances[self.train_labels_ == 1]))
        return pred, confidence, dist_benign, dist_malign

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Clasifică un set de imagini X_test (dimensiune n_test x d)."""
        preds = [self.predict_with_details(img)[0] for img in X_test]
        return np.array(preds, dtype=np.int64)

    def save_model(self, filepath: str) -> None:
        """Salvează parametrii modelului antrenat într-un fișier .npz."""
        np.savez(
            filepath,
            n_components=self.n_components,
            k_neighbors=self.k_neighbors,
            mean_image=self.mean_image_,
            eigen_vectors=self.eigen_vectors_,
            all_eigen_vectors=self.all_eigen_vectors_,
            singular_values=self.singular_values_,
            explained_variance_ratio=self.explained_variance_ratio_,
            train_projections=self.train_projections_,
            train_labels=self.train_labels_,
        )

    @classmethod
    def load_model(cls, filepath: str) -> "EigenProstateClassifier":
        """Încarcă un model salvat anterior dintr-un fișier .npz."""
        data = np.load(filepath)
        model = cls(
            n_components=int(data["n_components"]),
            k_neighbors=int(data["k_neighbors"]),
        )
        model.mean_image_ = data["mean_image"]
        model.eigen_vectors_ = data["eigen_vectors"]
        model.all_eigen_vectors_ = data["all_eigen_vectors"]
        model.singular_values_ = data["singular_values"]
        model.explained_variance_ratio_ = data["explained_variance_ratio"]
        model.train_projections_ = data["train_projections"]
        model.train_labels_ = data["train_labels"]
        return model
