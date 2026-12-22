"""
Script CLI pentru clasificarea unei singure radiografii alb-negru (Benign vs. Malign).

Exemplu de utilizare:
    python predict.py data/malign/malign_001.png
"""

import os
import sys
from src.eigen_classifier import EigenProstateClassifier
from src.utils import LABEL_NAMES, load_single_image

MODEL_PATH = os.path.join("results", "eigen_prostate_model.npz")
IMG_SIZE = (64, 64)


def main():
    if len(sys.argv) < 2:
        print("Utilizare: python predict.py <cale_catre_imagine>")
        print("Exemplu:   python predict.py data/malign/malign_001.png")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.isfile(image_path):
        print(f"Eroare: fișierul '{image_path}' nu există.")
        sys.exit(1)

    if not os.path.isfile(MODEL_PATH):
        print("Modelul antrenat nu există încă. Rulează mai întâi: python main.py")
        sys.exit(1)

    model = EigenProstateClassifier.load_model(MODEL_PATH)
    vec = load_single_image(image_path, img_size=IMG_SIZE)
    pred, confidence, dist_b, dist_m = model.predict_with_details(vec)

    print("\n=== REZULTAT CLASIFICARE RADIOGRAFIE ===")
    print(f"Fișier analizat:             {image_path}")
    print(f"Verdict algoritm:            {LABEL_NAMES[pred].upper()}")
    print(f"Scor de încredere (k-NN):    {confidence * 100:.1f}%")
    print(f"Distanță minimă spre Benign: {dist_b:.4f}")
    print(f"Distanță minimă spre Malign: {dist_m:.4f}")


if __name__ == "__main__":
    main()
