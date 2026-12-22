# Clasificarea Cancerului de Prostată folosind Eigenfaces (SVD / PCA)

Proiect de **Algebră Liniară** care adaptează algoritmul clasic de recunoaștere facială **Eigenfaces** (bazat pe valori/vectori proprii și **Descompunerea Valorilor Singulare — SVD**) pe imagini medicale alb-negru de prostată, pentru a clasifica fiecare imagine ca **Benign** (`0`) sau **Malign** (`1`).

Toată matematica de bază (centrare, SVD, proiecție în subspațiul propriu, reconstrucție și clasificare prin distanța euclidiană) este implementată **direct în NumPy**, fără biblioteci „black-box” de Machine Learning.

---

## Ideea matematică (Algebră Liniară)

1. **Vectorizarea imaginilor:** Fiecare imagine alb-negru (`64 × 64` pixeli) este transformată într-un vector coloană $x_i \in \mathbb{R}^{4096}$. Toate cele $n$ imagini de antrenare formează matricea $X \in \mathbb{R}^{d \times n}$.
2. **Centrarea datelor:** Se calculează imaginea medie $\mu = \frac{1}{n} \sum_{i=1}^{n} x_i$ și se construiește matricea centrată:
   $$A = X - \mu$$
3. **Descompunerea Valorilor Singulare (SVD):**
   $$A = U \Sigma V^T$$
   Coloanele matricei ortogonale $U$ sunt vectorii proprii ai matricei de covarianță $C = \frac{1}{n-1} A A^T$ (evitând calculul direct pe o matrice uriașă de $4096 \times 4096$), iar varianța explicată de fiecare componentă este proporțională cu $\sigma_i^2$.
4. **Proiecția în subspațiul propriu („Eigen-radiografii”):** Se păstrează primii $k$ vectori proprii ($U_k \in \mathbb{R}^{d \times k}$), iar fiecare imagine este reprezentată compact prin vectorul de coordonate:
   $$w = U_k^T (x - \mu) \in \mathbb{R}^k$$
5. **Clasificarea (Benign vs. Malign):** Pentru o imagine nouă, se calculează proiecția $w_{\text{test}}$ și **distanța euclidiană** față de imaginile de antrenare din subspațiul propriu, aplicând o regulă **k-NN ponderată** ($k_{\text{vecini}} = 3$) pentru decizia finală.

---

## Structura proiectului

```text
proiect-cancer-prostata-eigenfaces/
├── data/
│   ├── benign/                          # Imagini alb-negru benigne (eticheta 0)
│   └── malign/                          # Imagini alb-negru maligne (eticheta 1)
├── src/
│   ├── __init__.py
│   ├── eigen_classifier.py              # Clasa EigenProstateClassifier (SVD pur NumPy)
│   └── utils.py                         # Încărcare imagini, split stratificat, metrici
├── results/
│   ├── mean_and_eigenscans.png          # Imaginea medie + primele eigen-radiografii
│   ├── variance_and_accuracy.png        # Varianță cumulativă & Acuratețe vs. k
│   ├── confusion_matrix.png             # Matricea de confuzie pe setul de test
│   ├── predictions_grid.png             # Exemple vizuale de predicții (Real vs. Prezis)
│   ├── reconstruction.png               # Reconstrucție SVD cu k = 3, 10, 25, 50
│   └── eigen_prostate_model.npz         # Modelul antrenat salvat
├── main.py                              # Antrenare, evaluare și generare grafice
├── predict.py                           # Clasificarea unei singure radiografii din terminal
├── generate_dataset.py                  # Generatorul setului demonstrativ (reproductibil)
├── proiect_eigenfaces_prostata.ipynb    # Notebook Jupyter complet (teorie + cod)
├── requirements.txt
└── README.md
```

---

## Instalare și rulare

```bash
# 1. Instalarea dependențelor
pip install -r requirements.txt

# 2. Antrenarea modelului, evaluarea și generarea graficelor
python main.py

# 3. Clasificarea unei singure imagini (Benign sau Malign)
python predict.py data/malign/malign_005.png
python predict.py data/benign/benign_005.png
```

> **Folosirea unui dataset propriu (ex. Kaggle):**  
> Repository-ul include un set de date demonstrativ (`n = 160` imagini alb-negru, 80 benign și 80 malign) pentru a putea fi rulat imediat. Dacă vrei să testezi pe imagini medicale reale descărcate de pe Kaggle, este suficient să înlocuiești fișierele din `data/benign/` și `data/malign/` (acceptă `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`) și să rulezi din nou `python main.py`.

---

## Rezultate obținute (set de test: `n_test = 32`)

| Metrică | Valoare |
| :--- | :---: |
| Număr total imagini (`n`) | 160 (128 train / 32 test) |
| Număr optim de vectori proprii (`k`) | 5 |
| Varianță explicată (primii 5 vectori proprii) | 65.54% |
| **Acuratețe (Accuracy)** | **84.38%** |
| **Precizie (Precision)** | **86.67%** |
| **Sensibilitate (Recall)** | **81.25%** |
| **Specificitate** | **87.50%** |
| **Scor F1** | **83.87%** |

*Observație:* Un număr mic de componente ($k = 5$) obține cea mai bună generalizare, deoarece primele componente surprind structura anatomică și prezența leziunilor focale hipointense, în timp ce componentele cu rang foarte mare captează preponderent zgomotul specific scanărilor medicale.

### Vizualizări generate

#### 1. Imaginea medie și Eigen-radiografiile (vectorii proprii SVD)
![Mean and Eigenscans](results/mean_and_eigenscans.png)

#### 2. Varianța explicată și acuratețea în funcție de `k`
![Variance and Accuracy](results/variance_and_accuracy.png)

#### 3. Matricea de confuzie și exemple de predicții
![Confusion Matrix](results/confusion_matrix.png)
![Predictions Grid](results/predictions_grid.png)

#### 4. Reconstrucția unei imagini prin SVD
![SVD Reconstruction](results/reconstruction.png)
