"""
Generator de set de date demonstrativ cu imagini medicale alb-negru (tip RMN T2 / ecografie prostată)
pentru rularea imediată și reproducerea proiectului.

Poți înlocui oricând imaginile din `data/benign` și `data/malign` cu un dataset real
(de ex. de pe Kaggle: Prostate MRI / Prostate Cancer Dataset) fără nicio modificare în cod.
"""

import os
import numpy as np
from PIL import Image, ImageFilter


def _make_prostate_scan(is_malign: bool, rng: np.random.Generator, size: int = 64) -> Image.Image:
    """Generează o imagine medicală sintetică alb-negru (secțiune axială de prostată)."""
    y, x = np.mgrid[0:size, 0:size]
    cx = size / 2.0 + rng.normal(0.0, 1.8)
    cy = size / 2.0 + rng.normal(0.0, 1.8)

    theta = rng.normal(0.0, 0.12)
    xr = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
    yr = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)

    pelvis_r = np.sqrt((xr / (size * 0.44)) ** 2 + (yr / (size * 0.39)) ** 2)
    img = np.clip(0.24 - 0.18 * pelvis_r, 0.03, 0.35)

    rectum_r = np.sqrt((xr / (size * 0.15)) ** 2 + ((yr - size * 0.27) / (size * 0.10)) ** 2)
    img -= 0.14 * np.exp(-2.8 * (rectum_r ** 2))

    rx = size * rng.uniform(0.22, 0.27)
    ry = size * rng.uniform(0.18, 0.23)
    gland_dist = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
    gland_mask = 1.0 / (1.0 + np.exp(10.0 * (gland_dist - 1.0)))

    tz_dist = np.sqrt((xr / (rx * 0.62)) ** 2 + ((yr + size * 0.03) / (ry * 0.60)) ** 2)
    tz_mask = 1.0 / (1.0 + np.exp(9.0 * (tz_dist - 1.0)))

    peripheral_intensity = rng.uniform(0.62, 0.78)
    tz_intensity = rng.uniform(0.42, 0.56)

    img = img * (1.0 - gland_mask) + peripheral_intensity * gland_mask
    img = img * (1.0 - 0.55 * tz_mask) + tz_intensity * (0.55 * tz_mask)

    capsule = np.exp(-((gland_dist - 1.0) / 0.07) ** 2)
    img -= 0.16 * capsule

    low_freq_noise = rng.normal(0.0, 0.045, size=(size, size))

    if not is_malign:
        if rng.random() < 0.55:
            nx = rng.uniform(-rx * 0.25, rx * 0.25)
            ny = rng.uniform(-ry * 0.20, ry * 0.10)
            nr = rng.uniform(3.5, 6.0)
            nodule = np.exp(-(((xr - nx) ** 2 + (yr - ny) ** 2) / (2.0 * nr ** 2)))
            img += rng.uniform(0.06, 0.14) * nodule * gland_mask
        if rng.random() < 0.12:
            sx = rng.choice([-1, 1]) * rng.uniform(rx * 0.35, rx * 0.6)
            sy = rng.uniform(ry * 0.1, ry * 0.45)
            shadow = np.exp(-(((xr - sx) ** 2 + (yr - sy) ** 2) / (2.0 * 4.5 ** 2)))
            img -= rng.uniform(0.10, 0.18) * shadow * gland_mask
    else:
        side = rng.choice([-1.0, 1.0])
        lx = side * rng.uniform(rx * 0.30, rx * 0.68)
        ly = rng.uniform(ry * 0.05, ry * 0.55)
        lr_x = rng.uniform(5.0, 9.2)
        lr_y = rng.uniform(4.2, 8.0)

        angle = np.arctan2(yr - ly, xr - lx)
        irregular = 1.0 + 0.22 * np.sin(3 * angle + rng.uniform(0, 6.28))
        lesion_r = np.sqrt(((xr - lx) / (lr_x * irregular)) ** 2 + ((yr - ly) / (lr_y * irregular)) ** 2)
        lesion = np.exp(-1.6 * (lesion_r ** 2))

        darkness = rng.uniform(0.28, 0.46)
        img -= darkness * lesion * np.clip(gland_mask + 0.25, 0.0, 1.0)

        bulge = np.exp(-(((xr - lx * 1.15) ** 2 + (yr - ly * 1.15) ** 2) / (2.0 * 5.0 ** 2)))
        img -= 0.10 * bulge

    speckle = rng.normal(0.0, 0.045, size=(size, size))
    img = img + low_freq_noise + speckle

    contrast = rng.uniform(0.90, 1.12)
    brightness = rng.uniform(-0.04, 0.04)
    img = np.clip((img - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    pil_img = Image.fromarray((img * 255).astype(np.uint8), mode="L")
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return pil_img


def generate_dataset(output_dir: str = "data", n_per_class: int = 80, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    benign_dir = os.path.join(output_dir, "benign")
    malign_dir = os.path.join(output_dir, "malign")
    os.makedirs(benign_dir, exist_ok=True)
    os.makedirs(malign_dir, exist_ok=True)

    for i in range(1, n_per_class + 1):
        img_b = _make_prostate_scan(is_malign=False, rng=rng)
        img_b.save(os.path.join(benign_dir, f"benign_{i:03d}.png"))

        img_m = _make_prostate_scan(is_malign=True, rng=rng)
        img_m.save(os.path.join(malign_dir, f"malign_{i:03d}.png"))

    print(f"Dataset generat cu succes: {n_per_class} imagini benign + {n_per_class} imagini malign în '{output_dir}/'.")


if __name__ == "__main__":
    generate_dataset()
