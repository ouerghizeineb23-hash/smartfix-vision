"""Robustness test: what happens when shooting conditions change?

Run: python scripts/robustness.py
The trained models (and their thresholds) are kept as they are. The test images
are modified, one change at a time and at increasing strength: brightness,
contrast, yellow light, blur, noise, shift and rotation. For each case we measure
how many decisions stay correct, the false alarms on the 20 good bottles and the
defects still detected. Writes results/<category>/robustness/: results.csv,
robustness.png, examples.png
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smartfix import metrics as M  # noqa: E402
from smartfix.config import CATEGORY, RESULTS_DIR  # noqa: E402
from smartfix.data import load_test  # noqa: E402
from smartfix.pipeline import load_model  # noqa: E402


def _warp(img, m):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(1.0, 1.0, 1.0))  # white background


def brightness(img, f):
    return np.clip(img * f, 0, 1)


def contrast(img, f):
    return np.clip((img - 0.5) * f + 0.5, 0, 1)


def yellow(img, f):            # warmer light: less blue (channels are R, G, B)
    out = img.copy()
    out[..., 2] *= f
    return out


def blur(img, s):
    return img if s == 0 else cv2.GaussianBlur(img, (0, 0), s)


def noise(img, s, rng=np.random.default_rng(0)):
    return img if s == 0 else np.clip(img + rng.normal(0, s, img.shape).astype(np.float32), 0, 1)


def shift(img, px):
    return _warp(img, np.float32([[1, 0, px], [0, 1, px]]))


def rotate(img, deg):
    h, w = img.shape[:2]
    return _warp(img, cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0))


# name, function, levels (the first one is "no change"), how to write a level
PERTURBATIONS = [
    ("Luminosité", brightness, [1.0, 0.85, 0.7, 1.15, 1.3], lambda v: f"×{v:g}"),
    ("Contraste", contrast, [1.0, 0.8, 0.6, 1.2, 1.4], lambda v: f"×{v:g}"),
    ("Teinte jaune", yellow, [1.0, 0.95, 0.9, 0.8, 0.7], lambda v: f"bleu ×{v:g}"),
    ("Flou", blur, [0, 0.5, 1, 2, 3], lambda v: f"σ={v:g}"),
    ("Bruit", noise, [0, 0.01, 0.02, 0.04, 0.08], lambda v: f"σ={v:g}"),
    ("Décalage", shift, [0, 2, 4, 8, 16], lambda v: f"{v:g} px"),
    ("Rotation", rotate, [0, 2, 5, 10, 20], lambda v: f"{v:g}°"),
]


def main():
    out = RESULTS_DIR / CATEGORY / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    test, labels, *_ = load_test()
    models = {"A": load_model(method="stat"), "B": load_model(method="deep")}

    rows = []
    for name, fn, levels, fmt in PERTURBATIONS:
        for v in levels:
            imgs = np.stack([fn(im, v).astype(np.float32) for im in test])
            for m, model in models.items():
                scores = np.array([model.image_score(a) for a in model.anomaly_maps(imgs)])
                r = M.image_metrics(labels, scores, model.image_threshold)
                rows.append({"perturbation": name, "level": v, "level_label": fmt(v), "method": m,
                             "accuracy": r["accuracy"], "recall": r["recall"],
                             "false_alarms": r["false_alarms"], "image_auroc": r["image_auroc"]})
            a, b = rows[-2], rows[-1]
            print(f"{name:<13} {fmt(v):<10} A: correct {a['accuracy']:.0%} FA {a['false_alarms']:>2}/20 "
                  f"| B: correct {b['accuracy']:.0%} FA {b['false_alarms']:>2}/20")
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)

    # ---- figure: correct decisions and false alarms, one panel per change ----
    n = len(PERTURBATIONS)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.6), sharey="row")
    for j, (name, _, levels, fmt) in enumerate(PERTURBATIONS):
        sub = df[df.perturbation == name]
        order = sorted(levels, key=lambda v: abs(v - levels[0]))     # from "no change" to strongest
        xs = range(len(order))
        for m, color, label in (("A", "#F58518", "Méthode A"), ("B", "#4C78A8", "Méthode B")):
            s = sub[sub.method == m].set_index("level").loc[order]
            axes[0, j].plot(xs, 100 * s.accuracy, "o-", color=color, lw=2.2, label=label)
            axes[1, j].plot(xs, s.false_alarms, "o-", color=color, lw=2.2, label=label)
        for ax in axes[:, j]:
            ax.set_xticks(list(xs))
            ax.set_xticklabels([fmt(v) for v in order], rotation=35, fontsize=8)
            ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
        axes[0, j].set_title(name, fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Décisions correctes (%)")
    axes[1, 0].set_ylabel("Fausses alarmes (sur 20 bonnes)")
    axes[0, 0].set_ylim(0, 102); axes[1, 0].set_ylim(-0.5, 20.5)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Robustesse : les modèles ne changent pas, seules les conditions de prise de vue changent",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- figure: what the strongest change looks like on one good bottle ----
    good = test[np.where(labels == 0)[0][0]]
    fig, axes = plt.subplots(1, n + 1, figsize=(2.2 * (n + 1), 2.6))
    axes[0].imshow(good); axes[0].set_title("Originale", fontsize=9)
    for ax, (name, fn, levels, fmt) in zip(axes[1:], PERTURBATIONS):
        v = max(levels, key=lambda x: abs(x - levels[0]))
        ax.imshow(np.clip(fn(good, v), 0, 1)); ax.set_title(f"{name}\n{fmt(v)}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved to {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
