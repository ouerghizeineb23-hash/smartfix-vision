"""How many normal photos does each method need to learn a new bottle?

Run: python scripts/data_efficiency.py
For N = 5, 10, 20, 50, 100 and all 167 normal training images (several random
draws for small N), train Method A and Method B on only N images, choose the
thresholds on the same 42 validation images as usual, and evaluate on the full
test set. Writes results/<category>/data_efficiency/: results.csv, summary.csv,
data_efficiency.png
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from smartfix import metrics as M  # noqa: E402
from smartfix.config import CATEGORY, RESULTS_DIR  # noqa: E402
from smartfix.data import load_test, load_train_val  # noqa: E402
from smartfix.deep_model import DeepModel, extract_features, to_patches  # noqa: E402
from smartfix.stat_model import StatModel  # noqa: E402

SIZES = [5, 10, 20, 50, 100]
DRAWS = 5                     # random subsets per size (the full set is used once)
BANK_MAX = 17_100             # same memory-bank size as the main Method B model


def evaluate(model, val_maps, test_maps, labels):
    """Choose thresholds on validation (95th percentile, as in the main models),
    then measure on the test set."""
    val_scores = np.array([model.image_score(m) for m in val_maps])
    thr = float(np.percentile(val_scores, 95))
    scores = np.array([model.image_score(m) for m in test_maps])
    r = M.image_metrics(labels, scores, thr)
    return {"image_auroc": r["image_auroc"], "recall": r["recall"],
            "false_alarms": r["false_alarms"], "missed_defects": r["missed_defects"],
            "accuracy": r["accuracy"]}


def main():
    out = RESULTS_DIR / CATEGORY / "data_efficiency"
    out.mkdir(parents=True, exist_ok=True)
    train, val = load_train_val()
    test, labels, gt, types, _ = load_test()
    print(f"{len(train)} train / {len(val)} val / {len(test)} test images")

    t0 = time.perf_counter()
    print("Extracting ResNet18 features once for every image…")
    f_train, f_val, f_test = extract_features(train), extract_features(val), extract_features(test)
    print(f"  done in {time.perf_counter() - t0:.0f} s")

    rows = []
    plan = [(n, d) for n in SIZES for d in range(DRAWS)] + [(len(train), 0)]
    for k, (n, draw) in enumerate(plan, 1):
        idx = np.random.default_rng(1000 * n + draw).choice(len(train), n, replace=False)

        # Method A on n images
        a = StatModel.fit(train[idx])
        res_a = evaluate(a, a.anomaly_maps(val), a.anomaly_maps(test), labels)

        # Method B on n images (memory bank capped at the usual size)
        patches = to_patches(f_train[idx])
        keep = min(len(patches), BANK_MAX)
        sel = torch.randperm(len(patches), generator=torch.Generator().manual_seed(draw))[:keep]
        b = DeepModel(bank=patches[sel].contiguous(), mean=train[idx].mean(axis=0))
        res_b = evaluate(b, b._maps_from_features(f_val), b._maps_from_features(f_test), labels)

        for method, res in (("A", res_a), ("B", res_b)):
            rows.append({"n_train": n, "draw": draw, "method": method, **res})
        print(f"[{k}/{len(plan)}] N={n:>3} draw {draw}: "
              f"A AUROC {res_a['image_auroc']:.3f} rappel {res_a['recall']:.2f} FA {res_a['false_alarms']} | "
              f"B AUROC {res_b['image_auroc']:.3f} rappel {res_b['recall']:.2f} FA {res_b['false_alarms']}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    summary = (df.groupby(["method", "n_train"])
                 .agg(auroc_mean=("image_auroc", "mean"), auroc_min=("image_auroc", "min"),
                      auroc_max=("image_auroc", "max"), recall_mean=("recall", "mean"),
                      false_alarms_mean=("false_alarms", "mean"), draws=("draw", "count"))
                 .round(3).reset_index())
    summary.to_csv(out / "summary.csv", index=False)

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for method, color, name in (("A", "#F58518", "Méthode A"), ("B", "#4C78A8", "Méthode B")):
        s = summary[summary.method == method]
        axes[0].plot(s.n_train, s.auroc_mean, "o-", color=color, lw=2.5, label=name)
        axes[0].fill_between(s.n_train, s.auroc_min, s.auroc_max, color=color, alpha=0.18)
        axes[1].plot(s.n_train, 100 * s.recall_mean, "o-", color=color, lw=2.5, label=name)
    axes[0].set(title="AUROC selon le nombre de photos normales", ylabel="AUROC (niveau image)",
                ylim=(min(0.5, summary.auroc_min.min() - 0.02), 1.01))
    axes[1].set(title="Défauts détectés selon le nombre de photos", ylabel="Défauts détectés (%)",
                ylim=(0, 102))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100, len(train)])
        ax.set_xticklabels(["5", "10", "20", "50", "100", str(len(train))])
        ax.set_xlabel("Nombre de bouteilles normales pour apprendre (échelle log)")
        ax.grid(alpha=0.3); ax.legend(loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.02, "Bande colorée : du pire au meilleur des 5 tirages aléatoires. "
             "Seuils toujours choisis sur les 42 images de validation.", ha="center", fontsize=9,
             color="#475569")
    fig.tight_layout()
    fig.savefig(out / "data_efficiency.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Moyennes par taille ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
