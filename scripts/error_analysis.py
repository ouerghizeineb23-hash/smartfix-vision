"""Error analysis: why does each method get some test images wrong?

Run: python scripts/error_analysis.py
Reads the evaluation results (run scripts/evaluate.py for both methods first) and
writes to results/<category>/errors/:
  errors.csv            one row per misclassified image, with diagnostics
  defects_compared.csv  size / contrast of defects A detected vs A missed
  errors_gallery.png    image | ground truth | map A | map B for every error
  score_margins.png     every test score relative to its method's threshold
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smartfix.config import CATEGORY, IMG_SIZE, RESULTS_DIR  # noqa: E402
from smartfix.data import load_test  # noqa: E402
from smartfix.pipeline import load_model  # noqa: E402

TOP_K = int(IMG_SIZE * IMG_SIZE * 0.01)   # pixels averaged by image_score (top 1 %)


def main():
    base = RESULTS_DIR / CATEGORY
    out = base / "errors"
    out.mkdir(parents=True, exist_ok=True)

    images, labels, gt, types, paths = load_test()
    files = [f"{t}/{p.name}" for t, p in zip(types, paths)]
    models = {m: load_model(method=m) for m in ("stat", "deep")}
    maps = {m: models[m].anomaly_maps(images) for m in models}
    scores = {m: np.array([models[m].image_score(a) for a in maps[m]]) for m in models}
    thr = {m: models[m].image_threshold for m in models}
    pred = {m: scores[m] > thr[m] for m in models}

    # Raw (unblurred) per-pixel z-score of Method A: how unusual is the defect itself?
    stat = models["stat"]
    z_raw = [(np.abs(im - stat.mean) / (stat.std + stat.eps)).max(axis=2) for im in images]
    # colour vs brightness change inside the defect
    gray = lambda x: x.mean(axis=2)  # noqa: E731

    rows = []
    for i, f in enumerate(files):
        d = gt[i]
        area = int(d.sum())
        row = {"file": f, "type": types[i], "label": int(labels[i]), "defect_px": area,
               "defect_vs_topk": round(area / TOP_K, 2) if area else None}
        if area:
            diff = np.abs(images[i] - stat.mean)[d]                    # n x 3
            row["z_mean_in_defect"] = float(z_raw[i][d].mean())
            row["brightness_change"] = float(np.abs(gray(images[i]) - gray(stat.mean))[d].mean())
            row["colour_change"] = float((diff.max(axis=1) - diff.min(axis=1)).mean())
        for m, tag in (("stat", "A"), ("deep", "B")):
            row[f"score_{tag}"] = float(scores[m][i])
            row[f"ratio_{tag}"] = float(scores[m][i] / thr[m])       # > 1 -> rejected
            row[f"pred_{tag}"] = int(pred[m][i])
            # where is the hottest point of the map: inside the defect?
            yx = np.unravel_index(np.argmax(maps[m][i]), maps[m][i].shape)
            row[f"peak_in_defect_{tag}"] = bool(d[yx]) if area else None
        rows.append(row)
    df = pd.DataFrame(rows)

    errors = df[(df.pred_A != df.label) | (df.pred_B != df.label)].copy()
    errors["error_A"] = np.where(errors.pred_A == errors.label, "",
                                 np.where(errors.label == 1, "défaut manqué", "fausse alarme"))
    errors["error_B"] = np.where(errors.pred_B == errors.label, "",
                                 np.where(errors.label == 1, "défaut manqué", "fausse alarme"))
    errors.round(3).to_csv(out / "errors.csv", index=False)

    defects = df[df.label == 1].copy()
    defects["group"] = np.where(defects.pred_A == 1, "détectés par A", "manqués par A")
    comp = defects.groupby("group")[["defect_px", "z_mean_in_defect", "brightness_change",
                                     "colour_change", "ratio_A", "ratio_B"]].median()
    comp.round(3).to_csv(out / "defects_compared.csv")

    # ---- figure 1: every error, image | ground truth | map A | map B ----
    idx = [files.index(f) for f in errors.file]
    fig, axes = plt.subplots(len(idx), 4, figsize=(12, 3 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        panels = [(images[i], "Image"), (gt[i], "Vérité terrain"),
                  (maps["stat"][i], f"Méthode A · score {scores['stat'][i]:.2f} / seuil {thr['stat']:.2f}"),
                  (maps["deep"][i], f"Méthode B · score {scores['deep'][i]:.2f} / seuil {thr['deep']:.2f}")]
        for c, (p, title) in enumerate(panels):
            ax = axes[r, c]
            if c == 2:
                ax.imshow(p, cmap="jet", vmin=0, vmax=3 * stat.pixel_threshold)
            elif c == 3:
                ax.imshow(p, cmap="jet", vmin=0, vmax=3 * models["deep"].pixel_threshold)
            else:
                ax.imshow(p, cmap="gray" if c == 1 else None)
            if c >= 2 and gt[i].any():
                ax.contour(gt[i], levels=[0.5], colors="white", linewidths=1)
            ax.set_title(title, fontsize=9); ax.axis("off")
        e = errors.iloc[r]
        what = " · ".join(x for x in [f"A : {e.error_A}" if e.error_A else "",
                                      f"B : {e.error_B}" if e.error_B else ""] if x)
        axes[r, 0].text(-0.05, 0.5, f"{e.file}\n{what}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "errors_gallery.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: score / threshold for every test image, both methods ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, (m, tag, name) in zip(axes, [("stat", "A", "Méthode A"), ("deep", "B", "Méthode B")]):
        for t, color in [("good", "#16A34A"), ("broken_large", "#7C3AED"),
                         ("broken_small", "#EA580C"), ("contamination", "#DC2626")]:
            sub = df[df.type == t]
            x = np.random.default_rng(0).normal(["good", "broken_large", "broken_small",
                                                 "contamination"].index(t), 0.08, len(sub))
            ax.scatter(x, sub[f"ratio_{tag}"], s=28, color=color, alpha=0.85, label=t)
        ax.axhline(1.0, color="black", ls="--", lw=1.2, label="seuil")
        ax.set_xticks(range(4)); ax.set_xticklabels(["good", "broken_large", "broken_small",
                                                     "contamination"])
        ax.set_yscale("log")
        ax.set_ylabel("score / seuil (échelle log)")
        ax.set_title(f"{name} : au-dessus de 1 → rejetée")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "score_margins.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("=== Errors ===")
    print(errors[["file", "defect_px", "defect_vs_topk", "z_mean_in_defect", "brightness_change",
                  "colour_change", "ratio_A", "ratio_B", "peak_in_defect_A", "peak_in_defect_B",
                  "error_A", "error_B"]].round(2).to_string(index=False))
    print("\n=== Defects: detected vs missed by Method A (medians) ===")
    print(comp.round(3).to_string())
    print(f"\n(top 1 % of the map = {TOP_K} pixels)")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
