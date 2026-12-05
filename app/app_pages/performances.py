"""Model performance page: A vs B comparison on the test set."""
import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

from common import METHOD_COLORS, SHORT, load_metrics, results_dirs
from smartfix.pipeline import METHODS

st.title("Performances des modèles", icon=":material/monitoring:")
st.caption("Évaluation sur le jeu de test MVTec AD (83 images : 20 conformes, "
           "63 défectueuses). Seuils choisis sur la validation uniquement.")

res = results_dirs()
if not res:
    st.info("Aucun résultat : lancez `python scripts/evaluate.py` (et `--method deep`).",
            icon=":material/info:")
    st.stop()
metrics = load_metrics()
per_image = {m: pd.read_csv(d / "per_image.csv") for m, d in res.items()}

# --- KPI cards, B shown with its difference to A ---
for col, m in zip(st.columns(len(res), border=True), res):
    mt, ref = metrics[m], metrics.get("stat")
    show_delta = m != "stat" and ref is not None

    def delta(key, scale=1.0, digits=3, suffix=""):
        if not show_delta:
            return None
        return f"{(mt[key] - ref[key]) * scale:+.{digits}f}{suffix}"

    with col:
        st.subheader(METHODS[m],
                     icon=":material/functions:" if m == "stat" else ":material/neurology:")
        with st.container(horizontal=True):
            st.metric("AUROC image", f"{mt['image_auroc']:.3f}", delta("image_auroc"))
            st.metric("Défauts détectés", f"{100 * mt['recall']:.1f} %",
                      delta("recall", 100, 1, " pts"))
            st.metric("Fausses alarmes", f"{int(mt['false_alarms'])} / 20",
                      delta("false_alarms", digits=0), delta_color="inverse")
            st.metric("IoU moyen", f"{mt['mean_iou']:.3f}", delta("mean_iou"))
            st.metric("Temps / image", f"{mt['ms_per_image']:.0f} ms",
                      delta("ms_per_image", digits=0, suffix=" ms"), delta_color="inverse")

# --- ROC curves + detection per defect type ---
left, right = st.columns(2, border=True)
with left:
    st.markdown(":material/show_chart: **Courbes ROC (niveau image)**")
    roc_rows = []
    for m, df in per_image.items():
        fpr, tpr, _ = roc_curve(df.label, df.score)
        label = f"{SHORT[m]} (AUC {roc_auc_score(df.label, df.score):.3f})"
        roc_rows += [{"fpr": f, "tpr": t, "Méthode": label} for f, t in zip(fpr, tpr)]
    roc = pd.DataFrame(roc_rows)
    labels = list(dict.fromkeys(roc["Méthode"]))
    curves = alt.Chart(roc).mark_line(strokeWidth=3, interpolate="step-after").encode(
        x=alt.X("fpr:Q", title="Taux de fausses alarmes"),
        y=alt.Y("tpr:Q", title="Taux de détection"),
        color=alt.Color("Méthode:N", scale=alt.Scale(
            domain=labels, range=[METHOD_COLORS[m] for m in per_image]),
            legend=alt.Legend(orient="bottom", direction="vertical", title=None)))
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
    st.altair_chart((diag + curves).properties(height=330),
                    alt="Courbes ROC des deux méthodes")
with right:
    st.markdown(":material/bar_chart: **Taux de bonnes décisions par type de pièce**")
    rows = []
    for m, df in per_image.items():
        for t, d in df.groupby("type"):
            rows.append({"Type": t, "Méthode": SHORT[m], "Taux": (d.label == d.pred).mean(),
                         "IoU": d.iou.mean() if t != "good" else None})
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Type:N", title=None),
        yOffset="Méthode:N",
        x=alt.X("Taux:Q", title="Décisions correctes", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Méthode:N", scale=alt.Scale(
            domain=[SHORT[m] for m in per_image],
            range=[METHOD_COLORS[m] for m in per_image]),
            legend=alt.Legend(orient="bottom", direction="vertical", title=None)),
        tooltip=["Type", "Méthode", alt.Tooltip("Taux:Q", format=".0%"),
                 alt.Tooltip("IoU:Q", format=".2f")])
    st.altair_chart(chart.properties(height=330),
                    alt="Taux de bonnes décisions par type de pièce et par méthode")

# --- details ---
tab_ok, tab_ko, tab_thr, tab_table = st.tabs([
    ":material/check_circle: Réussites", ":material/error: Erreurs",
    ":material/tune: Étude du seuil", ":material/table: Tableau complet"])
for tab, fname in [(tab_ok, "gallery_success.png"), (tab_ko, "gallery_failures.png"),
                   (tab_thr, "threshold_study.png")]:
    with tab:
        for c, (m, d) in zip(st.columns(len(res)), res.items()):
            c.markdown(f"**{METHODS[m]}**")
            if (d / fname).exists():
                c.image(str(d / fname), width="stretch", alt=f"{fname} - {METHODS[m]}")
            else:
                c.caption("Aucune image (aucune erreur ou évaluation manquante).")
with tab_table:
    names = {"image_auroc": "AUROC image", "accuracy": "Précision globale (accuracy)",
             "precision": "Précision (precision)", "recall": "Rappel (défauts détectés)",
             "f1": "F1", "false_alarms": "Fausses alarmes", "missed_defects": "Défauts manqués",
             "pixel_auroc": "AUROC pixel", "mean_iou": "IoU moyen",
             "ms_per_image": "Temps par image (ms)", "image_threshold": "Seuil image",
             "pixel_threshold": "Seuil pixel"}
    table = pd.DataFrame({METHODS[m]: metrics[m] for m in res}).rename(index=names)
    st.dataframe(table.round(3), alt="Tableau complet des métriques")

# --- adapting to a new product, and robustness to shooting conditions ---
base = next(iter(res.values()))           # results/<category>/
eff_dir, rob_dir = base / "data_efficiency", base / "robustness"
if (eff_dir / "summary.csv").exists() or (rob_dir / "results.csv").exists():
    st.subheader("Adaptation et robustesse", icon=":material/science:")
    tab_eff, tab_rob = st.tabs([":material/photo_library: Nombre de photos nécessaires",
                                ":material/wb_sunny: Robustesse aux conditions de prise de vue"])
    with tab_eff:
        if (eff_dir / "summary.csv").exists():
            st.caption("Chaque méthode est entraînée avec seulement N bouteilles normales (5 tirages "
                       "aléatoires par taille), seuils toujours choisis sur la validation, puis évaluée "
                       "sur tout le jeu de test.")
            s = pd.read_csv(eff_dir / "summary.csv")
            wide = (s.assign(cell=lambda d: d.apply(
                        lambda r: f"AUROC {r.auroc_mean:.3f} · {100 * r.recall_mean:.1f} %", axis=1))
                     .pivot(index="n_train", columns="method", values="cell")
                     .rename(columns={"A": "Méthode A", "B": "Méthode B"}))
            wide.index.name = "Photos normales"
            left, right = st.columns([2, 3], vertical_alignment="center")
            left.dataframe(wide, alt="AUROC et défauts détectés selon le nombre de photos")
            left.success("Avec **5 photos** seulement, la méthode B détecte déjà **97,5 %** des "
                         "défauts : un nouveau produit s'apprend en quelques minutes.",
                         icon=":material/bolt:")
            right.image(str(eff_dir / "data_efficiency.png"), width="stretch",
                        alt="Performance selon le nombre de photos d'apprentissage")
        else:
            st.caption("Lancez `python scripts/data_efficiency.py`.")
    with tab_rob:
        if (rob_dir / "results.csv").exists():
            st.caption("Les modèles ne changent pas ; on modifie une seule condition à la fois sur les "
                       "images de test. « 76 % » de décisions correctes = tout est rejeté "
                       "(les 20 bonnes pièces deviennent des fausses alarmes).")
            st.image(str(rob_dir / "robustness.png"), width="stretch",
                     alt="Décisions correctes et fausses alarmes selon chaque changement")
            st.image(str(rob_dir / "examples.png"), width="stretch",
                     alt="Exemples des changements appliqués à une bouteille")
            a, b = st.columns(2)
            a.warning("**Méthode A** : très sensible à la lumière (−15 %), à la teinte (5 %) et à la "
                      "position (2 à 4 pixels). Elle exige un éclairage et une caméra fixes.",
                      icon=":material/light_mode:")
            b.info("**Méthode B** : supporte ±30 % de lumière, les teintes et 8 pixels de décalage, "
                   "mais a besoin d'images nettes (sensible au flou et au bruit).",
                   icon=":material/center_focus_strong:")
        else:
            st.caption("Lancez `python scripts/robustness.py`.")
