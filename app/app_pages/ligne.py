"""Production line page: test parts run past on a virtual conveyor."""
import random
import time

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from common import (KO_COLOR, OK_COLOR, bgr_to_rgb, current_method, inspector_or_stop,
                    test_examples, thumbnail)
from smartfix.pipeline import METHODS

method = current_method()
inspector = inspector_or_stop(method)

st.title("Ligne de production", icon=":material/conveyor_belt:")
st.caption(f"Les pièces du jeu de test défilent sur un convoyeur virtuel et sont inspectées "
           f"par **{METHODS[method]}**. Chaque décision est comparée à la vérité terrain.")

items = [(p, p.parent.name) for p in test_examples()]
if not items:
    st.error("Jeu de test introuvable dans data/mvtec.", icon=":material/error:")
    st.stop()

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    n_parts = c1.slider("Nombre de pièces", 10, len(items), min(40, len(items)))
    speed = c2.segmented_control("Vitesse du convoyeur", ["Rapide", "Normale", "Lente"],
                                 default="Normale", required=True)
    start = c3.button("Démarrer", type="primary", icon=":material/play_arrow:",
                      width="stretch")
delay = {"Rapide": 0.0, "Normale": 0.25, "Lente": 0.8}.get(speed or "Normale")


def render_kpis(df: pd.DataFrame, total: int):
    truth, pred = df.truth.to_numpy(), df.pred.to_numpy()
    with st.container(horizontal=True):
        st.metric("Inspectées", f"{len(df)} / {total}", border=True)
        st.metric("Acceptées", int((~pred).sum()), border=True)
        st.metric("Rejetées", int(pred.sum()), border=True)
        st.metric("Décisions correctes", f"{100 * (truth == pred).mean():.1f} %", border=True)
        st.metric("Défauts manqués", int((truth & ~pred).sum()), border=True,
                  help="Pièces défectueuses acceptées par erreur")
        st.metric("Fausses alarmes", int((~truth & pred).sum()), border=True,
                  help="Pièces conformes rejetées par erreur")
        st.metric("Cadence", f"{60000 / df.ms.mean():,.0f} pièces/min".replace(",", " "),
                  border=True,
                  help="Calculée sur le temps de traitement seul (sans le convoyeur)")


def render_summary(df: pd.DataFrame, method_used: str):
    st.subheader(f"Bilan de la série · {METHODS[method_used]}", icon=":material/summarize:")
    render_kpis(df, len(df))
    left, right = st.columns(2, border=True)
    with left:
        st.markdown(":material/grid_view: **Matrice de confusion**")
        cm = pd.DataFrame({
            "Vérité": ["Défectueuse", "Défectueuse", "Conforme", "Conforme"],
            "Décision": ["Rejetée", "Acceptée", "Rejetée", "Acceptée"],
            "n": [int((df.truth & df.pred).sum()), int((df.truth & ~df.pred).sum()),
                  int((~df.truth & df.pred).sum()), int((~df.truth & ~df.pred).sum())],
        })
        cm["correcte"] = np.where(
            (cm["Vérité"] == "Défectueuse") == (cm["Décision"] == "Rejetée"),
            "Décision correcte", "Erreur")
        base = alt.Chart(cm).encode(
            x=alt.X("Décision:N", sort=["Rejetée", "Acceptée"], title="Décision du système"),
            y=alt.Y("Vérité:N", sort=["Défectueuse", "Conforme"], title="Vérité terrain"))
        heat = base.mark_rect(cornerRadius=8).encode(
            color=alt.Color("correcte:N", legend=None,
                            scale=alt.Scale(domain=["Décision correcte", "Erreur"],
                                            range=[OK_COLOR, KO_COLOR])),
            tooltip=["Vérité", "Décision", "n"])
        text = base.mark_text(fontSize=30, fontWeight="bold", color="white").encode(text="n:Q")
        st.altair_chart((heat + text).properties(height=260),
                        alt="Matrice de confusion de la série")
    with right:
        st.markdown(":material/category: **Résultat par type de pièce**")
        per_type = (df.groupby("type")
                      .apply(lambda d: pd.Series({
                          "Pièces": len(d),
                          "Correctes": int((d.truth == d.pred).sum()),
                          "Taux de réussite": (d.truth == d.pred).mean()}),
                          include_groups=False)
                      .reset_index().rename(columns={"type": "Type"}))
        st.dataframe(per_type, hide_index=True,
                     column_config={"Taux de réussite": st.column_config.ProgressColumn(
                         format="percent", min_value=0, max_value=1)},
                     alt="Taux de réussite par type de pièce")
    errors = df[df.truth != df.pred]
    if len(errors):
        with st.container(border=True):
            st.markdown(f":material/search: **Erreurs à analyser ({len(errors)})**")
            st.image([thumbnail(cv2.imread(p), d) for p, d in zip(errors.path, errors.pred)],
                     caption=[f"{t} → {'rejetée' if d else 'acceptée'}"
                              for t, d in zip(errors.file, errors.pred)], width=132)
    else:
        st.success("Aucune erreur sur cette série de pièces.", icon=":material/verified:")


if start:
    st.session_state.pop("line", None)
    batch = random.sample(items, n_parts)
    progress = st.progress(0.0, text="Démarrage de la ligne…")
    kpi_slot, current_slot, belt_slot = st.empty(), st.empty(), st.empty()
    rows, belt = [], []
    for i, (path, dtype) in enumerate(batch, start=1):
        img = cv2.imread(str(path))
        r = inspector.inspect_part(img)
        truth, pred = dtype != "good", r["is_defect"]
        rows.append({"file": f"{dtype}/{path.name}", "path": str(path), "type": dtype,
                     "truth": truth, "pred": pred, "score": r["score"],
                     "defect_pct": r["defect_pct"], "ms": r["time_ms"]})
        df = pd.DataFrame(rows)

        progress.progress(i / n_parts, text=f"Pièce {i} / {n_parts}")
        with kpi_slot.container():
            render_kpis(df, n_parts)
        with current_slot.container(border=True):
            a, b = st.columns([1, 2], vertical_alignment="center")
            a.image(bgr_to_rgb(r["overlay"]), width="stretch",
                    caption=f"Pièce en cours : {dtype}/{path.name}")
            with b:
                if pred:
                    st.error(f"Rejetée · {r['defect_pct']:.1f} % de la surface touchée",
                             title="Anomalie détectée", icon=":material/cancel:")
                else:
                    st.success("Acceptée", title="Conforme", icon=":material/check_circle:")
                st.markdown(
                    f"Vérité terrain : **{'défectueuse (' + dtype + ')' if truth else 'conforme'}** "
                    f"· Décision {':green-badge[correcte]' if truth == pred else ':red-badge[erronée]'} "
                    f"· {r['time_ms']:.0f} ms")
        belt.insert(0, (thumbnail(img, pred), "rejetée" if pred else "acceptée"))
        belt = belt[:8]
        with belt_slot.container(border=True):
            st.markdown(":material/conveyor_belt: **Convoyeur — dernières pièces**")
            st.image([t for t, _ in belt], caption=[c for _, c in belt], width=110)
        if delay:
            time.sleep(delay)

    progress.progress(1.0, text="Série terminée")
    st.session_state["line"] = (df, method)
    for slot in (kpi_slot, current_slot, belt_slot):
        slot.empty()

if "line" in st.session_state:
    render_summary(*st.session_state["line"])
elif not start:
    st.caption("Choisissez le nombre de pièces et la vitesse, puis cliquez sur « Démarrer ».")
