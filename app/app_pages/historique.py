"""History page: every inspection done in the app, with statistics."""
import pandas as pd
import streamlit as st

from common import KO_COLOR, OK_COLOR, SHORT
from smartfix import history

st.title("Historique des inspections", icon=":material/history:")
st.caption("Chaque inspection de la page Inspection est enregistrée (base SQLite locale). "
           "La ligne de production, simulée, n'est pas enregistrée.")

df = history.load()
if df.empty:
    st.caption("Aucune inspection pour l'instant.")
    st.stop()

n = len(df)
n_ok = int((df.verdict == "conforme").sum())
with st.container(horizontal=True):
    st.metric("Inspections", n, border=True)
    st.metric("Taux de conformité", f"{100 * n_ok / n:.1f} %", border=True)
    st.metric("Anomalies", n - n_ok, border=True)
    st.metric("Temps moyen", f"{df.time_ms.mean():.0f} ms", border=True)

# Fixed column order + semantic colours: green = conforme, red = anomalie
verdict_cols = ["conforme", "anomalie détectée"]
verdict_colors = [OK_COLOR, KO_COLOR]

s1, s2 = st.columns(2, border=True)
with s1:
    st.markdown(":material/donut_small: **Verdicts**")
    counts = (df.verdict.value_counts().reindex(verdict_cols, fill_value=0)
                .to_frame().T.assign(total="Total").set_index("total"))
    st.bar_chart(counts, color=verdict_colors, stack=False, x_label="",
                 y_label="Nombre d'inspections", alt="Nombre d'inspections par verdict")
with s2:
    st.markdown(":material/calendar_month: **Inspections par jour**")
    per_day = (df.assign(jour=pd.to_datetime(df.timestamp).dt.strftime("%d/%m/%Y"))
                 .groupby(["jour", "verdict"]).size().unstack(fill_value=0)
                 .reindex(columns=verdict_cols, fill_value=0))   # day as text -> no hours on the axis
    st.bar_chart(per_day, color=verdict_colors, x_label="Jour",
                 y_label="Nombre d'inspections", alt="Inspections par jour et par verdict")

with st.container(border=True):
    st.markdown(":material/table_rows: **Toutes les inspections**")
    table = df.assign(
        timestamp=pd.to_datetime(df.timestamp),
        method=df["method"].map(SHORT).fillna(df["method"]),
        verdict=df.verdict.map({"conforme": "✅ conforme",
                                "anomalie détectée": "❌ anomalie détectée"}))
    st.dataframe(
        table[["timestamp", "filename", "verdict", "method", "score", "defect_pct",
               "n_zones", "time_ms"]],
        hide_index=True,
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Date", format="DD/MM/YYYY HH:mm"),
            "filename": "Fichier",
            "verdict": "Verdict",
            "method": "Méthode",
            "score": st.column_config.NumberColumn("Score", format="%.2f"),
            "defect_pct": st.column_config.NumberColumn("Surface touchée", format="%.2f %%"),
            "n_zones": "Zones",
            "time_ms": st.column_config.NumberColumn("Temps", format="%.0f ms"),
        },
        alt="Historique des inspections")
    with st.container(horizontal=True):
        st.download_button("Exporter en CSV", df.to_csv(index=False).encode("utf-8"),
                           "historique.csv", "text/csv", icon=":material/download:")
        if st.button("Vider l'historique", icon=":material/delete:"):
            history.clear()
            st.rerun()
