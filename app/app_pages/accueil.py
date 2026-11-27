"""Home page: project pitch, key results, how it works, quick access."""
import streamlit as st

from common import load_metrics

st.title("SmartFix Vision", icon=":material/precision_manufacturing:")
st.markdown("#### Détection automatique de défauts de surface sur pièces industrielles")
st.caption("Une photo de la pièce en entrée → un verdict, les zones défectueuses entourées "
           "en rouge et le pourcentage de surface touchée en sortie.")

# --- key results, read from the latest evaluation ---
metrics = load_metrics()
if metrics:
    a, b = metrics.get("stat"), metrics.get("deep")
    with st.grid(4, gap="small"):
        if b is not None:
            st.metric("Détection (B)", f"{100 * b['recall']:.0f} %", border=True,
                      help="Défauts détectés par la Méthode B sur le jeu de test "
                           "(63 pièces défectueuses)")
            st.metric("AUROC (B)", f"{b['image_auroc']:.3f}", border=True,
                      help="Méthode B : 1.0 = séparation parfaite conformes / défectueuses")
        if a is not None:
            st.metric("Fausses alarmes (A)", f"{int(a['false_alarms'])} / 20", border=True,
                      help="Méthode A : pièces conformes rejetées à tort")
            st.metric("Temps / pièce (A)", f"{a['ms_per_image']:.0f} ms", border=True,
                      help="Méthode A, sur un ordinateur portable sans GPU")

# --- how it works ---
st.subheader("Comment ça marche", icon=":material/route:")
steps = [
    (":material/photo_camera:", "1. Photo de la pièce",
     "L'opérateur importe une photo, ou les pièces défilent sur la ligne de production."),
    (":material/memory:", "2. Comparaison au « normal »",
     "**Méthode A** : chaque pixel est comparé à la bouteille moyenne (score z).  \n"
     "**Méthode B** : des descriptions ResNet18 sont comparées aux pièces normales."),
    (":material/fact_check:", "3. Verdict",
     "Conforme ou anomalie détectée, zones défectueuses en rouge et pourcentage de "
     "surface touchée, en quelques millisecondes."),
]
for col, (icon, title, text) in zip(st.columns(3, border=True), steps):
    with col:
        st.markdown(f"### {icon}")
        st.markdown(f"**{title}**")
        st.markdown(text)

# --- quick access ---
st.subheader("Explorer l'application", icon=":material/explore:")
links = [
    ("app_pages/inspection.py", "Inspecter une pièce", ":material/center_focus_strong:",
     "Importez une photo ou choisissez une pièce de démonstration."),
    ("app_pages/ligne.py", "Lancer la ligne de production", ":material/conveyor_belt:",
     "Simulation en direct : acceptation / rejet de chaque pièce."),
    ("app_pages/performances.py", "Voir les performances", ":material/monitoring:",
     "Comparaison des deux méthodes sur le jeu de test."),
]
for col, (path, label, icon, text) in zip(st.columns(3, border=True), links):
    with col:
        st.page_link(path, label=label, icon=icon)
        st.caption(text)

st.caption("Projet SmartFix Vision · Ines Oueslati & Zeineb Ouerghi · "
           "Données : MVTec Anomaly Detection (catégorie bottle).")
