"""SmartFix Vision - inspection app (entry point).

Run from the project root: streamlit run app/streamlit_app.py
Pages live in app/app_pages/, shared helpers in app/common.py,
theme in .streamlit/config.toml.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))         # app/ (common.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root

import streamlit as st  # noqa: E402

from common import ICON, LOGO, available_methods, get_inspector, warm_up  # noqa: E402
from smartfix.config import CATEGORY  # noqa: E402
from smartfix.pipeline import METHODS  # noqa: E402

st.set_page_config(page_title="SmartFix Vision", page_icon=str(ICON), layout="wide")
st.logo(str(LOGO), icon_image=str(ICON), size="large")

page = st.navigation(
    [
        st.Page("app_pages/accueil.py", title="Accueil", icon=":material/home:",
                default=True,
                help="Présentation du projet, résultats clés et accès rapide aux pages."),
        st.Page("app_pages/inspection.py", title="Inspection", icon=":material/center_focus_strong:",
                help="Inspecter une photo : verdict, zones défectueuses en rouge, "
                     "pourcentage de surface touchée."),
        st.Page("app_pages/ligne.py", title="Ligne de production", icon=":material/conveyor_belt:",
                help="Simulation d'une ligne : les pièces de test défilent et sont "
                     "acceptées ou rejetées en direct."),
        st.Page("app_pages/performances.py", title="Performances", icon=":material/monitoring:",
                help="Résultats de l'évaluation : comparaison Méthode A / Méthode B, "
                     "courbes ROC, erreurs."),
        st.Page("app_pages/historique.py", title="Historique", icon=":material/history:",
                help="Toutes les inspections effectuées dans l'application, avec statistiques "
                     "et export CSV."),
    ],
    position="top",
)

with st.sidebar:
    st.subheader("Configuration", icon=":material/tune:")
    st.selectbox("Méthode d'inspection", available_methods(), format_func=METHODS.get,
                 key="method",
                 help="Méthode A : référence statistique pixel par pixel (très rapide). "
                      "Méthode B : caractéristiques ResNet18 + plus proche voisin (plus précise).")
    try:
        model = get_inspector(st.session_state.method).model
        with st.container(horizontal=True):
            st.metric("Seuil image", f"{model.image_threshold:.2f}")
            st.metric("Seuil pixel", f"{model.pixel_threshold:.2f}")
    except FileNotFoundError:
        st.warning("Modèle non entraîné.", icon=":material/warning:")
    st.caption(f"Jeu de données : MVTec AD · catégorie **{CATEGORY}**")
    st.caption("Seuils choisis sur la validation (95ᵉ percentile des pièces normales).")

warm_up()   # once per server start: both models loaded, so switching method is instant
page.run()
