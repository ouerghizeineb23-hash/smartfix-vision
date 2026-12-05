"""Inspection page: one part -> verdict, red zones, % of surface."""
import random
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from common import (DEMO_IMAGES, bgr_to_rgb, current_method, inspector_or_stop,
                    test_examples)
from smartfix import history
from smartfix.config import CATEGORY, DATA_DIR
from smartfix.pipeline import METHODS

method = current_method()
inspector = inspector_or_stop(method)

st.title("Inspection d'une pièce", icon=":material/center_focus_strong:")
st.caption(f"Analyse avec **{METHODS[method]}** · changez de méthode dans le panneau latéral.")

def pick_random_part():
    """Button callback (runs before the rerun, so it may reset the pills widget)."""
    examples = test_examples()
    if examples:
        st.session_state["random_example"] = str(random.choice(examples))
        st.session_state["demo_choice"] = None


# --- choose the image: upload, demo part, or random test part ---
with st.container(border=True):
    left, right = st.columns([1, 1], vertical_alignment="top")
    uploaded = left.file_uploader("Importer une photo de la pièce",
                                  type=["png", "jpg", "jpeg", "bmp"])
    with right:
        demo = st.pills("Pièces de démonstration", list(DEMO_IMAGES), key="demo_choice",
                        help="« Petite casse » : manquée par la Méthode A, "
                             "détectée par la Méthode B.")
        st.button("Pièce de test aléatoire", icon=":material/casino:", width="stretch",
                  on_click=pick_random_part)

image_bgr, name = None, None
test_dir = DATA_DIR / CATEGORY / "test"
if uploaded is not None:
    data = uploaded.getvalue()
    image_bgr = (cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                 if data else None)
    name = uploaded.name
    if image_bgr is None:   # empty or corrupted file, or not really an image
        st.error(f"Impossible de lire « {name} » comme une image. Importez une photo "
                 "PNG, JPG ou BMP valide.", title="Fichier illisible", icon=":material/broken_image:")
        st.stop()
elif demo:
    path = test_dir / DEMO_IMAGES[demo]
    image_bgr, name = cv2.imread(str(path)), DEMO_IMAGES[demo]
elif "random_example" in st.session_state:
    p = Path(st.session_state["random_example"])
    image_bgr, name = cv2.imread(str(p)), f"{p.parent.name}/{p.name}"

if image_bgr is None:
    st.caption("Importez une image, choisissez une pièce de démonstration ou tirez une "
               "pièce de test au hasard.")
    st.stop()

r = inspector.inspect_part(image_bgr)
key = (name, method, round(r["score"], 6))
if st.session_state.get("last_saved") != key:   # avoid duplicates on rerun
    history.add(name, r, method)
    st.session_state["last_saved"] = key

# --- verdict ---
if r["is_defect"]:
    st.error(f"Pièce rejetée · {name}", title="Anomalie détectée", icon=":material/cancel:")
else:
    st.success(f"Pièce acceptée · {name}", title="Conforme", icon=":material/check_circle:")

margin = r["score"] - r["threshold"]
with st.container(horizontal=True):
    st.metric("Surface touchée", f"{r['defect_pct']:.2f} %", border=True,
              help="Part de la surface de la pièce couverte par les zones rouges")
    st.metric("Zones défectueuses", r["n_zones"], border=True)
    st.metric("Score d'anomalie", f"{r['score']:.2f}", border=True,
              delta=f"{margin:+.2f} vs seuil {r['threshold']:.2f}",
              delta_color="inverse",
              help="Au-dessus du seuil → anomalie. Le seuil est fixé sur des pièces "
                   "normales de validation.")
    st.metric("Temps de traitement", f"{r['time_ms']:.0f} ms", border=True)

# --- images ---
panels = [
    ("Image originale", ":material/image:", image_bgr),
    ("Zones défectueuses", ":material/crop_free:", r["overlay"]),
    ("Carte d'anomalie", ":material/thermostat:", r["heatmap"]),
]
for col, (title, icon, img) in zip(st.columns(3, border=True), panels):
    with col:
        st.markdown(f"{icon} **{title}**")
        st.image(bgr_to_rgb(img), width="stretch", alt=title)
st.caption("Carte d'anomalie : bleu = normal, rouge = très différent des pièces normales.")
