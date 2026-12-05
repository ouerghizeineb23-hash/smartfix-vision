"""Shared helpers for the SmartFix Vision app pages."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from smartfix.config import CATEGORY, DATA_DIR, RESULTS_DIR  # noqa: E402
from smartfix.pipeline import METHODS, Inspector, model_path  # noqa: E402

OK_COLOR, KO_COLOR = "#16A34A", "#DC2626"          # conforme / anomalie
METHOD_COLORS = {"stat": "#F58518", "deep": "#4C78A8"}
SHORT = {"stat": "Méthode A", "deep": "Méthode B"}
LOGO = APP_DIR / "assets" / "logo.svg"
ICON = APP_DIR / "assets" / "icon.svg"

# Hand-picked test images for the live demo (chosen so the story is clear):
DEMO_IMAGES = {
    "Conforme": "good/001.png",
    "Contamination": "contamination/011.png",
    "Grosse casse": "broken_large/011.png",
    "Petite casse": "broken_small/000.png",   # missed by Method A, caught by Method B
}


def available_methods() -> list[str]:
    return [m for m in METHODS if model_path(CATEGORY, m).exists()] or ["stat"]


def current_method() -> str:
    return st.session_state.get("method", available_methods()[0])


@st.cache_resource
def get_inspector(method: str) -> Inspector:
    return Inspector.load(method=method)


@st.cache_resource(show_spinner="Chargement des modèles…")
def warm_up() -> bool:
    """Load every trained model once and run one dummy inspection each, so the
    first real inspection (and switching to Method B) is instant during a demo."""
    import numpy as np
    for m in available_methods():
        try:
            get_inspector(m).inspect_part(np.full((256, 256, 3), 255, np.uint8))
        except FileNotFoundError:
            pass
    return True


def inspector_or_stop(method: str) -> Inspector:
    try:
        return get_inspector(method)
    except FileNotFoundError as e:
        st.error(f"Modèle introuvable. Lancez d'abord l'entraînement.\n\n{e}",
                 icon=":material/error:")
        st.stop()


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def test_examples() -> list[Path]:
    root = DATA_DIR / CATEGORY / "test"
    return sorted(root.glob("*/*.png")) if root.exists() else []


def thumbnail(image_bgr, is_defect: bool, size: int = 120):
    """Small RGB thumbnail with a green (accepted) or red (rejected) frame."""
    t = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    color = (38, 38, 220) if is_defect else (74, 163, 22)        # BGR of KO / OK
    t = cv2.copyMakeBorder(t, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=color)
    return bgr_to_rgb(t)


def results_dirs() -> dict[str, Path]:
    """Evaluation output folders that exist, per method."""
    base = RESULTS_DIR / CATEGORY
    dirs = {"stat": base, "deep": base / "deep"}
    return {m: d for m, d in dirs.items() if (d / "metrics.csv").exists()}


def load_metrics() -> dict[str, pd.Series]:
    return {m: pd.read_csv(d / "metrics.csv", index_col=0).iloc[:, 0]
            for m, d in results_dirs().items()}
