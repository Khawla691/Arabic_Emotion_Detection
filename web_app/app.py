from pathlib import Path

import streamlit as st

from pages.a_propos import render_a_propos_page
from pages.accueil import render_accueil_page
from pages.comparaison import render_comparaison_page
from pages.etapes import render_etapes_page
from pages.historique import render_historique_page
from pages.test_modeles import render_test_modeles_page
from utils.history import fetch_analyses, init_history_db
from utils.metrics import load_metrics_info
from utils.model_loader import MODELS_DIR, get_model_bundle
from utils.prediction import MODEL_CHOICE_EMOTIONS


WEB_APP_DIR = Path(__file__).resolve().parent
STYLE_PATH = WEB_APP_DIR / "assets" / "style.css"

NAV_PAGES = [
    ("accueil", "🌿  Accueil"),
    ("etapes", "🧭  Étapes du projet"),
    ("test_modeles", "🔎  Test des modèles"),
    ("comparaison", "⚖️  Comparaison"),
    ("historique", "🗂️  Historique"),
    ("a_propos", "🎓  À propos"),
]

st.set_page_config(
    page_title="Arabic Emotion Detection — Application Web",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _init_state() -> None:
    defaults = {
        "active_page": "accueil",
        "tweet_input": "",
        "test_model_choice": MODEL_CHOICE_EMOTIONS,
        "last_result": None,
        "last_audio_digest": None,
        "voice_error": None,
        "voice_success": None,
        "etape3_raw_tweet": "يا ربييي #الحمد_لله على النجاااح 😍🎉 https://example.com @user",
        "etape3_clean_steps": None,
        "module_name": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<p class="sidebar-brand-title">🌿 Arabic Emotion Detection</p>'
            '<div class="sidebar-brand-sub">AraBERTv02-Twitter · Master SID</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            "<p style='font-size:0.74rem; text-transform:uppercase; letter-spacing:0.06em; "
            "color:#C7D7C9; font-weight:700; margin:0.2rem 0 0.5rem 0;'>Navigation</p>",
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        for key, label in NAV_PAGES:
            btn_type = "primary" if active == key else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, width="stretch"):
                st.session_state["active_page"] = key
                st.rerun()

        st.markdown("<hr style='border-color: rgba(221,231,222,0.16); margin: 1.2rem 0;'>", unsafe_allow_html=True)
        total_saved = len(fetch_analyses())
        st.markdown(
            f"<div style='font-size:0.8rem; color:#DCE7DD; line-height:1.6;'>"
            f"<b>Modèles :</b> Lecture seule<br>"
            f"<code>{MODELS_DIR.name}/</code><br>"
            f"<b>Analyses enregistrées :</b> {total_saved}"
            f"</div>",
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]


def main() -> None:
    _load_css()
    _init_state()
    init_history_db()

    active_page = _render_sidebar()

    try:
        metrics = load_metrics_info()
    except Exception as exc:
        st.error(f"Erreur de chargement des métriques : {exc}")
        st.stop()

    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(f"Erreur de chargement des modèles AraBERT : {exc}")
        st.stop()

    if active_page == "accueil":
        render_accueil_page(bundle, metrics)
    elif active_page == "etapes":
        render_etapes_page(bundle, metrics)
    elif active_page == "test_modeles":
        render_test_modeles_page(bundle)
    elif active_page == "comparaison":
        render_comparaison_page(metrics)
    elif active_page == "historique":
        render_historique_page()
    else:
        render_a_propos_page()


if __name__ == "__main__":
    main()