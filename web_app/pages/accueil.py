import base64
from html import escape
from pathlib import Path
from typing import Any, Dict

import streamlit as st

from utils.history import fetch_analyses


def _detect_image_mime(raw_bytes: bytes, suffix: str) -> str:
    """Détecte le vrai type MIME de l'image à partir de sa signature binaire."""
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"GIF8"):
        return "image/gif"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if suffix.lower() in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


def _load_image_data_uri(image_path: Path) -> str:
    """Charge une image locale et retourne son URI data:image/...;base64,..."""
    if not image_path.exists():
        return ""
    raw_bytes = image_path.read_bytes()
    mime = _detect_image_mime(raw_bytes, image_path.suffix)
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _render_html(markup: str) -> None:
    """Affiche du HTML brut sans indentation >= 4 espaces (évite les blocs code Markdown)."""
    clean_html = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(clean_html, unsafe_allow_html=True)


def _metric(value: Any, digits: int = 4) -> str:
    """Formate proprement une métrique numérique."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render_accueil_page(bundle: Any, metrics: Dict[str, Any]) -> None:
    m1 = metrics["modele_emotions"]
    m2 = metrics["modele_sentiment"]
    total_analyses = len(fetch_analyses())

    assets_dir = Path(__file__).resolve().parent.parent / "assets"
    hero_path = assets_dir / "hero_emotions_blue.png"
    hero_uri = _load_image_data_uri(hero_path)

    if hero_uri:
        hero_visual = f"""
            <div class="hero-visual">
                <img src="{hero_uri}"
                     alt="Illustration de l'analyse des émotions"
                     class="hero-image">
            </div>
        """
    else:
        hero_visual = """
            <div class="hero-visual hero-fallback" aria-label="Illustration des émotions">
                <span>😊</span><span>😢</span><span>😡</span><span>❤️</span><span>😮</span>
            </div>
        """

    # ---------------------------------------------------------
    # 1. BANNIÈRE DE PRÉSENTATION
    # ---------------------------------------------------------
    _render_html(
        f"""
        <section class="hero-banner">
            <div class="hero-copy">
                <div class="hero-badge">
                    PROJET MASTER · NLP ARABE &amp; DARIJA
                </div>
                <h1 class="hero-title">
                    Détection des émotions et des sentiments
                    dans les tweets arabes
                </h1>
                <p class="hero-subtitle">
                    Une plateforme académique qui exploite le traitement automatique
                    du langage naturel (NLP) et AraBERT pour analyser les textes en
                    arabe et en darija, reconnaître les émotions exprimées et déterminer
                    la polarité globale du sentiment.
                </p>
                <div class="hero-tags">
                    <span>Traitement du langage naturel</span>
                    <span>AraBERTv02-Twitter</span>
                    <span>Arabe &amp; Darija</span>
                </div>
            </div>
            {hero_visual}
        </section>
        """
    )

    # ---------------------------------------------------------
    # 2. INDICATEURS CLÉS
    # ---------------------------------------------------------
    _render_html('<div class="section-eyebrow">VUE D’ENSEMBLE</div>')
    _render_html('<h2 class="section-title">Le projet en quelques chiffres</h2>')

    kpis = [
        ("11", "Émotions détectées", "Modèle multi-label", "kpi-blue"),
        ("2", "Classes de polarité", "Positive · Negative", "kpi-cyan"),
        ("AraBERT", "Architecture NLP", "AraBERTv02-Twitter", "kpi-violet"),
        (str(total_analyses), "Analyses enregistrées", "Historique local", "kpi-blue"),
    ]
    cols = st.columns(4, gap="medium")
    for col, (value, label, note, css_class) in zip(cols, kpis):
        with col:
            _render_html(
                f"""
                <div class="kpi-box {css_class}">
                    <div class="kpi-value">{escape(value)}</div>
                    <div class="kpi-label">{escape(label)}</div>
                    <div class="kpi-note">{escape(note)}</div>
                </div>
                """
            )

    # ---------------------------------------------------------
    # 3. PRÉSENTATION DES DEUX MODÈLES
    # ---------------------------------------------------------
    _render_html('<div class="section-eyebrow">LES DEUX APPROCHES</div>')
    _render_html('<h2 class="section-title">Deux modèles complémentaires</h2>')
    _render_html(
        '<p class="section-intro">Le premier modèle identifie plusieurs émotions dans un même tweet ; '
        'le second classe le sentiment global en deux polarités.</p>'
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        _render_html(
            f"""
            <article class="model-card model-card-blue">
                <div class="model-card-top">
                    <div class="model-illustration emotion-illustration">
                        <span>😊</span><span>😢</span><span>😡</span>
                        <span>❤️</span><span>😮</span><span>🤢</span>
                    </div>
                    <div>
                        <span class="model-label">MODÈLE 1 · MULTI-LABEL</span>
                        <h3>Détection des 11 émotions</h3>
                        <p class="model-objective">
                            <b>Objectif :</b> identifier simultanément les émotions
                            présentes dans un tweet arabe ou en darija.
                        </p>
                    </div>
                </div>
                <div class="model-dataset">
                    <b>Dataset</b>
                    <span>SemEval-2018 Task 1 · Subtask 5 (arabe), enrichi de 480 tweets en darija.</span>
                </div>
                <div class="emotion-list">
                    <span>Anger</span><span>Anticipation</span><span>Disgust</span>
                    <span>Fear</span><span>Joy</span><span>Love</span>
                    <span>Optimism</span><span>Pessimism</span><span>Sadness</span>
                    <span>Surprise</span><span>Trust</span>
                </div>
                <div class="metric-row">
                    <span class="metric-chip">Test : {m1['n_test']} tweets</span>
                    <span class="metric-chip">Macro-F1 : {_metric(m1['macro_f1'])}</span>
                    <span class="metric-chip">Micro-F1 : {_metric(m1['micro_f1'])}</span>
                </div>
            </article>
            """
        )

    with col2:
        _render_html(
            f"""
            <article class="model-card model-card-cyan">
                <div class="model-card-top">
                    <div class="model-illustration sentiment-illustration">
                        <div><span class="sentiment-face positive-face">✓</span><b>Positive</b></div>
                        <div><span class="sentiment-face negative-face">×</span><b>Negative</b></div>
                    </div>
                    <div>
                        <span class="model-label">MODÈLE 2 · BINAIRE</span>
                        <h3>Classification de polarité</h3>
                        <p class="model-objective">
                            <b>Objectif :</b> déterminer si le sentiment global
                            exprimé dans un tweet est positif ou négatif.
                        </p>
                    </div>
                </div>
                <div class="model-dataset">
                    <b>Dataset</b>
                    <span>SemEval-2018 · V-oc (valence) ; les tweets neutres sont exclus pour la classification binaire.</span>
                </div>
                <div class="sentiment-classes">
                    <span class="positive-tag">✓ Positive</span>
                    <span class="negative-tag">× Negative</span>
                </div>
                <div class="metric-row">
                    <span class="metric-chip">Test : {m2['n_test']} tweets</span>
                    <span class="metric-chip">Accuracy : {float(m2['accuracy']) * 100:.2f} %</span>
                    <span class="metric-chip">Macro-F1 : {_metric(m2['macro_f1'])}</span>
                </div>
            </article>
            """
        )

    # ---------------------------------------------------------
    # 4. FONCTIONNEMENT GÉNÉRAL DU SYSTÈME
    # ---------------------------------------------------------
    _render_html('<div class="section-eyebrow">MÉTHODOLOGIE</div>')
    _render_html('<h2 class="section-title">Comment fonctionne le système ?</h2>')
    _render_html(
        """
        <div class="pipeline">
            <div class="pipeline-step"><span>01</span><b>Dataset</b><small>Collecte et préparation</small></div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step"><span>02</span><b>Nettoyage</b><small>Normalisation du texte</small></div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step"><span>03</span><b>Prétraitement</b><small>Préparation AraBERT</small></div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step"><span>04</span><b>Tokenisation</b><small>Séquences numériques</small></div>
            <div class="pipeline-arrow">→</div>
            <div class="pipeline-step pipeline-highlight"><span>05</span><b>Classification</b><small>Émotions / polarité</small></div>
        </div>
        """
    )

    # ---------------------------------------------------------
    # 5. DONNÉES UTILISÉES
    # ---------------------------------------------------------
    _render_html(
        """
        <div class="info-panel">
            <div class="panel-kicker">DONNÉES UTILISÉES</div>
            <h3>Deux ressources SemEval-2018</h3>
            <div class="dataset-line">
                <span class="dataset-icon">01</span>
                <div><b>Subtask 5 · Arabic emotion</b>
                <p>Base utilisée pour la reconnaissance multi-label des 11 émotions.</p></div>
            </div>
            <div class="dataset-line">
                <span class="dataset-icon cyan-icon">02</span>
                <div><b>V-oc · Valence</b>
                <p>Base utilisée pour construire la classification binaire Positive / Negative, en excluant la classe neutre.</p></div>
            </div>
        </div>
        """
    )

    # ---------------------------------------------------------
    # 6. ÉTAPES DU PROJET
    # ---------------------------------------------------------
    _render_html('<div class="section-eyebrow">PARCOURS DU PROJET</div>')
    _render_html('<h2 class="section-title">De la donnée à la prédiction</h2>')

    stages = [
        ("01", "Préparation des datasets", "Sélection des données SemEval-2018 adaptées à chaque tâche et préparation des tweets annotés."),
        ("02", "Nettoyage et normalisation", "Préparation des textes arabes et en darija avant leur passage dans le modèle."),
        ("03", "Prétraitement AraBERT", "Application du prétraitement adapté à l’architecture AraBERTv02-Twitter."),
        ("04", "Tokenisation", "Transformation des textes en identifiants numériques exploitables par le modèle."),
        ("05", "Entraînement et classification", "Apprentissage des deux approches : multi-label pour les émotions et binaire pour la polarité."),
        ("06", "Évaluation", "Analyse des performances à l’aide des métriques adaptées à chaque tâche."),
    ]
    stage_cols = st.columns(3, gap="medium")
    for index, (number, title, description) in enumerate(stages):
        with stage_cols[index % 3]:
            _render_html(
                f"""
                <div class="stage-card">
                    <span class="stage-number">{number}</span>
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """
            )

    # ---------------------------------------------------------
    # 7. NAVIGATION ET ACCÈS RAPIDE
    # ---------------------------------------------------------
    _render_html('<div class="section-eyebrow">EXPLORER LA PLATEFORME</div>')
    _render_html('<h2 class="section-title">Que souhaitez-vous faire ?</h2>')

    nav1, nav2, nav3 = st.columns(3, gap="medium")
    with nav1:
        _render_html('<div class="quick-card"><span>🧭</span><b>Comprendre la démarche</b><small>Consulter les étapes détaillées du projet.</small></div>')
        if st.button("Voir les étapes", key="home_go_etapes", type="secondary", width="stretch"):
            st.session_state["active_page"] = "etapes"
            st.rerun()
    with nav2:
        _render_html('<div class="quick-card"><span>🔎</span><b>Essayer les modèles</b><small>Soumettre un tweet arabe ou en darija.</small></div>')
        if st.button("Tester les modèles", key="home_go_test", type="primary", width="stretch"):
            st.session_state["active_page"] = "test_modeles"
            st.rerun()
    with nav3:
        _render_html('<div class="quick-card"><span>⚖️</span><b>Comparer les résultats</b><small>Explorer les performances des deux approches.</small></div>')
        if st.button("Comparer", key="home_go_comparaison", type="secondary", width="stretch"):
            st.session_state["active_page"] = "comparaison"
            st.rerun()

    _render_html(
        """
        <div class="home-footer">
            <b>Arabic Emotion Detection</b>
            <span>Projet académique · Master Sciences et Ingénierie des Données</span>
            <span>Analysez · Comprenez · Comparez</span>
        </div>
        """
    )
