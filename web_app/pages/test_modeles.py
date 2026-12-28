import hashlib

import plotly.graph_objects as go
import streamlit as st

from utils.history import save_analysis
from utils.model_loader import WebModelBundle
from utils.prediction import (
    MODEL_CHOICE_EMOTIONS,
    MODEL_CHOICE_SENTIMENT,
    predict_tweet,
)
from utils.preprocessing import EXAMPLE_TWEETS, MAX_LENGTH
from utils.voice import transcribe_wav_bytes

# Seuil d'affichage demandé uniquement pour l'onglet Test des modèles (sans modifier seuils.npy)
DISPLAY_THRESHOLD_PCT = 30.0


def _build_filtered_emotions_chart(displayed_emotions: list) -> go.Figure:
    ordered = list(reversed(displayed_emotions))
    labels = [item["label_fr"] for item in ordered]
    probs = [item["prob_pct"] for item in ordered]
    colors = [item["color"] for item in ordered]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{p:.1f} %" for p in probs],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Score : %{x:.1f} %<extra></extra>",
        )
    )
    fig.add_vline(
        x=DISPLAY_THRESHOLD_PCT,
        line_width=2,
        line_dash="dash",
        line_color="#C46D4E",
        annotation_text="Seuil d'affichage 30 %",
        annotation_position="top right",
    )
    fig.update_layout(
        height=max(220, 62 * len(ordered) + 70),
        margin=dict(l=10, r=45, t=30, b=20),
        xaxis=dict(range=[0, 112], title="Score (%)", gridcolor="#E4DDD0"),
        yaxis=dict(title=""),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, sans-serif", size=12, color="#1E2D24"),
    )
    return fig


def _build_polarity_chart(sentiment_probs: dict) -> go.Figure:
    labels = ["Positive", "Negative"]
    values = [sentiment_probs["Positif"], sentiment_probs["Négatif"]]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=["#2D5A47", "#C46D4E"],
            text=[f"{v:.1f} %" for v in values],
            textposition="auto",
            hovertemplate="<b>%{x}</b> : %{y:.1f} %<extra></extra>",
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=15, r=15, t=15, b=15),
        yaxis=dict(range=[0, 108], title="Score (%)", gridcolor="#E4DDD0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        showlegend=False,
        font=dict(family="Segoe UI, sans-serif", size=12, color="#1E2D24"),
    )
    return fig


def render_test_modeles_page(bundle: WebModelBundle) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Inférence en lecture seule · AraBERT</div>
            <h1 class="hero-title">Test des modèles</h1>
            <p class="hero-subtitle">
                Saisissez ou dictez un tweet en arabe ou en darija, choisissez le modèle d'analyse
                et observez les prédictions en temps réel.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sa-card">', unsafe_allow_html=True)
    st.markdown("**Exemples rapides (Arabe standard & Darija) :**")
    ex_cols = st.columns(len(EXAMPLE_TWEETS))
    for idx, (col, (label, sample)) in enumerate(zip(ex_cols, EXAMPLE_TWEETS)):
        if col.button(label, key=f"test_ex_{idx}", width="stretch"):
            st.session_state["tweet_input"] = sample
            st.rerun()

    # Saisie vocale conservée
    with st.expander("Saisie vocale en arabe / Darija (Google Speech Recognition)", expanded=False):
        st.caption(
            "La dictée vocale utilise le micro de votre navigateur et l'API Google Speech Recognition "
            "(connexion Internet requise)."
        )
        v1, v2 = st.columns([1, 2])
        with v1:
            voice_lang_label = st.selectbox(
                "Langue dictée",
                ["Arabe standard (ar-SA)", "Darija marocaine (ar-MA)"],
                key="test_voice_lang",
            )
            voice_lang = "ar-MA" if "ar-MA" in voice_lang_label else "ar-SA"
        with v2:
            if hasattr(st, "audio_input"):
                audio_file = st.audio_input(
                    "Cliquez sur le micro pour dicter un tweet",
                    key="test_audio_input",
                )
            else:
                audio_file = st.file_uploader(
                    "Importer un fichier audio WAV",
                    type=["wav"],
                    key="test_audio_upload",
                )

        if audio_file is not None:
            wav_bytes = audio_file.getvalue()
            if wav_bytes:
                digest = hashlib.sha256(wav_bytes).hexdigest()
                if digest != st.session_state.get("last_audio_digest"):
                    with st.spinner("Transcription vocale en cours..."):
                        text, err, _ = transcribe_wav_bytes(wav_bytes, language=voice_lang)
                    st.session_state["last_audio_digest"] = digest
                    if err:
                        st.session_state["voice_error"] = err
                        st.session_state["voice_success"] = None
                    else:
                        st.session_state["voice_error"] = None
                        st.session_state["voice_success"] = text
                        st.session_state["tweet_input"] = text
                        selected_model = st.session_state.get("test_model_choice", MODEL_CHOICE_EMOTIONS)
                        res = predict_tweet(bundle, text, model_choice=selected_model)
                        save_analysis(res)
                        st.session_state["last_result"] = res
                        st.rerun()

        if st.session_state.get("voice_error"):
            st.error(st.session_state["voice_error"])
        elif st.session_state.get("voice_success"):
            st.success("Texte dicté transcrit, analysé et enregistré dans l'historique.")

    st.text_area(
        "Tweet en arabe ou en darija :",
        key="tweet_input",
        height=120,
        placeholder="اكتب التغريدة هنا... (مثال: الحمد لله اليوم فرحان بزاف 😊)",
    )

    c_model, c_btn, c_clear = st.columns([2.2, 1.1, 0.8])
    with c_model:
        model_choice = st.radio(
            "Modèle à utiliser :",
            [MODEL_CHOICE_EMOTIONS, MODEL_CHOICE_SENTIMENT],
            horizontal=True,
            key="test_model_choice",
        )
    with c_btn:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("Analyser le tweet", type="primary", width="stretch")
    with c_clear:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        clear_clicked = st.button("Effacer", key="test_clear_btn", width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    if clear_clicked:
        st.session_state["tweet_input"] = ""
        st.session_state["last_result"] = None
        st.session_state["voice_error"] = None
        st.session_state["voice_success"] = None
        st.rerun()

    if analyze_clicked:
        raw_text = st.session_state.get("tweet_input", "").strip()
        if not raw_text:
            st.warning("Veuillez saisir ou dicter un tweet avant de lancer l'analyse.")
        else:
            with st.spinner("Calcul des prédictions AraBERT en cours..."):
                res = predict_tweet(bundle, raw_text, model_choice=model_choice)
                save_analysis(res)
                st.session_state["last_result"] = res

    res = st.session_state.get("last_result")
    if res is None:
        return

    if res["arabic_ratio"] < 0.5:
        st.markdown(
            """
            <div class="callout-terracotta">
                <b>Avertissement linguistique :</b> le texte saisi contient moins de 50 % de lettres arabes.
                Les modèles AraBERT ont été entraînés pour les textes en arabe et en darija.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Affichage Modèle 1 : uniquement les émotions > 30 %
    # ------------------------------------------------------------------
    if res["emotions"]:
        displayed_emotions = [
            item for item in res["emotions"] if item["prob_pct"] > DISPLAY_THRESHOLD_PCT
        ]

        st.markdown('<div class="sa-card">', unsafe_allow_html=True)
        st.markdown("#### Résultat du modèle de détection des 11 émotions")
        

        if displayed_emotions:
            badges_html = "".join(
                f'<span class="emotion-badge" style="background-color:{item["color"]};">'
                f'{item["label_fr"]} · {item["prob_pct"]:.1f} %</span>'
                for item in displayed_emotions
            )
            st.markdown(badges_html, unsafe_allow_html=True)

            top_em = displayed_emotions[0]
            others = ", ".join(item["label_fr"] for item in displayed_emotions[1:])
            if others:
                explanation = (
                    f"L'émotion dominante est <b>{top_em['label_fr']}</b> ({top_em['prob_pct']:.1f} %), "
                    f"accompagnée de : <b>{others}</b>. Cela illustre la capacité multi-étiquettes du modèle à capter plusieurs nuances dans un même tweet."
                )
            else:
                explanation = (
                    f"Une seule émotion dépasse le seuil d'affichage de 30 % : "
                    f"<b>{top_em['label_fr']}</b> avec un score de <b>{top_em['prob_pct']:.1f} %</b>."
                )
            st.markdown(f'<div class="callout-sage">{explanation}</div>', unsafe_allow_html=True)

            st.plotly_chart(
                _build_filtered_emotions_chart(displayed_emotions),
                width="stretch",
            )
        else:
            st.markdown(
                """
                <div class="callout-terracotta">
                    <b>Aucune émotion ne dépasse 30 % pour ce tweet.</b><br>
                    Les probabilités calculées par le modèle pour les 11 émotions sont toutes inférieures ou égales à 30 %
                    (les scores complets ont toutefois été conservés dans l'historique).
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Affichage Modèle 2 : Polarité Positive / Negative
    # ------------------------------------------------------------------
    if res["sentiment_text"] is not None:
        is_pos = res["sentiment_label"] == 1
        polarity_en = "Positive" if is_pos else "Negative"
        pill_cls = "sentiment-pill-pos" if is_pos else "sentiment-pill-neg"

        st.markdown('<div class="sa-card">', unsafe_allow_html=True)
        st.markdown("#### Résultat du modèle de polarité (Positive / Negative)")

        col_s1, col_s2 = st.columns([1, 1.3])
        with col_s1:
            st.markdown(
                f'<span class="{pill_cls}">{polarity_en} · {res["sentiment_confidence_pct"]:.1f} %</span>',
                unsafe_allow_html=True,
            )
           
        with col_s2:
            st.plotly_chart(
                _build_polarity_chart(res["sentiment_probs"]),
                width="stretch",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Texte après prétraitement (Tweet_Clean)", expanded=False):
        st.markdown(f"**Tokens actifs :** `{res['token_count']} / {MAX_LENGTH}`")
        st.markdown("**Tweet original :**")
        st.markdown(f'<div class="rtl-box">{res["raw_tweet"]}</div>', unsafe_allow_html=True)
        st.markdown("**Tweet_Clean transmis au modèle :**")
        st.markdown(f'<div class="rtl-box">{res["cleaned_text"] or "—"}</div>', unsafe_allow_html=True)
