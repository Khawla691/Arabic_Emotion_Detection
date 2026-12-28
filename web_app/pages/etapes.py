import html
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.model_loader import WebModelBundle
from utils.preprocessing import (
    BASE_MODEL_NAME,
    EMOTION_COLORS,
    EMOTION_LABELS_FR,
    MAX_LENGTH,
    get_sample_emoji_descriptions,
)

FINAL_EMOTION_F1_SCORES = [
    ("Anger", 0.81),
    ("Anticipation", 0.32),
    ("Disgust", 0.63),
    ("Fear", 0.78),
    ("Joy", 0.85),
    ("Love", 0.79),
    ("Optimism", 0.79),
    ("Pessimism", 0.53),
    ("Sadness", 0.76),
    ("Surprise", 0.27),
    ("Trust", 0.32),
]

BINARY_EVAL_ROWS = [
    ("Precision", "98 %", "85 %"),
    ("Recall", "84 %", "98 %"),
    ("F1-score", "0.90", "0.91"),
    ("Support", "323", "296"),
]


def _render_step_card(
    step_num: int,
    title: str,
    body_html: str,
    terracotta: bool = False,
) -> None:
    """Affiche une carte d'étape épurée : titre principal suivi directement de l'explication."""
    cls = "timeline-step terracotta" if terracotta else "timeline-step"
    st.html(
        f"""
        <div class="{cls}">
            <div class="timeline-step-header">
                <span class="step-num">{step_num}</span>
                <h3 class="step-title">{title}</h3>
            </div>
            <div style="color:#202B43; font-size:0.93rem; line-height:1.65;">
                {body_html}
            </div>
        </div>
        """
    )


def _render_architecture_schema() -> None:
    """Schéma visuel complet du parcours d'un tweet, des données jusqu'aux deux modèles finaux."""
    st.html(
        """
        <div class="arch-schema">
            <h3 class="arch-schema-title">Schéma complet du fonctionnement du projet</h3>
            <p class="arch-schema-sub">
                Parcours d'un tweet arabe, de la collecte des datasets jusqu'aux prédictions des deux modèles AraBERT.
            </p>

            <div class="arch-flow">
                <div class="arch-box">
                    <div class="arch-box-head">
                        <span class="arch-num">1</span>
                        <h4>Collecte des données</h4>
                    </div>
                    <ul>
                        <li><b>SemEval-2018 Task 1 – Subtask 5 (E-c) :</b> classification multi-label des 11 émotions (+ 480 tweets marocains en darija).</li>
                        <li><b>SemEval-2018 Task 1 – V-oc :</b> analyse de la valence et de la polarité.</li>
                    </ul>
                </div>

                <div class="arch-box arch-cyan">
                    <div class="arch-box-head">
                        <span class="arch-num">2</span>
                        <h4>Prétraitement des tweets</h4>
                    </div>
                    <p>
                        Nettoyage du texte, normalisation des caractères arabes, suppression des caractères inutiles et
                        des diacritiques, traitement des hashtags et des emojis, préparation avec <b>AraBERT Preprocessor</b>.
                    </p>
                </div>

                <div class="arch-box">
                    <div class="arch-box-head">
                        <span class="arch-num">3</span>
                        <h4>Tokenisation</h4>
                    </div>
                    <p>
                        Le tokenizer AraBERT découpe le tweet nettoyé en tokens ou sous-mots afin de préparer
                        son traitement par le modèle.
                    </p>
                </div>
            </div>

            <div class="arch-arrow-row">↓ &nbsp; Passage aux représentations numériques et lots d'entraînement &nbsp; ↓</div>

            <div class="arch-flow">
                <div class="arch-box arch-cyan">
                    <div class="arch-box-head">
                        <span class="arch-num">4</span>
                        <h4>Encodage</h4>
                    </div>
                    <p>
                        Chaque token est associé à un identifiant numérique unique à partir du vocabulaire AraBERT.
                    </p>
                </div>

                <div class="arch-box">
                    <div class="arch-box-head">
                        <span class="arch-num">5</span>
                        <h4>Tensors et Datasets</h4>
                    </div>
                    <p>
                        Organisation des données en structures compatibles avec PyTorch :
                        <code>input_ids</code>, <code>attention_mask</code> et <code>labels</code>.
                    </p>
                </div>

                <div class="arch-box arch-cyan">
                    <div class="arch-box-head">
                        <span class="arch-num">6</span>
                        <h4>DataLoader</h4>
                    </div>
                    <p>
                        Les données sont distribuées au modèle sous forme de petits lots appelés <b>batches</b>,
                        avec une taille de batch de <b>16</b>.
                    </p>
                </div>
            </div>

            <div class="arch-arrow-row">↓ &nbsp; Traitement par le réseau Transformer &nbsp; ↓</div>

            <div class="arch-fork-banner">
                <h4>7. Modèle AraBERT</h4>
                <p>
                    <b>Embedding Layer :</b> transforme les identifiants des tokens en vecteurs numériques. &nbsp;·&nbsp;
                    <b>Transformer :</b> analyse les relations contextuelles entre les tokens afin de produire une représentation contextualisée du tweet.
                </p>
            </div>

            <div class="arch-arrow-row">↙ &nbsp; 8. Classification finale : deux branches spécialisées &nbsp; ↘</div>

            <div class="arch-branches">
                <div class="arch-branch arch-branch-m1">
                    <h5>Modèle 1 – Détection des émotions</h5>
                    <p>
                        Classification <b>multi-label</b> permettant d'identifier simultanément les
                        <b>11 émotions</b> (<i>Anger, Anticipation, Disgust, Fear, Joy, Love, Optimism, Pessimism, Sadness, Surprise, Trust</i>).
                    </p>
                </div>

                <div class="arch-branch arch-branch-m2">
                    <h5>Modèle 2 – Classification de la polarité</h5>
                    <p>
                        Classification <b>binaire</b> déterminant la polarité globale du tweet :
                        <b>Positive</b> ou <b>Negative</b>.
                    </p>
                </div>
            </div>
        </div>
        """
    )


def render_etapes_page(bundle: WebModelBundle, metrics: Dict[str, Any]) -> None:
    m1 = metrics["modele_emotions"]
    m2 = metrics["modele_sentiment"]
    par_emo = m1["par_emotion"]
    par_cls = m2["par_classe"]

    st.html(
        """
        <div class="hero-banner">
            <div class="hero-copy">
                <div class="hero-badge">Démarche scientifique et technique</div>
                <h1 class="hero-title">Étapes du projet</h1>
                <p class="hero-subtitle">
                    Parcours chronologique complet : préparation des datasets SemEval-2018, prétraitement arabe interactif,
                    architecture AraBERT et évaluation des modèles.
                </p>
            </div>
        </div>
        """
    )

    # ------------------------------------------------------------------
    # ÉTAPE 1 — Présentation du dataset SemEval-2018
    # ------------------------------------------------------------------
    _render_step_card(
        1,
        "Étape 1 — Présentation du dataset SemEval-2018",
        f"""
        <p style="margin-top:0;">
            <b>SemEval-2018 Task 1 (Affect in Tweets)</b> est un benchmark international de référence conçu pour
            l'analyse affective des messages courts sur les réseaux sociaux, incluant une piste dédiée à l'arabe.
            Ce corpus a été retenu car il reflète fidèlement la richesse expressive des tweets arabes (arabe standard,
            expressions dialectales et emojis) et propose des annotations standardisées reconnues dans la littérature NLP.
        </p>
        <ul>
            <li><b>Sous-tâche utilisée pour les émotions :</b> <i>Subtask 5 — E-c (Emotion Classification)</i>, formulée comme une classification multi-étiquettes.</li>
            <li><b>Partitions du dataset :</b> le corpus est structuré en trois ensembles — <code>train</code> (apprentissage), <code>validation</code> (ajustement des hyperparamètres et des seuils de décision) et <code>test</code> (évaluation finale sur <b>{m1['n_test']} tweets</b>).</li>
            <li><b>Enrichissement dialectal :</b> le modèle d'émotions a été entraîné en intégrant <b>480 tweets en darija ajoutés</b> afin d'améliorer la couverture du dialecte marocain.</li>
            <li><b>Les 11 émotions annotées :</b> <i>anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise, trust</i>.</li>
            <li><b>Colonnes et annotations :</b> chaque tweet dispose d'un identifiant, du texte brut du tweet et de <b>11 colonnes binaires (0 ou 1)</b> indiquant la présence simultanée possible de plusieurs émotions.</li>
        </ul>
        """,
    )

    emo_items_sorted = sorted(
        (
            (EMOTION_LABELS_FR.get(k, k), v["support"], EMOTION_COLORS.get(k, "#2878B8"))
            for k, v in par_emo.items()
        ),
        key=lambda x: x[1],
        reverse=True,
    )
    fig_s1 = go.Figure(
        go.Bar(
            x=[x[0] for x in emo_items_sorted],
            y=[x[1] for x in emo_items_sorted],
            marker_color=[x[2] for x in emo_items_sorted],
            text=[str(x[1]) for x in emo_items_sorted],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Support test : %{y} tweets<extra></extra>",
        )
    )
    fig_s1.update_layout(
        title=f"Distribution des supports par émotion sur le jeu de test SemEval-2018 (n = {m1['n_test']})",
        height=320,
        margin=dict(l=15, r=15, t=42, b=30),
        yaxis=dict(range=[0, 690], title="Nombre de tweets", gridcolor="#D8E6F3"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#153B66"),
    )
    st.plotly_chart(fig_s1, width="stretch")

    # ------------------------------------------------------------------
    # ÉTAPE 2 — Dataset SemEval-2018 V-oc
    # ------------------------------------------------------------------
    _render_step_card(
        2,
        "Étape 2 — Dataset SemEval-2018 V-oc (Valence Ordinal Classification)",
        f"""
        <p style="margin-top:0;">
            Pour la deuxième approche (polarité globale), le projet s'appuie sur la sous-tâche arabe
            <b>V-oc (Valence Ordinal Classification)</b> de SemEval-2018 Task 1.
        </p>
        <ul>
            <li><b>Fichiers utilisés :</b> <code>train</code>, <code>dev</code> et <code>test-gold</code> (<b>{m2['n_test']} tweets</b> retenus après filtrage pour l'évaluation binaire).</li>
            <li><b>Colonne « Intensity Class » :</b> échelle ordinale de valence allant de <b>-3 à +3</b> (de très négatif <code>-3</code> à très positif <code>+3</code>, avec <code>0</code> correspondant à l'état neutre).</li>
            <li><b>Transformation en polarité binaire :</b> les classes <code>-3, -2, -1</code> sont regroupées en polarité <b>Negative</b> et les classes <code>+1, +2, +3</code> en polarité <b>Positive</b>.</li>
            <li><b>Exclusion des tweets neutres :</b> les tweets de classe <code>0</code> (neutres) sont exclus afin de construire un classifieur binaire strict entre sentiment négatif et sentiment positif.</li>
            <li><b>Différence avec le dataset multi-label (Subtask 5) :</b> V-oc attribue <i>une seule</i> polarité globale exclusive par tweet, tandis que Subtask 5 autorise la cooccurrence de plusieurs émotions fines parmi 11 classes.</li>
        </ul>
        """,
        terracotta=True,
    )

    v_col1, v_col2 = st.columns([1.2, 1])
    with v_col1:
        voc_df = pd.DataFrame(
            [
                {"Aspect": "Sous-tâche SemEval-2018", "Modèle 1 (Émotions)": "Subtask 5 (E-c)", "Modèle 2 (Polarité)": "V-oc (Valence Ordinal)"},
                {"Aspect": "Nature des étiquettes", "Modèle 1 (Émotions)": "11 colonnes multi-label (0/1)", "Modèle 2 (Polarité)": "Intensity Class (-3 à +3)"},
                {"Aspect": "Gestion du neutre", "Modèle 1 (Émotions)": "Absence d'émotion possible", "Modèle 2 (Polarité)": "Classe 0 exclue (binaire strict)"},
                {"Aspect": "Jeu de test évalué", "Modèle 1 (Émotions)": f"{m1['n_test']} tweets", "Modèle 2 (Polarité)": f"{m2['n_test']} tweets"},
            ]
        )
        st.dataframe(voc_df, width="stretch", hide_index=True)
    with v_col2:
        fig_voc = go.Figure(
            go.Pie(
                labels=["Negative (test-gold)", "Positive (test-gold)"],
                values=[par_cls["négatif"]["support"], par_cls["positif"]["support"]],
                hole=0.52,
                marker=dict(colors=["#2878B8", "#153B66"]),
                textinfo="label+value+percent",
            )
        )
        fig_voc.update_layout(
            title=f"Répartition des classes V-oc (test-gold, n = {m2['n_test']})",
            height=265,
            margin=dict(l=15, r=15, t=40, b=15),
            paper_bgcolor="#FFFFFF",
            font=dict(color="#153B66"),
        )
        st.plotly_chart(fig_voc, width="stretch")

    # ------------------------------------------------------------------
    # ÉTAPE 3 — Prétraitement des tweets (+ démo interactive)
    # ------------------------------------------------------------------
    _render_step_card(
        3,
        "Étape 3 — Prétraitement des tweets",
        """
        <p style="margin-top:0;">
            Avant la tokenisation, chaque tweet subit exactement la même chaîne de nettoyage que lors de l'entraînement
            (<code>TweetPreprocessor</code>) afin de garantir la cohérence entre entraînement et inférence :
        </p>
        <ul>
            <li><b>Nettoyage avec <code>ArabertPreprocessor(keep_emojis=True)</code> :</b> normalisation HTML, remplacement des liens (<code>[رابط]</code>), mentions (<code>[مستخدم]</code>) et e-mails (<code>[بريد]</code>), tout en préservant les emojis.</li>
            <li><b>Conversion des emojis :</b> remplacement de chaque emoji par sa description textuelle en arabe via <code>arabic_emojipedia</code> afin de conserver l'information émotionnelle.</li>
            <li><b>Traitement des hashtags :</b> suppression des symboles <code>#</code> et <code>_</code> (remplacés par des espaces pour séparer les mots composés).</li>
            <li><b>Suppression des diacritiques et du tatweel :</b> retrait des voyelles courtes (tashkeel <code>ً ٌ ٍ َ ُ ِ ّ ْ</code>) et de l'élongation (<code>ـ</code>).</li>
            <li><b>Normalisation des caractères arabes :</b> unification des formes d'Alif (<code>أ / إ / آ / ٱ → ا</code>), conversion de <code>ى → ي</code> et réduction des lettres répétées à l'excès (<code>جمييييل → جمييل</code>).</li>
            <li><b>Nettoyage final (<code>Tweet_Clean</code>) :</b> suppression des espaces multiples et des caractères invisibles résiduels.</li>
        </ul>
        """,
    )

    emoji_samples = get_sample_emoji_descriptions()
    if emoji_samples:
        with st.expander("Exemples de conversion d'emojis (arabic_emojipedia)", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Emoji": item["emoji"], "Description arabe": item["description"]}
                        for item in emoji_samples
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    st.markdown("#### Démonstration interactive du prétraitement")
    st.caption(
        "Collez ou saisissez un tweet arabe non nettoyé puis cliquez sur « Appliquer le nettoyage » pour observer "
        "chaque transformation produite par le préprocesseur exact du projet."
    )
    raw_demo = st.text_area(
        "Tweet arabe non nettoyé :",
        key="etape3_raw_tweet",
        height=95,
        placeholder="مثال: يا ربييي #الحمد_لله على النجاااح 😍🎉 https://example.com @user",
    )
    if st.button("Appliquer le nettoyage", key="btn_apply_clean", type="primary"):
        if not raw_demo.strip():
            st.warning("Veuillez saisir un tweet arabe avant d'appliquer le nettoyage.")
        else:
            st.session_state["etape3_clean_steps"] = bundle.preprocessor.preprocess_steps(raw_demo)

    steps_res = st.session_state.get("etape3_clean_steps")
    if steps_res:
        st.markdown("**1. Tweet original :**")
        st.html(f'<div class="rtl-box">{html.escape(str(steps_res["original"]))}</div>')

        st.markdown("**2. Après <code>ArabertPreprocessor(keep_emojis=True)</code> :**", unsafe_allow_html=True)
        st.html(f'<div class="rtl-box">{html.escape(str(steps_res["after_arabert"] or "—"))}</div>')

        st.markdown("**3. Après conversion des emojis (<code>arabic_emojipedia</code>) :**", unsafe_allow_html=True)
        st.html(f'<div class="rtl-box">{html.escape(str(steps_res["after_emojis"] or "—"))}</div>')

        st.markdown("**4. Après suppression des <code>#</code> et <code>_</code> :**", unsafe_allow_html=True)
        st.html(f'<div class="rtl-box">{html.escape(str(steps_res["after_hashtags"] or "—"))}</div>')

        st.markdown("**5. Après normalisation arabe (diacritiques, Alif, ى → ي, répétitions) :**", unsafe_allow_html=True)
        st.html(f'<div class="rtl-box">{html.escape(str(steps_res["after_normalization"] or "—"))}</div>')

        st.markdown("**6. Tweet final nettoyé (<code>Tweet_Clean</code>) :**", unsafe_allow_html=True)
        st.html(
            f'<div class="rtl-box" style="border:2px solid #2878B8; background-color:#EAF3FB;">'
            f'{html.escape(str(steps_res["Tweet_Clean"] or "—"))}</div>'
        )

    # ------------------------------------------------------------------
    # ÉTAPE 4 — Présentation d'AraBERT + Schéma complet du fonctionnement
    # ------------------------------------------------------------------
    _render_step_card(
        4,
        "Étape 4 — Présentation d'AraBERT",
        f"""
        <p style="margin-top:0;">
            <b>AraBERT</b> est une famille de modèles Transformer pré-entraînés spécifiquement sur de vastes corpus
            arabes selon l'architecture BERT (<i>Bidirectional Encoder Representations from Transformers</i>).
            Contrairement aux modèles multilingues génériques, AraBERT capture finement la morphologie riche de l'arabe,
            les préfixes/suffixes agglutinés et les variations orthographiques.
        </p>
        <ul>
            <li><b>Modèle retenu :</b> <code>{BASE_MODEL_NAME}</code>, pré-entraîné sur des millions de tweets arabes (adapté au style court, aux dialectes comme la darija et au vocabulaire des réseaux sociaux).</li>
            <li><b>Rôle du tokenizer :</b> le tokenizer reçoit le texte final nettoyé (<code>Tweet_Final</code>) et le découpe en sous-mots issus d'un vocabulaire de <b>64 000 tokens</b> (préservant <code>[رابط]</code>, <code>[مستخدم]</code>, <code>[بريد]</code>).</li>
            <li><b>Création des tenseurs :</b> la séquence tokenisée est convertie en tenseurs <code>input_ids</code> (identifiants entiers) et <code>attention_mask</code> (<code>1</code> sur les tokens réels, <code>0</code> sur le padding) avec une longueur maximale fixe de <b>{MAX_LENGTH} tokens</b>.</li>
            <li><b>Embeddings et mécanisme d'attention :</b> les embeddings (tokens, positions et types de tokens) sont calculés à l'intérieur d'AraBERT, après la création des tenseurs ; les 12 couches d'auto-attention multi-têtes (<i>self-attention</i>) modélisent ensuite les relations contextuelles entre les mots du tweet.</li>
            <li><b>Couche de classification finale :</b> le vecteur du token spécial <code>[CLS]</code> alimente une couche linéaire finale (<code>BertForSequenceClassification</code>) produisant 11 logits pour les émotions ou 2 logits pour la polarité.</li>
        </ul>
        """,
        terracotta=True,
    )

    _render_architecture_schema()

    # ------------------------------------------------------------------
    # ÉTAPE 5 — Premier modèle : détection de 11 émotions
    # ------------------------------------------------------------------
    _render_step_card(
        5,
        "Étape 5 — Premier modèle : détection de 11 émotions",
        f"""
        <p style="margin-top:0;">
            Le modèle <code>model2_emotions</code> est un classifieur <b>multi-étiquettes</b> (<code>multi_label_classification</code>).
            Une fonction <code>sigmoid</code> est appliquée indépendamment sur chacun des 11 logits de sortie afin d'obtenir
            11 probabilités comprises entre 0 et 1 : un même tweet peut donc activer simultanément plusieurs émotions.
        </p>
        <p style="margin-bottom:0;">
            Chaque probabilité est ensuite comparée à un seuil spécifique enregistré dans <code>seuils.npy</code>.
            Sur les <b>{m1['n_test']} tweets</b> de test SemEval-2018 :
            <b>Macro-F1 = {m1['macro_f1']:.4f}</b> et <b>Micro-F1 = {m1['micro_f1']:.4f}</b>.
        </p>
        """,
    )

    # ------------------------------------------------------------------
    # ÉTAPE 6 — Deuxième modèle : analyse de polarité
    # ------------------------------------------------------------------
    _render_step_card(
        6,
        "Étape 6 — Deuxième modèle : analyse de polarité",
        f"""
        <p style="margin-top:0;">
            Le modèle <code>model_sentiment</code> réalise une classification <b>binaire</b> (<b>Positive</b> / <b>Negative</b>)
            entraînée sur le dataset <b>SemEval-2018 V-oc</b> après exclusion de la classe neutre.
            La prédiction finale est obtenue par <code>argmax</code> sur les 2 logits de sortie (et les probabilités normalisées via <code>softmax</code>).
        </p>
        <p style="margin-bottom:0;">
            Sur les <b>{m2['n_test']} tweets</b> du jeu <code>test-gold</code> :
            <b>Accuracy = {m2['accuracy'] * 100:.2f} %</b> et <b>Macro-F1 = {m2['macro_f1']:.4f}</b>.
        </p>
        """,
        terracotta=True,
    )

    # ------------------------------------------------------------------
    # ÉTAPE 7 — Évaluation et analyse des performances
    # ------------------------------------------------------------------
    emo_rows_html = ""
    for emo_name, f1_score in FINAL_EMOTION_F1_SCORES:
        emo_rows_html += (
            f'<tr style="border-bottom:1px solid #EEF1F7;">'
            f'<td style="padding:0.48rem 0.7rem; font-weight:700; color:#101F46;">{emo_name}</td>'
            f'<td style="padding:0.48rem 0.7rem; text-align:right; font-weight:600;">{f1_score:.2f}</td>'
            f"</tr>"
        )

    bin_rows_html = ""
    for metric_lbl, neg_val, pos_val in BINARY_EVAL_ROWS:
        bin_rows_html += (
            f'<tr style="border-bottom:1px solid #EEF1F7;">'
            f'<td style="padding:0.48rem 0.7rem; font-weight:700; color:#101F46;">{metric_lbl}</td>'
            f'<td style="padding:0.48rem 0.7rem; text-align:right;">{neg_val}</td>'
            f'<td style="padding:0.48rem 0.7rem; text-align:right;">{pos_val}</td>'
            f"</tr>"
        )

    step7_html = f"""
    <p style="margin-top:0;">
        Les deux modèles finaux ont été évalués sur leurs jeux de test respectifs afin de mesurer leurs performances
        sur la classification multi-label des 11 émotions et sur la classification binaire de polarité.
    </p>

    <h4 style="color:#101F46; margin:1rem 0 0.45rem 0;">Modèle 2 – Classification multi-label des émotions</h4>
    <table style="width:100%; border-collapse:collapse; font-size:0.9rem; margin-bottom:1.15rem;">
        <thead>
            <tr style="background-color:#F3F6FA; color:#101F46; border-bottom:2px solid #DCE5F1;">
                <th style="padding:0.55rem 0.7rem; text-align:left;">Émotion</th>
                <th style="padding:0.55rem 0.7rem; text-align:right;">F1-score</th>
            </tr>
        </thead>
        <tbody>{emo_rows_html}</tbody>
    </table>

    <h4 style="color:#101F46; margin:1rem 0 0.45rem 0;">Modèle de polarité – Classification binaire</h4>
    <table style="width:100%; border-collapse:collapse; font-size:0.9rem; margin-bottom:0.85rem;">
        <thead>
            <tr style="background-color:#F3F6FA; color:#101F46; border-bottom:2px solid #DCE5F1;">
                <th style="padding:0.55rem 0.7rem; text-align:left;">Métrique</th>
                <th style="padding:0.55rem 0.7rem; text-align:right;">Negative</th>
                <th style="padding:0.55rem 0.7rem; text-align:right;">Positive</th>
            </tr>
        </thead>
        <tbody>{bin_rows_html}</tbody>
    </table>
    <p style="margin:0; font-size:0.9rem; color:#202B43;">
        <b>Accuracy :</b> 90 % &nbsp;·&nbsp; <b>Macro-F1 :</b> 0.9046
    </p>
    """

    _render_step_card(
        7,
        "Étape 7 – Évaluation et analyse des performances",
        step7_html,
    )

    # ------------------------------------------------------------------
    # ÉTAPE 8 — Exportation et intégration
    # ------------------------------------------------------------------
    _render_step_card(
        8,
        "Étape 8 — Exportation et intégration",
        """
        <p style="margin-top:0;">
            À l'issue de l'entraînement, les poids des deux modèles (<code>model2_emotions/</code> et <code>model_sentiment/</code>),
            le tokenizer (<code>tokenizer/</code>), la liste ordonnée des émotions (<code>emotions.json</code>) et les seuils optimisés
            (<code>seuils.npy</code>) ont été sauvegardés au format <code>safetensors</code> en demi-précision (<code>float16</code>) pour réduire leur taille.
        </p>
        <p style="margin-bottom:0;">
            Dans cette application Web Streamlit, ces artefacts sont chargés <b>en lecture seule</b> via <code>@st.cache_resource</code>,
            rechargés en <code>float32</code> sur CPU (<code>.float()</code>) pour assurer une inférence fiable, et reliés à
            une base SQLite persistante (<code>web_app/data/history.db</code>) afin de conserver l'historique des analyses.
        </p>
        """,
        terracotta=True,
    )
