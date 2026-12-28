from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL2_EMOTION_F1 = [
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

METRIC_DEFINITIONS = [
    ("Accuracy", "pourcentage de tweets correctement classés."),
    ("Precision", "parmi les tweets prédits dans une catégorie, combien sont réellement corrects ?"),
    ("Recall", "parmi les tweets appartenant réellement à une catégorie, combien sont détectés ?"),
    ("F1-score", "mesure l'équilibre entre précision et rappel."),
    ("Macro-F1", "moyenne des F1-scores de toutes les catégories, en accordant la même importance à chaque catégorie."),
    ("Micro-F1", "mesure globale calculée en regroupant toutes les décisions de classification."),
    ("Support", "nombre de tweets réellement présents dans chaque catégorie du jeu de test."),
]


def render_comparaison_page(metrics: Dict[str, Any]) -> None:
    st.html(
        """
        <div class="hero-banner">
            <div class="hero-copy">
                <h1 class="hero-title">Comparaison des deux modèles finaux</h1>
                <p class="hero-subtitle">
                    Modèle multi-label (Modèle 2 : 11 émotions) et modèle de polarité (classification binaire Positive / Negative).
                </p>
            </div>
        </div>
        """
    )

    # ------------------------------------------------------------------
    # A. Comparaison des deux modèles
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### A. Comparaison des deux modèles")
        comparison_df = pd.DataFrame(
            [
                {
                    "Critère": "Objectif",
                    "Modèle multi-label (Modèle 2)": "Identifier les émotions",
                    "Modèle de polarité": "Déterminer la polarité",
                },
                {
                    "Critère": "Type",
                    "Modèle multi-label (Modèle 2)": "Multi-label",
                    "Modèle de polarité": "Binaire",
                },
                {
                    "Critère": "Classes",
                    "Modèle multi-label (Modèle 2)": "11 émotions",
                    "Modèle de polarité": "Positive / Negative",
                },
                {
                    "Critère": "Résultat",
                    "Modèle multi-label (Modèle 2)": "Plusieurs émotions possibles",
                    "Modèle de polarité": "Une polarité prédite",
                },
            ]
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # B. Comparaison des performances
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### B. Comparaison des performances")
        st.caption(
            "Les scores des deux modèles ne sont pas directement comparables comme s'ils réalisaient "
            "la même tâche : leurs objectifs et leurs jeux de test sont différents."
        )

        col_multi, col_pol = st.columns([1.2, 1], gap="large")

        with col_multi:
            st.markdown("#### Modèle 2 – Classification multi-label des émotions")
            sorted_scores = sorted(MODEL2_EMOTION_F1, key=lambda item: item[1])
            emotions = [item[0] for item in sorted_scores]
            values = [item[1] for item in sorted_scores]
            bar_colors = ["#2D6A64" if v >= 0.70 else "#5A8F8A" if v >= 0.50 else "#A3B8B5" for v in values]

            fig_emotions = go.Figure(
                go.Bar(
                    x=values,
                    y=emotions,
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.2f}" for v in values],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>F1-score : %{x:.2f}<extra></extra>",
                )
            )
            fig_emotions.update_layout(
                height=395,
                margin=dict(l=10, r=42, t=15, b=20),
                xaxis=dict(range=[0, 1.02], title="F1-score", gridcolor="#E5E9F0"),
                yaxis=dict(title=""),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_emotions, width="stretch")

        with col_pol:
            st.markdown("#### Modèle de polarité – Classification binaire")
            st.markdown("**Accuracy :** 90 % &nbsp;·&nbsp; **Macro-F1 :** 0.9046")

            polarity_df = pd.DataFrame(
                [
                    {"Métrique": "Precision", "Negative": "98 %", "Positive": "85 %"},
                    {"Métrique": "Recall", "Negative": "84 %", "Positive": "98 %"},
                    {"Métrique": "F1-score", "Negative": "0.90", "Positive": "0.91"},
                    {"Métrique": "Support", "Negative": "323", "Positive": "296"},
                ]
            )
            st.dataframe(polarity_df, width="stretch", hide_index=True)

            fig_polarity = go.Figure()
            fig_polarity.add_trace(
                go.Bar(
                    name="Negative",
                    x=["Precision", "Recall", "F1-score"],
                    y=[98, 84, 90],
                    marker_color="#3B4F6B",
                    text=["98 %", "84 %", "0.90"],
                    textposition="outside",
                    hovertemplate="<b>Negative</b><br>%{x} : %{text}<extra></extra>",
                )
            )
            fig_polarity.add_trace(
                go.Bar(
                    name="Positive",
                    x=["Precision", "Recall", "F1-score"],
                    y=[85, 98, 91],
                    marker_color="#2D6A64",
                    text=["85 %", "98 %", "0.91"],
                    textposition="outside",
                    hovertemplate="<b>Positive</b><br>%{x} : %{text}<extra></extra>",
                )
            )
            fig_polarity.update_layout(
                barmode="group",
                height=210,
                margin=dict(l=10, r=10, t=20, b=10),
                yaxis=dict(range=[0, 118], showticklabels=False, gridcolor="#E5E9F0"),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_polarity, width="stretch")

    # ------------------------------------------------------------------
    # C. Comprendre les métriques
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### C. Comprendre les métriques")
        row1 = st.columns(4, gap="small")
        for col, (name, desc) in zip(row1, METRIC_DEFINITIONS[:4]):
            with col:
                st.html(
                    f"""
                    <div class="metric-def-card">
                        <h4>{name}</h4>
                        <p>{desc}</p>
                    </div>
                    """
                )
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        row2 = st.columns(3, gap="small")
        for col, (name, desc) in zip(row2, METRIC_DEFINITIONS[4:]):
            with col:
                st.html(
                    f"""
                    <div class="metric-def-card">
                        <h4>{name}</h4>
                        <p>{desc}</p>
                    </div>
                    """
                )

    # ------------------------------------------------------------------
    # D. Analyse et conclusion comparative
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("### D. Analyse et conclusion comparative")
        st.markdown(
            """
            - Le modèle multi-label obtient ses meilleurs résultats pour **Joy (0.85)** et **Anger (0.81)**, tandis que **Surprise (0.27)** reste plus difficile à détecter.
            - Le modèle de polarité obtient une **Accuracy de 90 %** et un **Macro-F1 de 0.9046**.
            - Les deux modèles sont complémentaires : le premier fournit une analyse émotionnelle détaillée, tandis que le second détermine l'orientation générale du tweet.
            """
        )
        st.html(
            """
            <div class="callout-sage">
                <b>Conclusion :</b> En combinant les deux modèles, le système associe la finesse de la détection
                des 11 émotions à la robustesse d'une classification globale de la polarité (Positive / Negative).
            </div>
            """
        )
