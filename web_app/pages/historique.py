import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.history import clear_history, delete_analysis, fetch_analyses
from utils.prediction import MODEL_CHOICES
from utils.preprocessing import EMOTION_COLORS, EMOTION_LABELS_FR


def render_historique_page() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Stockage persistant SQLite · web_app/data/history.db</div>
            <h1 class="hero-title">Historique des analyses</h1>
            <p class="hero-subtitle">
                Consultez, recherchez, filtrez et exportez les analyses conservées après redémarrage,
                avec leurs probabilités originales complètes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_records = fetch_analyses()
    if not all_records:
        st.markdown(
            """
            <div class="callout-sage">
                Aucune analyse n'est encore enregistrée dans la base SQLite.
                Rendez-vous sur l'onglet <b>Test des modèles</b> pour analyser un tweet.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    total = len(all_records)
    pos_count = sum(1 for r in all_records if r["polarity"] == "Positif")
    neg_count = sum(1 for r in all_records if r["polarity"] == "Négatif")

    emo_counts = {label: 0 for label in EMOTION_LABELS_FR.values()}
    for r in all_records:
        for em in r["detected_emotions"]:
            if em in emo_counts:
                emo_counts[em] += 1
    top_emo_name, top_emo_val = max(emo_counts.items(), key=lambda x: x[1])

    k1, k2, k3, k4 = st.columns(4)
    for col, cls_suffix, label, val in [
        (k1, "", "Analyses enregistrées", str(total)),
        (k2, "sage", "Polarité Positive", str(pos_count)),
        (k3, "terracotta", "Polarité Negative", str(neg_count)),
        (k4, "", "Émotion la plus fréquente", top_emo_name if top_emo_val > 0 else "—"),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="kpi-box {cls_suffix}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-val">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="sa-card">', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1.8, 1.3, 1])
    with f1:
        search_query = st.text_input(
            "Rechercher un texte ou une émotion",
            placeholder="Mot arabe, texte prétraité ou émotion...",
        )
    with f2:
        model_filter = st.selectbox(
            "Filtrer par modèle",
            ["Tous"] + MODEL_CHOICES,
        )
    with f3:
        polarity_filter = st.selectbox(
            "Filtrer par polarité",
            ["Toutes", "Positif", "Négatif", "Non demandée"],
        )
    st.markdown("</div>", unsafe_allow_html=True)

    filtered = fetch_analyses(
        search_query=search_query,
        model_filter=model_filter,
        polarity_filter=polarity_filter,
    )

    if not filtered:
        st.warning("Aucun enregistrement ne correspond aux filtres sélectionnés.")
    else:
        table_rows = []
        for r in filtered:
            pol = r["polarity"] or "Non demandée"
            if r["polarity_confidence"] is not None:
                pol_label = "Positive" if r["polarity"] == "Positif" else "Negative"
                pol = f"{pol_label} ({r['polarity_confidence']:.1f} %)"
            table_rows.append(
                {
                    "ID": r["id"],
                    "Date & Heure": r["created_at"],
                    "Texte arabe": r["raw_text"],
                    "Modèle": r["model_used"],
                    "Émotions détectées (seuils.npy)": ", ".join(r["detected_emotions"]) if r["detected_emotions"] else "Aucune",
                    "Polarité": pol,
                }
            )

        df_view = pd.DataFrame(table_rows)
        st.dataframe(df_view, width="stretch", hide_index=True)

        csv_bytes = df_view.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Exporter l'historique filtré en CSV",
            data=csv_bytes,
            file_name="historique_analyses_arabert.csv",
            mime="text/csv",
        )

        st.markdown('<div class="sa-card">', unsafe_allow_html=True)
        st.markdown("#### Détails et gestion d'une analyse")
        id_options = [r["id"] for r in filtered]
        selected_id = st.selectbox(
            "Sélectionner l'analyse",
            id_options,
            format_func=lambda aid: next(
                f"#{r['id']} · {r['created_at']} · {r['raw_text'][:50]}"
                for r in filtered
                if r["id"] == aid
            ),
        )
        selected_record = next(r for r in filtered if r["id"] == selected_id)

        d_col1, d_col2 = st.columns([1.15, 1])
        with d_col1:
            st.markdown("**Texte arabe saisi :**")
            st.markdown(f'<div class="rtl-box">{selected_record["raw_text"]}</div>', unsafe_allow_html=True)
            st.markdown("**Texte après prétraitement :**")
            st.markdown(
                f'<div class="rtl-box">{selected_record["cleaned_text"] or "—"}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Modèle :** `{selected_record['model_used']}` · "
                f"**Polarité :** `{selected_record['polarity'] or 'Non demandée'}`"
            )
            if selected_record["detected_emotions"]:
                st.markdown(
                    "**Émotions détectées (seuils.npy) :** "
                    + ", ".join(selected_record["detected_emotions"])
                )
            else:
                st.markdown("**Émotions détectées (seuils.npy) :** Aucune")

            if st.button("Supprimer cette analyse", type="secondary"):
                delete_analysis(selected_id)
                st.success(f"Analyse #{selected_id} supprimée.")
                st.rerun()

        with d_col2:
            scores = selected_record["emotion_scores"]
            if scores:
                fr_to_color = {EMOTION_LABELS_FR[k]: EMOTION_COLORS[k] for k in EMOTION_LABELS_FR}
                sorted_scores = sorted(scores.items(), key=lambda x: x[1])
                fig_det = go.Figure(
                    go.Bar(
                        x=[v for _, v in sorted_scores],
                        y=[k for k, _ in sorted_scores],
                        orientation="h",
                        marker_color=[fr_to_color.get(k, "#2D5A47") for k, _ in sorted_scores],
                        text=[f"{v:.1f} %" for _, v in sorted_scores],
                        textposition="outside",
                    )
                )
                fig_det.update_layout(
                    title="Probabilités originales enregistrées (%)",
                    height=330,
                    margin=dict(l=10, r=40, t=35, b=15),
                    xaxis=dict(range=[0, 112], gridcolor="#E4DDD0"),
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(color="#1E2D24"),
                )
                st.plotly_chart(fig_det, width="stretch")
            else:
                st.markdown(
                    '<div class="callout-sage">Cette analyse concerne uniquement le modèle binaire Positive / Negative.</div>',
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Zone de réinitialisation — Effacer tout l'historique", expanded=False):
        confirm_clear = st.checkbox(
            "Je confirme vouloir supprimer définitivement toutes les analyses enregistrées."
        )
        if st.button("Effacer tout l'historique", disabled=not confirm_clear):
            clear_history()
            st.success("Historique effacé.")
            st.rerun()
