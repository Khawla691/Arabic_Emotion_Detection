import streamlit as st

TEAM_MEMBERS = [
    ("Guerroum Khawla", "GK"),
    ("Lbakali Hanane", "LH"),
    ("Kibou Nabila", "KN"),
]


def render_a_propos_page() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Présentation universitaire · Master</div>
            <h1 class="hero-title">À propos de notre projet</h1>
            <p class="hero-subtitle">
                Ce projet porte sur la détection automatique des émotions et des sentiments dans les textes arabes
                à l'aide des techniques de traitement automatique du langage naturel et des modèles AraBERT.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Membres du groupe")
    cols = st.columns(3)
    for col, (name, initials) in zip(cols, TEAM_MEMBERS):
        with col:
            st.markdown(
                f"""
                <div class="member-card">
                    <div class="member-avatar">{initials}</div>
                    <h4 style="margin:0 0 0.25rem 0; color:#1B3B2B; font-size:1.08rem;">{name}</h4>
                    <p style="margin:0; color:#5C6B61; font-size:0.86rem;">
                        Filière Sciences et Ingénierie des Données
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    info_col, sup_col = st.columns([1.2, 1])
    with info_col:
        #st.markdown('<div class="sa-card">', unsafe_allow_html=True)
        st.markdown("#### Informations académiques")
        st.markdown(
            """
            - **Filière :** Sciences et Ingénierie des Données
            - **Établissement :** Faculté des Sciences de Rabat
            - **Année universitaire :** 2026–2027
            - **Module :** Le NLP (Natural Language Processing)
            """
    )
        st.markdown("</div>", unsafe_allow_html=True)

    with sup_col:
        st.markdown(
            """
            <div class="sa-card" style="border-top: 4px solid #C46D4E;">
                <h4 style="margin-top:0; color:#1B3B2B;">Encadrement universitaire</h4>
                <p style="margin:0.4rem 0; font-size:1.06rem; font-weight:700; color:#2D5A47;">
                    Professeur Chouaib Moujahdi
                </p>
                <p style="margin:0; color:#5C6B61; font-size:0.9rem; line-height:1.6;">
                    Faculté des Sciences de Rabat · Filière Sciences et Ingénierie des Données.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
