"""Adaptive Temporal Recommender: interactive presentation of the whole project.

Run from the repository root:  streamlit run app/streamlit_app.py
Every number shown comes from the frozen results in results/ (nothing is recomputed),
except the "Explorer un utilisateur" page, which rebuilds the models before T2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ui.theme import apply_theme  # noqa: E402

st.set_page_config(page_title="Adaptive Temporal Recommender", page_icon=":material/movie_filter:",
                   layout="wide", initial_sidebar_state="expanded")
apply_theme()

V = ROOT / "app" / "views"
pages = {
    "Projet": [
        st.Page(V / "home.py", title="Vue d'ensemble", icon=":material/auto_awesome:", default=True),
        st.Page(V / "understand.py", title="Comprendre simplement", icon=":material/school:"),
        st.Page(V / "formulas.py", title="Formules mathématiques", icon=":material/function:"),
    ],
    "Expérience": [
        st.Page(V / "data_split.py", title="Données & découpage", icon=":material/timeline:"),
        st.Page(V / "parameters.py", title="Paramètres : train → val → test", icon=":material/tune:"),
        st.Page(V / "results.py", title="Résultats & statistiques", icon=":material/insights:"),
        st.Page(V / "experiments.py", title="Expériences pour l'article", icon=":material/science:"),
    ],
    "Démo": [
        st.Page(V / "user.py", title="Explorer un utilisateur", icon=":material/person_search:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.selectbox("Jeu de données", ["ml-1m", "ml-latest-small"], key="dataset",
                 format_func=lambda d: {"ml-1m": "MovieLens 1M (principal)",
                                        "ml-latest-small": "MovieLens Small (prototype)"}[d])
    st.caption("ISGA · Pr. Hanine · Projet 05\n\nIsmail LACHHAB · Oussama SKIA · Mohammed EL MOUADDANE")

nav.run()
