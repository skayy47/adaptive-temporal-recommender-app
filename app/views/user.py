import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui import data
from ui.theme import GOLD, MODEL_COLORS, MODEL_LABELS, MUTED, VIOLET, fig_style, hero, kpis, section, simple

ds = st.session_state.get("dataset", "ml-1m")
hero("Démo en direct", "Explorer un utilisateur",
     "Les modèles sont reconstruits avec toutes les notes avant T2 et les réglages choisis en validation. "
     "Rien après T2 n'est lu : la démo ne peut pas voir le futur.")

if not (data.ROOT / "data" / "raw" / ds).is_dir():
    simple("Cette démo a besoin des notes brutes MovieLens. Leur licence interdit de les redistribuer, donc elles ne "
           "sont pas incluses dans la version en ligne. Pour l'essayer : cloner le projet, lancer "
           "<code>python scripts/download_data.py</code> puis <code>streamlit run app/streamlit_app.py</code>.",
           tag="Disponible en local")
    st.stop()

from src.serving.engine import MODELS, ResultsMissing, UnknownUser, get_engine  # noqa: E402


@st.cache_resource(show_spinner="Reconstruction des modèles avant T2…")
def load(dataset: str):
    return get_engine(dataset)


try:
    engine = load(ds)
except ResultsMissing as exc:
    st.error(str(exc))
    st.stop()

per = data.csv(ds, "per_user_test_all.csv")
ex = per[(per.span_days >= 30) & (per.n_positive >= 20)].sort_values("drift", ascending=False) if len(per) else per
default = int(ex.userId.iloc[0]) if len(ex) else int(engine.ctx.user_ids[0])
c1, c2, c3 = st.columns([1, 2, 1])
user_id = int(c1.number_input("Identifiant utilisateur", min_value=1, value=default, step=1))
if len(ex):
    picked = c2.pills("Exemples (historique ≥ 30 j, forte dérive)", ex.userId.head(8).astype(int).tolist())
    if picked:
        user_id = int(picked)
k = c3.segmented_control("Taille de la liste K", [5, 10, 20], default=10) or 10

try:
    profile = engine.profile(user_id)
except UnknownUser:
    st.error(f"L'utilisateur {user_id} n'a aucune note avant {engine.prediction_date}.")
    st.stop()

span = profile["history_duration_days"]
kpis([("Notes avant T2", str(profile["total_ratings"]), f"dont {profile['positive_ratings']} positives"),
      ("Durée de l'historique", "-" if span is None else f"{span:.1f} j", "premier → dernier positif"),
      ("Dérive d(u)", "n/a" if profile["preference_drift"] is None else f"{profile['preference_drift']:.3f}",
       {"evolving": "goûts qui changent", "stable": "goûts stables", "moderate": "dérive moyenne"}.get(
           profile["profile_type"], "non calculable")),
      ("Demi-vie h(u)", f"{profile['half_life_days']:.1f} j", "repli h_global" if profile["fallback_used"] else
       "adaptée à la dérive"),
      ("Date de prédiction", engine.prediction_date, "T2")])

tab1, tab2, tab3 = st.tabs(["Profil et dérive", "Les 6 listes", "Bac à sable des réglages"])
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        old = pd.DataFrame(profile["old_profile"])
        new = pd.DataFrame(profile["recent_profile"])
        if old.empty:
            st.info("Pas assez de positifs pour couper l'historique en deux moitiés.")
        else:
            genres = sorted(set(old.genre) | set(new.genre))
            o = old.set_index("genre").value.reindex(genres, fill_value=0)
            n = new.set_index("genre").value.reindex(genres, fill_value=0)
            fig = go.Figure()
            fig.add_scatterpolar(r=list(o) + [o.iloc[0]], theta=genres + [genres[0]], fill="toself", name="Ancienne moitié",
                                 line=dict(color=VIOLET), fillcolor="rgba(167,139,250,.25)")
            fig.add_scatterpolar(r=list(n) + [n.iloc[0]], theta=genres + [genres[0]], fill="toself", name="Moitié récente",
                                 line=dict(color=GOLD), fillcolor="rgba(245,184,65,.25)")
            fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor="rgba(255,255,255,.1)",
                                                                                  tickfont=dict(color=MUTED)),
                                         angularaxis=dict(gridcolor="rgba(255,255,255,.1)")),
                              legend=dict(orientation="h", y=-0.08))
            st.plotly_chart(fig_style(fig, 420, "Deux moitiés de l'historique"), width="stretch",
                            config={"displayModeBar": False})
    with c2:
        tl = pd.DataFrame(profile["genre_timeline"])
        if tl.empty:
            st.info("Aucun positif.")
        else:
            fig = px.bar(tl, x="period", y="value", color="genre", color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(barmode="stack", xaxis_title="période", yaxis_title="part des positifs",
                              legend=dict(font=dict(size=10)))
            st.plotly_chart(fig_style(fig, 420, "Évolution des genres aimés"), width="stretch",
                            config={"displayModeBar": False})
    curves = pd.DataFrame(engine.decay_curves(user_id, engine.selected["recent_window"]["window_days"],
                                              engine.selected["fixed_decay"]["half_life"]))
    fig = go.Figure()
    for m in ["static_content", "recent_window", "fixed_decay", "adaptive_decay"]:
        fig.add_scatter(x=curves.age_days, y=curves[m], name=MODEL_LABELS[m], line=dict(color=MODEL_COLORS[m], width=2.6),
                        line_shape="hv" if m == "recent_window" else "linear")
    fig.update_layout(xaxis_title="âge d'un film aimé (jours)", yaxis_title="poids", legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig_style(fig, 320, "Poids donné à un film aimé selon son âge"), width="stretch",
                    config={"displayModeBar": False})
    simple("Le radar compare les goûts du début et de la fin de l'historique : plus les deux formes diffèrent, "
           "plus la dérive est grande et plus la demi-vie de cet utilisateur est courte.")

with tab2:
    st.caption("Mêmes candidats pour tous les modèles : films connus avant T2 et pas encore notés par l'utilisateur.")
    cols = st.columns(3)
    for i, name in enumerate(MODELS):
        rec = engine.recommend(user_id, name, k)
        with cols[i % 3]:
            hl = f" · h = {rec['half_life_days']:.1f} j" if rec["half_life_days"] else ""
            st.html(f'<div style="border-left:3px solid {MODEL_COLORS[name]};padding-left:.6rem;margin:.6rem 0 .3rem">'
                    f'<b style="font-family:Fraunces,serif;font-size:1.05rem">{MODEL_LABELS[name]}</b>'
                    f'<span class="muted" style="font-size:.82rem">{hl}</span></div>')
            df = pd.DataFrame(rec["recommendations"])
            df["genres"] = df.genres.map(" · ".join)
            st.dataframe(df[["rank", "title", "genres", "score"]], hide_index=True, width="stretch",
                         height=38 + 35 * min(k, 10),
                         column_config={"rank": st.column_config.NumberColumn("#", width="small"),
                                        "title": "Film", "genres": "Genres",
                                        "score": st.column_config.NumberColumn(format="%.4f")})

with tab3:
    st.caption("Démonstration : on change les réglages et on voit les listes bouger. Les réglages officiels ont été "
               "choisis sur la validation uniquement.")
    grid = [7, 14, 30, 60, 90, 180, 365, 730]
    a, b, c = st.columns(3)
    h_min, h_max = a.select_slider("Adaptative [h_min, h_max] (jours)", grid,
                                   value=(engine.selected["adaptive_decay"]["h_min"],
                                          engine.selected["adaptive_decay"]["h_max"]))
    fixed = b.select_slider("Demi-vie fixe (jours)", grid, value=engine.selected["fixed_decay"]["half_life"])
    window = c.select_slider("Fenêtre récente (jours)", [7, 30, 90, 180, 365],
                             value=engine.selected["recent_window"]["window_days"])
    out = {"static_content": engine.recommend(user_id, "static_content", k),
           "recent_window": engine.recommend(user_id, "recent_window", k, window_days=window),
           "fixed_decay": engine.recommend(user_id, "fixed_decay", k, half_life=fixed),
           "adaptive_decay": engine.recommend(user_id, "adaptive_decay", k, h_min=h_min, h_max=h_max, h_global=fixed)}
    base = set(r["movie_id"] for r in out["static_content"]["recommendations"])
    cols = st.columns(4)
    for col, (name, rec) in zip(cols, out.items()):
        with col:
            same = len(base & {r["movie_id"] for r in rec["recommendations"]})
            hl = f" · h = {rec['half_life_days']:.1f} j" if rec["half_life_days"] else ""
            st.html(f'<div style="border-left:3px solid {MODEL_COLORS[name]};padding-left:.6rem;margin:.3rem 0">'
                    f'<b>{MODEL_LABELS[name]}</b><span class="muted" style="font-size:.8rem">{hl}</span><br>'
                    f'<span class="muted" style="font-size:.78rem">{same}/{k} films en commun avec le statique</span></div>')
            st.dataframe(pd.DataFrame(rec["recommendations"])[["rank", "title"]], hide_index=True, width="stretch",
                         column_config={"rank": st.column_config.NumberColumn("#", width="small"), "title": "Film"})
    simple("Pour la plupart des utilisateurs, les quatre listes sont identiques : leurs films aimés ont presque "
           "tous la même date, donc l'oubli ne change rien. Prenez un exemple à historique long pour voir une différence.")
