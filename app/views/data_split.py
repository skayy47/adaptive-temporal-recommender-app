import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data
from ui.theme import GOLD, MUTED, SPLIT_COLORS, SPLIT_LABELS, card, fig_style, hero, kpis, section, simple, warn

ds = st.session_state.get("dataset", "ml-1m")
hero("Données & découpage", "Le temps coupé en trois",
     "Toutes les notes avant T1 servent à entraîner. Entre T1 et T2, on choisit les réglages. Après T2, on teste "
     "une seule fois. Les mêmes dates pour tous les utilisateurs : aucune fuite du futur.")

if not data.has_run(ds):
    st.warning("Aucun run pour ce jeu de données.")
    st.stop()
info = data.run_info(ds)
tl = data.csv(ds, "extra/split_timeline.csv")

kpis([("T1 · fin de l'entraînement", info["T1"][:10], "quantile 0,8 des dates"),
      ("T2 · début du test", info["T2"][:10], "quantile 0,9 des dates"),
      ("Utilisateurs validation", str(info["validation_exclusions"]["evaluated_users"]), "évalués entre T1 et T2"),
      ("Utilisateurs test", str(info["test_exclusions"]["all"]["evaluated_users"]), "évalués après T2")])

section("01", "Chronologie des notes par période")
if tl.empty:
    st.info("Lancez scripts/run_extra_experiments.py pour générer la chronologie.")
else:
    tl["month"] = pd.to_datetime(tl["month"])
    metric = st.segmented_control("Compter", ["ratings", "positives", "users"], default="ratings",
                                  format_func={"ratings": "Notes", "positives": "Notes positives (≥ 4)",
                                               "users": "Utilisateurs actifs"}.get)
    fig = go.Figure()
    for s in ["train", "validation", "test"]:
        part = tl[tl.split == s]
        fig.add_bar(x=part.month, y=part[metric or "ratings"], name=SPLIT_LABELS[s],
                    marker=dict(color=SPLIT_COLORS[s], line=dict(width=0)),
                    hovertemplate="%{x|%b %Y}<br>%{y:,}<extra>" + SPLIT_LABELS[s] + "</extra>")
    for t, lbl in [(info["T1"], "T1"), (info["T2"], "T2")]:
        x = pd.Timestamp(t[:10])
        fig.add_vline(x=x, line=dict(color=GOLD, dash="dash", width=1.5))
        fig.add_annotation(x=x, y=1.04, yref="paper", text=lbl, showarrow=False,
                           font=dict(family="JetBrains Mono", color=GOLD))
    fig.update_layout(barmode="stack", bargap=0.08, yaxis_type="log" if st.toggle("Échelle log") else "linear",
                      legend=dict(orientation="h", y=1.13), xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig_style(fig, 420), width="stretch", config={"displayModeBar": False})
    tot = tl.groupby("split")[["ratings", "positives"]].sum().reindex(["train", "validation", "test"])
    tot["part des notes"] = (tot.ratings / tot.ratings.sum()).map("{:.1%}".format)
    tot.index = [SPLIT_LABELS[i] for i in tot.index]
    st.dataframe(tot, width="stretch")
    if ds == "ml-1m":
        simple("ML-1M a été collecté surtout en 2000 : la plupart des notes tombent dans l'entraînement, puis "
               "l'activité devient faible. Le test (après T2) s'étale sur deux ans avec peu de notes par mois.")

section("02", "Qui est évalué ?")
c1, c2 = st.columns([1.2, 1])
with c1:
    rows = []
    for name, rep in [("Validation", info["validation_exclusions"])] + \
                     [(f"Test · {h}", r) for h, r in info["test_exclusions"].items()]:
        rows.append({"Période": name, "Avec un positif futur": rep["users_with_future_positive"],
                     "Exclus : aucune note passée": rep["excluded_no_past_rating"],
                     "Exclus : aucun positif passé": rep["excluded_no_past_positive"],
                     "Exclus : seulement films nouveaux": rep["excluded_only_new_items"],
                     "Évalués": rep["evaluated_users"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with c2:
    rep = info["test_exclusions"]["all"]
    fig = go.Figure(go.Funnel(
        y=["Positif après T2", "Connu avant T2", "Évalués"],
        x=[rep["users_with_future_positive"], rep["users_with_future_positive"] - rep["excluded_no_past_rating"],
           rep["evaluated_users"]],
        marker=dict(color=[MUTED, "#A78BFA", GOLD]), textfont=dict(family="JetBrains Mono")))
    st.plotly_chart(fig_style(fig, 260, "Test, tout l'horizon"), width="stretch", config={"displayModeBar": False})
simple("On ne peut pas évaluer quelqu'un qu'on ne connaît pas : il faut au moins un film aimé avant la date de "
       "coupure, et au moins un film aimé ensuite qui existait déjà dans le catalogue.")

section("03", "Trois horizons de test")
c = st.columns(3)
for col, (h, txt) in zip(c, [("30d", "Les 30 jours après T2 : le futur proche."),
                             ("180d", "Les 6 mois après T2."), ("all", "Tout ce qui suit T2 (principal).")]):
    with col:
        card(f"Horizon {h}", f"<p>{txt}<br><span class='mono'>{info['test_exclusions'][h]['evaluated_users']}"
             f"</span> utilisateurs évalués.</p>")
if ds == "ml-latest-small":
    warn("Prototype : moins de 100 utilisateurs de test, les résultats de ce jeu ne sont pas interprétés.")
