import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data
from ui.theme import (GOLD, MODEL_COLORS, MODEL_LABELS, MUTED, ROSE, TEAL, VIOLET, fig_style, finding, hero,
                      section, simple, warn)

ds = st.session_state.get("dataset", "ml-1m")
hero("Résultats officiels", "Ce que dit le test, et avec quelle certitude",
     "Chiffres du run gelé : modèles reconstruits avant T2 avec les réglages de validation, mesurés une seule "
     "fois sur le test. Les intervalles viennent d'un bootstrap apparié (10 000 tirages, graine 42).")
if not data.has_run(ds):
    st.warning("Aucun run pour ce jeu de données.")
    st.stop()
if ds == "ml-latest-small":
    warn("Prototype : moins de 100 utilisateurs de test. Ces résultats ne sont pas interprétés dans le rapport.")

ABL = {"ablation_window_user_anchor": "Ablation · fenêtre ancrée sur l'utilisateur",
       "ablation_adaptive_gap1d": "Ablation · adaptative, écart ≥ 1 j",
       "ablation_adaptive_gap7d": "Ablation · adaptative, écart ≥ 7 j",
       "ablation_adaptive_rank_drift": "Ablation · adaptative, dérive en rang"}
LBL = {**MODEL_LABELS, **ABL}

c1, c2, c3 = st.columns(3)
horizon = c1.segmented_control("Horizon", ["30d", "180d", "all"], default="all") or "all"
k = c2.segmented_control("K", [5, 10, 20], default=10) or 10
show_abl = c3.toggle("Afficher les ablations", value=False)

test = data.csv(ds, "test_summary.csv")
boot = data.csv(ds, "bootstrap.csv")
t = test[test.horizon == horizon]
if not show_abl:
    t = t[t.variant == t.model]

section("01", f"Les modèles sur le test (horizon {horizon}, K = {k})")
cols = st.columns(3)
for col, met in zip(cols, ["ndcg", "precision", "recall"]):
    d = t.sort_values(f"{met}@{k}")
    fig = go.Figure(go.Bar(x=d[f"{met}@{k}"], y=[LBL[v] for v in d.variant], orientation="h",
                           marker=dict(color=[MODEL_COLORS.get(v, MUTED) for v in d.model],
                                       opacity=[1 if v == m else .55 for v, m in zip(d.variant, d.model)]),
                           hovertemplate="%{y}<br>%{x:.5f}<extra></extra>"))
    fig.update_layout(xaxis_title=f"{met.upper() if met == 'ndcg' else met.capitalize()}@{k}")
    col.plotly_chart(fig_style(fig, 330 + 28 * show_abl * 4), width="stretch", config={"displayModeBar": False})
with st.expander("Tableau complet (toutes les métriques, couverture, temps)"):
    keep = ["variant", "n_users"] + [c for c in t.columns if c.endswith(f"@{k}")] + ["fit_seconds", "score_seconds"]
    st.dataframe(t[keep].assign(variant=t.variant.map(LBL)), hide_index=True, width="stretch")
simple("La couverture dit quelle part du catalogue apparaît dans au moins une liste : la popularité donne la même "
       "liste à tous (couverture très faible), le contenu explore beaucoup plus de films mais vise moins juste.")

section("02", "Comparaisons deux à deux (bootstrap apparié)")
met = st.segmented_control("Métrique du bootstrap", ["ndcg", "recall", "precision"], default="ndcg") or "ndcg"
b = boot[(boot.horizon == horizon) & (boot.metric == f"{met}@{k}")].copy()
if not st.toggle("Inclure les comparaisons avec Popularité et Item-Based CF (échelle plus large)", value=False):
    b = b[~b.b.isin(["popularity", "item_based"])]
b["label"] = b.a.map(LBL) + "  −  " + b.b.map(LBL)
b["sig"] = (b.ci_low > 0) | (b.ci_high < 0)
b = b.iloc[::-1]
fig = go.Figure()
fig.add_vline(x=0, line=dict(color="rgba(255,255,255,.35)", width=1))
fig.add_scatter(x=b.mean_diff, y=b.label, mode="markers",
                error_x=dict(type="data", symmetric=False, array=b.ci_high - b.mean_diff,
                             arrayminus=b.mean_diff - b.ci_low, color="rgba(255,255,255,.45)", thickness=1.6, width=6),
                marker=dict(size=11, color=[GOLD if s else VIOLET for s in b.sig], line=dict(color="#fff", width=1)),
                customdata=b[["ci_low", "ci_high", "better", "worse", "ties"]].values,
                hovertemplate="%{y}<br>Δ = %{x:.5f}<br>IC95 [%{customdata[0]:.5f} ; %{customdata[1]:.5f}]"
                              "<br>mieux %{customdata[2]} · pire %{customdata[3]} · égal %{customdata[4]}<extra></extra>")
fig.update_layout(xaxis_title=f"différence moyenne de {met}@{k} (A − B)", showlegend=False, margin=dict(l=10))
st.plotly_chart(fig_style(fig, 120 + 38 * len(b)), width="stretch", config={"displayModeBar": False})
st.html(f'<p class="muted" style="font-size:.86rem"><span style="color:{GOLD}">●</span> intervalle qui exclut 0 '
        f'(différence établie) · <span style="color:{VIOLET}">●</span> intervalle qui contient 0 (non démontré)</p>')

conf = boot[(boot.horizon == "all") & (boot.a == "adaptive_decay") & (boot.b == "fixed_decay") &
            (boot.metric == "ndcg@10")]
if len(conf):
    r = conf.iloc[0]
    c1, c2 = st.columns([1.3, 1])
    with c1:
        finding(f"Contraste confirmatoire : Δ = {r.mean_diff:+.5f}",
                f"Adaptative − fixe, NDCG@10, horizon complet. IC 95 % [{r.ci_low:+.5f} ; {r.ci_high:+.5f}] : "
                f"contient 0. Hypothèse non confirmée.")
    with c2:
        fig = go.Figure(go.Pie(labels=["Égalité", "Adaptative mieux", "Adaptative pire"],
                               values=[r.ties, r.better, r.worse], hole=.62, sort=False,
                               marker=dict(colors=["#2A3348", TEAL, ROSE]), textinfo="value"))
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.1),
                          annotations=[dict(text=f"{r.ties / r.n:.0%}<br>égalités", showarrow=False,
                                            font=dict(family="Fraunces", size=18, color="#fff"))])
        st.plotly_chart(fig_style(fig, 260), width="stretch", config={"displayModeBar": False})

section("03", "Par profil d'utilisateur (strates)")
strata = data.csv(ds, "strata.csv")
s = strata[(strata.horizon == horizon)]
pair = st.selectbox("Comparaison", sorted(set(zip(s.a, s.b))), format_func=lambda p: f"{LBL[p[0]]} − {LBL[p[1]]}")
s = s[(s.a == pair[0]) & (s.b == pair[1])].copy()
order = {"low": 0, "medium": 1, "high": 2, "[0, 1) d": 3, "[1, 30) d": 4, "[30, 365) d": 5, ">= 365 d": 6}
s["o"] = s.stratum.map(order).fillna(9)
s = s.sort_values(["group", "o"], ascending=[True, False])
names = {"drift_bin": "dérive", "duration_bin": "durée d'historique"}
s["label"] = s.group.map(names) + " · " + s.stratum.astype(str) + " (n=" + s.n.astype(int).astype(str) + ")"
fig = go.Figure()
fig.add_vline(x=0, line=dict(color="rgba(255,255,255,.35)", width=1))
fig.add_scatter(x=s.mean_diff, y=s.label, mode="markers",
                error_x=dict(type="data", symmetric=False, array=s.ci_high - s.mean_diff,
                             arrayminus=s.mean_diff - s.ci_low, color="rgba(255,255,255,.45)", thickness=1.6, width=6),
                marker=dict(size=11, color=[TEAL if i else MUTED for i in s.interpretable],
                            line=dict(color="#fff", width=1)),
                hovertemplate="%{y}<br>Δ = %{x:.5f}<extra></extra>")
fig.update_layout(xaxis_title="différence NDCG@10", showlegend=False)
st.plotly_chart(fig_style(fig, 120 + 40 * len(s)), width="stretch", config={"displayModeBar": False})
simple("Gris = strate trop petite (moins de 30 utilisateurs), non interprétée. Les terciles de dérive sont "
       "fixés sur la validation, pas sur le test. Aucune strate ne montre un avantage de l'adaptatif sur le "
       "fixe. Dans la strate « dérive faible », il est même un peu moins bon (intervalle juste sous 0) : à lire "
       "avec prudence, car plusieurs strates sont testées en même temps.")

section("04", "Robustesse : d'autres dates de coupure")
rob = data.csv("ml-1m-robust-q70-85", "bootstrap.csv")
if ds == "ml-1m" and not rob.empty:
    rows = []
    for name, df in [("Officiel (0,8 / 0,9)", boot), ("Robustesse (0,7 / 0,85)", rob)]:
        x = df[(df.horizon == "all") & (df.a == "adaptive_decay") & (df.b == "fixed_decay") & (df.metric == "ndcg@10")]
        if len(x):
            x = x.iloc[0]
            rows.append({"Run": name, "n": int(x.n), "Δ NDCG@10": x.mean_diff, "IC bas": x.ci_low, "IC haut": x.ci_high,
                         "Égalités": int(x.ties)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%+.5f") for c in ["Δ NDCG@10", "IC bas", "IC haut"]})
    simple("Avec d'autres dates T1/T2, la conclusion ne change pas : l'intervalle contient toujours 0.")
