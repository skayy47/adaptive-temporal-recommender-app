import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

from ui import data
from ui.theme import GOLD, MUTED, ROSE, SKY, TEAL, VIOLET, card, fig_style, finding, hero, kpis, section, simple, warn

ds = st.session_state.get("dataset", "ml-1m")
hero("Pour l'article scientifique", "Expériences complémentaires",
     "Trois analyses exécutées sur les résultats gelés, plus des expériences proposées pour la suite. "
     "Toutes sont exploratoires (a posteriori) : elles expliquent le résultat, elles ne remplacent pas le "
     "contraste confirmatoire.")
if ds != "ml-1m":
    warn("Ces analyses sont faites sur ML-1M (jeu principal). Choisissez MovieLens 1M dans la barre latérale.")
    st.stop()

oracle = data.extra_json(ds, "oracle_summary.json")
users = data.csv(ds, "extra/oracle_per_user.csv")
per = data.csv(ds, "per_user_test_all.csv")
val = data.grid_with_params(data.csv(ds, "validation_grid.csv"))
tst = data.grid_with_params(data.csv(ds, "extra/test_sensitivity.csv"))
if not oracle or users.empty:
    st.info("Lancez d'abord : python scripts/run_extra_experiments.py --dataset ml-1m")
    st.stop()

# ------------------------------------------------------------------ E1
section("E1", "La demi-vie « oracle » : le plafond de l'adaptation")
simple("Question : si l'on connaissait, pour chaque utilisateur, la meilleure demi-vie possible (choisie en "
       "trichant sur le test), combien gagnerait-on ? C'est la limite haute de toute méthode qui adapte h par "
       "utilisateur. Si même ce plafond est bas, aucune règle h(u) ne peut beaucoup aider sur ces données.",
       tag="Idée")
mn = oracle["mean_ndcg10"]
ob = oracle["oracle_minus_fixed"]
kpis([("Décroissance fixe (h = 30)", f"{mn['fixed_selected']:.4f}", "NDCG@10 test"),
      ("Adaptative", f"{mn['adaptive']:.4f}", "NDCG@10 test"),
      ("Oracle par utilisateur", f"{mn['oracle_per_user_h']:.4f}", "plafond optimiste"),
      ("Utilisateurs insensibles à h", f"{oracle['users_all_h_tied']} / {oracle['n_users']}",
       "même score pour les 8 demi-vies")])
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure(go.Bar(x=["Fixe (h = 30)", "Adaptative", "Oracle"],
                           y=[mn["fixed_selected"], mn["adaptive"], mn["oracle_per_user_h"]],
                           marker_color=[ROSE, GOLD, TEAL], text=[f"{v:.4f}" for v in
                           [mn["fixed_selected"], mn["adaptive"], mn["oracle_per_user_h"]]], textposition="outside",
                           textfont=dict(family="JetBrains Mono")))
    fig.update_yaxes(title="NDCG@10 moyen", range=[0, mn["oracle_per_user_h"] * 1.3])
    st.plotly_chart(fig_style(fig, 330, "Gain maximal possible"), width="stretch", config={"displayModeBar": False})
with c2:
    bh = oracle["best_h_counts"]
    fig = go.Figure(go.Bar(x=[f"{k} j" for k in bh], y=list(bh.values()), marker_color=VIOLET))
    fig.update_layout(xaxis_title="meilleure demi-vie a posteriori", yaxis_title="utilisateurs")
    st.plotly_chart(fig_style(fig, 330, f"Meilleure h, pour les {sum(bh.values())} utilisateurs sensibles"),
                    width="stretch", config={"displayModeBar": False})
finding(f"Plafond : +{ob['mean_diff']:.4f} NDCG@10 au-dessus de la décroissance fixe",
        f"IC 95 % [{ob['ci_low']:+.4f} ; {ob['ci_high']:+.4f}], obtenu en trichant. Seuls {ob['better']} utilisateurs "
        f"sur {ob['n']} gagnent quelque chose ; pour {oracle['users_all_h_tied']} utilisateurs, aucune demi-vie ne "
        f"change le résultat.")

# ------------------------------------------------------------------ E2
section("E2", "La dérive prédit-elle la bonne mémoire ?")
sp = oracle["spearman_drift_vs_best_h"]
simple("L'hypothèse du projet dit : forte dérive → mémoire courte. On vérifie directement : chez les utilisateurs "
       "dont la meilleure demi-vie est identifiable, la dérive est-elle liée à cette meilleure demi-vie ? "
       "On attend une corrélation négative.", tag="Idée")
ok = users.dropna(subset=["drift", "oracle_best_h"])
c1, c2 = st.columns([1.6, 1])
with c1:
    rng = np.random.default_rng(0)
    jitter = np.exp(rng.normal(0, .06, len(ok)))
    fig = go.Figure(go.Scatter(x=ok.drift, y=ok.oracle_best_h * jitter, mode="markers",
                               marker=dict(size=9, color=ok.span_days.clip(upper=365), colorscale=[[0, SKY], [1, GOLD]],
                                           colorbar=dict(title="durée (j)", thickness=10), opacity=.85,
                                           line=dict(color="rgba(255,255,255,.4)", width=.6)),
                               hovertemplate="dérive %{x:.3f}<br>meilleure h ≈ %{y:.0f} j<extra></extra>"))
    fig.update_yaxes(type="log", title="meilleure demi-vie a posteriori (jours, log)",
                     tickvals=[7, 14, 30, 60, 90, 180, 365, 730])
    fig.update_xaxes(title="dérive d(u) à T2")
    st.plotly_chart(fig_style(fig, 380), width="stretch", config={"displayModeBar": False})
with c2:
    st.html(f'<div class="kpi reveal"><div class="lbl">Spearman ρ (dérive, meilleure h)</div>'
            f'<div class="val">{sp["rho"]:+.3f}</div><div class="sub">p = {sp["p_value"]:.2f} · n = {sp["n"]}</div></div>')
    simple("ρ ≈ 0 : aucune relation. Les utilisateurs qui changent de goûts n'ont pas besoin d'une mémoire plus "
           "courte que les autres. Le mécanisme supposé par la règle h(u) n'apparaît pas dans ces données.",
           tag="Lecture")

# ------------------------------------------------------------------ E3
section("E3", "Pourquoi : la durée de l'historique")
simple("Mécanisme : si tous les films aimés ont la même date, tous les poids 2<sup>-Δt/h</sup> sont égaux et "
       "la demi-vie ne sert à rien. On mesure, par durée d'historique, la part d'utilisateurs pour qui les 8 "
       "demi-vies donnent exactement le même score.", tag="Idée")
order = ["[0, 1) d", "[1, 30) d", "[30, 365) d", ">= 365 d"]
g = users.groupby("duration_bin").agg(n=("userId", "size"), tied=("all_h_tied", "mean"),
                                      gain=("oracle_ndcg10", "mean"), fixed=("fixed_selected_ndcg10", "mean"))
g = g.reindex([o for o in order if o in g.index])
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure(go.Bar(x=[f"{i}<br>n={int(n)}" for i, n in zip(g.index, g.n)], y=g.tied,
                           marker_color=[MUTED, VIOLET, SKY, GOLD][:len(g)],
                           text=[f"{v:.0%}" for v in g.tied], textposition="outside"))
    fig.update_yaxes(title="part insensible à h", tickformat=".0%", range=[0, 1.12])
    st.plotly_chart(fig_style(fig, 340, "Utilisateurs pour qui h ne change rien"), width="stretch",
                    config={"displayModeBar": False})
with c2:
    fig = go.Figure()
    fig.add_bar(x=list(g.index), y=g.gain - g.fixed, marker_color=TEAL,
                text=[f"+{v:.4f}" for v in g.gain - g.fixed], textposition="outside")
    fig.update_yaxes(title="gain oracle − fixe (NDCG@10)")
    st.plotly_chart(fig_style(fig, 340, "Gain possible selon la durée"), width="stretch",
                    config={"displayModeBar": False})
dr = per.dropna(subset=["drift"])
delta = dr["adaptive_decay|ndcg@10"] - dr["fixed_decay|ndcg@10"]
rho2, p2 = spearmanr(dr.drift, delta)
st.html(f'<p class="muted" style="font-size:.88rem">Contrôle complémentaire : corrélation de Spearman entre la '
        f'dérive et le gain (adaptative − fixe) par utilisateur : ρ = {rho2:+.3f} (p = {p2:.2f}, n = {len(dr)}).</p>')

# ------------------------------------------------------------------ E4
section("E4", "Le choix en validation se généralise-t-il ?")
rows = []
for model, p in [("item_based", "neighbors"), ("recent_window", "window_days"), ("fixed_decay", "half_life")]:
    v = val[(val.model == model)]
    if "anchor" in v.columns:
        v = v[v["anchor"].isna()]
    t = tst[tst.model == model]
    mrg = v[[p, "ndcg@10"]].merge(t[[p, "ndcg@10"]], on=p, suffixes=("_val", "_test"))
    r, pv = spearmanr(mrg["ndcg@10_val"], mrg["ndcg@10_test"])
    rows.append({"Modèle": model, "Réglages": len(mrg), "Spearman validation ↔ test": r, "p": pv})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={"Spearman validation ↔ test": st.column_config.NumberColumn(format="%+.2f"),
                            "p": st.column_config.NumberColumn(format="%.2f")})
simple("Pour Item-Based CF, l'ordre des réglages est le même en validation et en test. Pour les modèles à oubli, "
       "les écarts sont si petits que leur ordre change d'une période à l'autre : choisir h ou W revient presque "
       "à choisir au hasard. C'est cohérent avec E1 et E3.", tag="Lecture")

# ------------------------------------------------------------------ proposed
section("P", "Expériences proposées (non exécutées)")
st.caption("Pistes pour la section « Discussion / Future work ». Aucune n'a été lancée : ne pas les présenter "
           "comme des résultats.")
props = [
    ("Injection de dérive contrôlée (semi-synthétique)",
     "Prendre de vrais utilisateurs ML-1M, étaler artificiellement leurs dates sur 12 mois et remplacer une partie "
     "de leurs films récents par un autre genre dominant, avec une intensité de dérive connue (0 à 1). Vérifier si "
     "l'adaptatif bat le fixe quand la vérité est connue. Teste la méthode indépendamment des défauts du jeu."),
    ("Jeux de données à historiques longs",
     "Refaire le protocole gelé sur MovieLens 25M ou 32M en ne gardant que les utilisateurs actifs sur ≥ 1 an, "
     "ou sur des avis Amazon / Goodreads. Licence à vérifier avant usage. Hypothèse : l'écart adaptatif − fixe "
     "n'apparaît que dans la strate ≥ 365 jours."),
    ("Regrouper les séances",
     "Fusionner les notes d'une même journée en une seule « séance » avant de calculer la dérive, pour ne mesurer "
     "que des changements entre séances distinctes (généralise l'ablation écart ≥ 1 j / 7 j)."),
    ("Apprendre h(u) au lieu de le fixer",
     "Régression de la meilleure demi-vie oracle (E1) sur des variables utilisateur : dérive, durée, nombre de "
     "positifs, entropie des genres. Évaluer en validation croisée par utilisateurs. E2 suggère un faible signal."),
    ("Autres mesures de dérive",
     "Divergence de Jensen-Shannon entre distributions de genres, ou dérive sur des embeddings de films au lieu des "
     "18 genres. Le genre est un signal pauvre : deux thrillers très différents ont le même vecteur."),
]
cols = st.columns(2)
for i, (t, b) in enumerate(props):
    with cols[i % 2]:
        card(t, f"<p>{b}</p>", step=f"P{i + 1}", delay=i % 6 + 1)

# ------------------------------------------------------------------ paragraph
section("¶", "Paragraphe prêt pour l'article (anglais)")
para = (
    f"Post-hoc analyses. To bound what any per-user half-life rule could achieve, we computed an oracle that picks, "
    f"for each test user, the fixed half-life (among {len(oracle['half_lives'])} values) maximizing NDCG@10 on the "
    f"test period. Even this optimistic oracle reaches only {mn['oracle_per_user_h']:.4f} versus "
    f"{mn['fixed_selected']:.4f} for the selected fixed decay (paired bootstrap difference "
    f"{ob['mean_diff']:+.4f}, 95% CI [{ob['ci_low']:+.4f}, {ob['ci_high']:+.4f}]), and "
    f"{oracle['users_all_h_tied']} of {oracle['n_users']} users obtain identical scores for every half-life. Among "
    f"the {sp['n']} users whose best half-life is identifiable, drift is not associated with it "
    f"(Spearman rho = {sp['rho']:+.3f}, p = {sp['p_value']:.2f}). These results are exploratory, since the oracle "
    f"is selected on test data, but they indicate that the null confirmatory result reflects the short rating "
    f"histories of MovieLens-1M rather than a mis-tuned adaptive rule.")
st.code(para, language=None, wrap_lines=True)
_ = ROSE
