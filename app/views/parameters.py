import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data
from ui.theme import (GOLD, MODEL_LABELS, MUTED, SKY, SPLIT_COLORS, TEAL, VIOLET, fig_style, hero, kpis, section,
                      simple, warn)

ds = st.session_state.get("dataset", "ml-1m")
hero("Réglages", "Le parcours d'un paramètre",
     "Chaque modèle a un réglage (k voisins, fenêtre W, demi-vie h, intervalle [h_min, h_max]). "
     "On l'apprend sur l'entraînement, on le choisit sur la validation, puis on le gèle pour le test. "
     "Ici on suit chaque réglage à travers les trois périodes.")

if not data.has_run(ds):
    st.warning("Aucun run pour ce jeu de données.")
    st.stop()
info = data.run_info(ds)
val = data.grid_with_params(data.csv(ds, "validation_grid.csv"))
tst = data.grid_with_params(data.csv(ds, "extra/test_sensitivity.csv"))
sel = info["selected_params"]
metric = st.segmented_control("Métrique", ["ndcg@10", "recall@10", "precision@10"], default="ndcg@10") or "ndcg@10"

section("01", "Le cycle de vie d'un réglage")
steps = [("Entraînement", "t < T1", "On construit le modèle avec chaque valeur de la grille.", SPLIT_COLORS["train"]),
         ("Validation", "T1 ≤ t < T2", "On mesure le NDCG@10 de chaque valeur et on garde la meilleure.",
          SPLIT_COLORS["validation"]),
         ("Gel + reconstruction", "t < T2", "Le modèle est reconstruit sur tout le passé avec la valeur gelée.", TEAL),
         ("Test", "t ≥ T2", "Une seule mesure, publiée telle quelle.", SPLIT_COLORS["test"])]
st.html('<div class="pipeline" style="grid-template-columns:repeat(4,1fr)">' + "".join(
    f'<div class="node reveal d{i + 1}" style="border-top:3px solid {c}"><div class="n">{p}</div>'
    f'<div class="t">{t}</div><div class="d">{d}</div></div>' for i, (t, p, d, c) in enumerate(steps)) + "</div>")
if tst.empty:
    warn("La courbe « test » n'est pas encore calculée : lancez scripts/run_extra_experiments.py.")
else:
    simple("La courbe <b>test</b> ci-dessous est une analyse <b>a posteriori</b> (exploratoire) : elle montre ce "
           "qu'aurait donné chaque valeur sur le test. Elle n'a jamais servi à choisir quoi que ce soit. "
           "Elle permet de voir si le choix fait en validation se généralise.", tag="À savoir")


def curve(model: str, param: str, xlabel: str, log=True):
    v = val[(val.model == model)]
    if "anchor" in v.columns:
        v = v[v["anchor"].isna()] if v["anchor"].notna().any() else v
    v = v.sort_values(param)
    fig = go.Figure()
    fig.add_scatter(x=v[param], y=v[metric], name="Validation", mode="lines+markers",
                    line=dict(color=SPLIT_COLORS["validation"], width=3), marker=dict(size=8))
    if not tst.empty:
        t = tst[tst.model == model].sort_values(param)
        fig.add_scatter(x=t[param], y=t[metric], name="Test (a posteriori)", mode="lines+markers",
                        line=dict(color=SPLIT_COLORS["test"], width=3, dash="dot"), marker=dict(size=8))
    chosen = sel[model][param]
    pick = v[v[param] == chosen]
    fig.add_scatter(x=pick[param], y=pick[metric], mode="markers", name="Choisi en validation",
                    marker=dict(symbol="star", size=20, color=GOLD, line=dict(color="#fff", width=1.5)))
    fig.add_vline(x=chosen, line=dict(color="rgba(245,184,65,.35)", dash="dash"))
    fig.update_xaxes(title=xlabel, type="log" if log else "linear", tickvals=sorted(v[param].unique()))
    fig.update_yaxes(title=metric)
    fig.update_layout(legend=dict(orientation="h", y=1.15))
    return fig


section("02", "Chaque modèle, validation contre test")
tabs = st.tabs(["Item-Based CF · k", "Fenêtre récente · W", "Décroissance fixe · h", "Adaptative · [h_min, h_max]",
                "Tableau de synthèse"])
with tabs[0]:
    st.plotly_chart(fig_style(curve("item_based", "neighbors", "nombre de voisins k"), 400), width="stretch",
                    config={"displayModeBar": False})
    simple("Plus de voisins = plus de signal collaboratif. La validation choisit k = 200, la plus grande valeur "
           "de la grille, et le test confirme la même tendance croissante.")
with tabs[1]:
    st.plotly_chart(fig_style(curve("recent_window", "window_days", "fenêtre W (jours)"), 400), width="stretch",
                    config={"displayModeBar": False})
    simple("Les écarts sont minuscules (troisième décimale). Quand la fenêtre est vide, le modèle revient au "
           "profil statique : c'est pourquoi les grandes fenêtres rejoignent le statique.")
with tabs[2]:
    st.plotly_chart(fig_style(curve("fixed_decay", "half_life", "demi-vie h (jours)"), 400), width="stretch",
                    config={"displayModeBar": False})
    simple("La validation préfère h = 30 jours. Sur le test, la courbe est presque plate : la demi-vie change "
           "très peu le résultat, car la plupart des historiques tiennent en une journée.")
with tabs[3]:
    m = sel["adaptive_decay"]["min_positive_per_half"]
    hs = sorted(set(val.get("h_min", pd.Series(dtype=float)).dropna()) | set(val.get("h_max", pd.Series(dtype=float)).dropna()))

    def heat(df, title):
        d = df[(df.model == "adaptive_decay")]
        if "min_positive_per_half" in d.columns:
            d = d[d.min_positive_per_half == m]
        z = d.pivot_table(index="h_min", columns="h_max", values=metric).reindex(index=hs, columns=hs)
        return go.Heatmap(z=z.values, x=[str(int(c)) for c in z.columns], y=[str(int(i)) for i in z.index],
                          colorscale=[[0, "#121826"], [0.5, VIOLET], [1, GOLD]], hoverongaps=False,
                          colorbar=dict(title=metric, thickness=10), name=title,
                          hovertemplate="h_min=%{y} · h_max=%{x}<br>" + metric + "=%{z:.5f}<extra>" + title + "</extra>")
    panels = [("Validation", val)] + ([("Test (a posteriori)", tst)] if not tst.empty else [])
    hcols = st.columns(len(panels))
    for hc, (title, df) in zip(hcols, panels):
        fig = go.Figure(heat(df, title))
        fig.add_scatter(x=[str(sel["adaptive_decay"]["h_max"])], y=[str(sel["adaptive_decay"]["h_min"])],
                        mode="markers", marker=dict(symbol="star", size=18, color="#fff", line=dict(color=GOLD, width=2)),
                        showlegend=False, hoverinfo="skip")
        fig.update_xaxes(title_text="h_max (jours)", type="category")
        fig.update_yaxes(title_text="h_min (jours)", type="category")
        hc.plotly_chart(fig_style(fig, 400, title), width="stretch", config={"displayModeBar": False})
    simple(f"Étoile = réglage choisi en validation : [{sel['adaptive_decay']['h_min']}, "
           f"{sel['adaptive_decay']['h_max']}] jours, avec m = {m} positifs par moitié. Les valeurs de m (2, 3, 5) "
           "donnent exactement les mêmes scores en validation : ce réglage ne change rien ici. En validation, "
           "les meilleures cases sont en bas à gauche : des mémoires courtes, proches de la demi-vie fixe choisie. "
           "Sur le test, c'est l'inverse : le réglage choisi est le moins bon des 28, et les meilleurs ont un "
           "h_max plus long (90 jours ou plus). Les écarts restent minuscules (quatrième décimale). Chaque panneau a sa propre "
           "échelle de couleur.")
    per = data.csv(ds, "per_user_test_all.csv")
    if not per.empty:
        c1, c2 = st.columns(2)
        with c1:
            f = go.Figure(go.Histogram(x=per.drift.dropna(), nbinsx=40, marker_color=VIOLET))
            f.update_layout(xaxis_title="dérive d(u)", yaxis_title="utilisateurs de test")
            st.plotly_chart(fig_style(f, 300, "Dérive des utilisateurs de test"), width="stretch",
                            config={"displayModeBar": False})
        with c2:
            f = go.Figure(go.Histogram(x=per.half_life, nbinsx=40, marker_color=GOLD))
            f.update_layout(xaxis_title="demi-vie adaptative h(u) (jours)", yaxis_title="utilisateurs de test")
            st.plotly_chart(fig_style(f, 300, "Demi-vies attribuées"), width="stretch",
                            config={"displayModeBar": False})
with tabs[4]:
    rows = []
    test_sum = data.csv(ds, "test_summary.csv")
    for model in ["popularity", "item_based", "static_content", "recent_window", "fixed_decay", "adaptive_decay"]:
        p = {k: v for k, v in sel[model].items() if k in ("neighbors", "window_days", "half_life", "h_min", "h_max",
                                                           "min_positive_per_half")}
        v = val[val.model == model]
        for k, x in p.items():
            v = v[v[k] == x] if k in v.columns else v
        tv = test_sum[(test_sum.variant == model) & (test_sum.horizon == "all")]
        rank = "-"
        if not tst.empty and model not in ("popularity", "static_content"):
            tt = tst[tst.model == model].sort_values(metric, ascending=False).reset_index(drop=True)
            if p:
                mask = np.ones(len(tt), bool)
                for k, x in p.items():
                    if k in tt.columns:
                        mask &= (tt[k] == x).to_numpy()
                idx = np.flatnonzero(mask)
                rank = f"{idx[0] + 1} / {len(tt)}" if len(idx) else "-"
        rows.append({"Modèle": MODEL_LABELS[model], "Réglage gelé": ", ".join(f"{k}={x}" for k, x in p.items()) or "aucun",
                     f"Validation {metric}": float(v[metric].iloc[0]) if len(v) else np.nan,
                     f"Test {metric}": float(tv[metric].iloc[0]) if len(tv) else np.nan,
                     "Rang du réglage sur le test": rank})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={f"Validation {metric}": st.column_config.NumberColumn(format="%.5f"),
                                f"Test {metric}": st.column_config.NumberColumn(format="%.5f")})
    simple("Le « rang sur le test » dit si la valeur choisie en validation aurait aussi été parmi les meilleures "
           "sur le test. Un rang moyen n'est pas une erreur : c'est le prix normal de ne jamais regarder le test.")

section("03", "Validation et test, côte à côte")
if not tst.empty:
    test_sum = data.csv(ds, "test_summary.csv")
    order = ["popularity", "item_based", "static_content", "recent_window", "fixed_decay", "adaptive_decay"]
    vv, tt = [], []
    for model in order:
        v = val[val.model == model]
        for k, x in sel[model].items():
            if k in v.columns and k not in ("h_global", "min_gap_days"):
                v = v[v[k] == x]
        vv.append(float(v[metric].iloc[0]))
        tt.append(float(test_sum[(test_sum.variant == model) & (test_sum.horizon == "all")][metric].iloc[0]))
    fig = go.Figure()
    fig.add_bar(x=[MODEL_LABELS[m] for m in order], y=vv, name="Validation", marker_color=SPLIT_COLORS["validation"])
    fig.add_bar(x=[MODEL_LABELS[m] for m in order], y=tt, name="Test (officiel)", marker_color=SPLIT_COLORS["test"])
    fig.update_layout(barmode="group", yaxis_title=metric, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_style(fig, 380), width="stretch", config={"displayModeBar": False})
    simple("Le classement des modèles est le même en validation et en test : les méthodes collaboratives "
           "dominent, et les quatre modèles de contenu restent groupés. Le niveau des scores change d'une période "
           "à l'autre (autres utilisateurs, autre durée) : on compare le classement, pas les valeurs brutes.")
st.html(f'<p class="muted" style="font-size:.84rem">Source : results/metrics/{ds}/validation_grid.csv, '
        f'test_summary.csv et extra/test_sensitivity.csv. Couleurs : <span style="color:{SKY}">train</span>, '
        f'<span style="color:{VIOLET}">validation</span>, <span style="color:{GOLD}">test</span>.</p>')
_ = MUTED
