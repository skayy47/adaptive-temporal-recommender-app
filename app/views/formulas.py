import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui.theme import GOLD, MUTED, ROSE, SKY, TEAL, VIOLET, fig_style, hero, section, simple

hero("Mathématiques", "Chaque formule, avec ses mots",
     "Toutes les équations implémentées dans le code (src/models, src/evaluation, src/statistics), "
     "chacune suivie d'une explication simple et d'un exemple qu'on peut faire bouger.")


def formula(key: str, title: str, latex: list[str], plain: str, where: str | None = None):
    section(key, title)
    for f in latex:
        st.latex(f)
    if where:
        st.html(f'<p class="muted" style="font-size:.88rem;margin-top:-.2rem">{where}</p>')
    simple(plain)


# ------------------------------------------------------------------ data & split
formula("F1", "Interaction positive et découpage temporel",
        [r"\text{positif}(u,i) \iff r_{ui} \ge 4",
         r"\text{train} = \{t < T_1\},\quad \text{validation} = \{T_1 \le t < T_2\},\quad \text{test} = \{t \ge T_2\}",
         r"T_1 = Q_{0.8}(t),\qquad T_2 = Q_{0.9}(t)"],
        "Une note de 4 ou 5 étoiles veut dire « j'ai aimé ». T1 et T2 sont les dates qui laissent 80 % et "
        "90 % des notes avant elles. Les dates sont les mêmes pour tout le monde : aucun modèle ne voit le futur.",
        "Q<sub>p</sub>(t) : quantile p des dates de toutes les notes. Sur ML-1M : T1 = 2000-12-02, T2 = 2000-12-29.")

# ------------------------------------------------------------------ baselines
formula("F2", "Popularité",
        [r"\mathrm{score}(u,i) = \big|\{\,v : r_{vi} \ge 4,\ t_{vi} < T\,\}\big|"],
        "On recommande à tout le monde les films qui ont été le plus aimés avant la date de coupure T. "
        "Même liste pour tous, sauf les films déjà vus.")

formula("F3", "Item-Based CF (filtrage collaboratif)",
        [r"\mathrm{sim}(i,j) = \frac{\mathbf{r}_i \cdot \mathbf{r}_j}{\lVert \mathbf{r}_i\rVert\,\lVert \mathbf{r}_j\rVert}",
         r"\mathrm{score}(u,i) = \sum_{j \in P_u \cap N_k(i)} \mathrm{sim}(i,j)"],
        "Deux films se ressemblent si ce sont les mêmes personnes qui les aiment. Pour un film candidat, on "
        "additionne sa ressemblance avec les films que l'utilisateur a aimés, en ne gardant que ses k plus "
        "proches voisins (k choisi en validation : 200).",
        "<b>r</b><sub>i</sub> : colonne binaire « qui a aimé i » ; P<sub>u</sub> : films aimés par u ; "
        "N<sub>k</sub>(i) : les k films les plus similaires à i.")

# ------------------------------------------------------------------ content
formula("F4", "Vecteur de genres et profil de contenu",
        [r"\mathbf{x}_j = \frac{\mathbf{g}_j}{\lVert \mathbf{g}_j \rVert},\qquad "
         r"\mathbf{p}_u = \frac{\sum_{j \in P_u} w_j\,\mathbf{x}_j}{\big\lVert \sum_{j \in P_u} w_j\,\mathbf{x}_j \big\rVert}",
         r"\mathrm{score}(u,i) = \cos(\mathbf{p}_u, \mathbf{x}_i) = \mathbf{p}_u \cdot \mathbf{x}_i"],
        "Un film = une liste de genres codée en 0/1 (18 genres). Le profil = la somme pondérée des films aimés, "
        "ramenée à une longueur 1. Le score d'un film candidat = à quel point ses genres pointent dans la même "
        "direction que le profil. Les quatre modèles de contenu ne diffèrent que par les poids w<sub>j</sub>.",
        "<b>g</b><sub>j</sub> : vecteur multi-hot des genres du film j.")

c1, c2 = st.columns(2)
with c1:
    st.latex(r"\text{Statique : } w_j = 1")
    st.latex(r"\text{Fenêtre : } w_j = \mathbb{1}\left[\,T - t_j \le W\,\right]")
with c2:
    st.latex(r"\text{Fixe : } w_j = 2^{-\Delta t_j / h}")
    st.latex(r"\text{Adaptative : } w_j = 2^{-\Delta t_j / h(u)}")

# ------------------------------------------------------------------ decay
formula("F5", "La décroissance exponentielle (demi-vie)",
        [r"w(\Delta t) = 2^{-\Delta t/h} = e^{-\lambda \Delta t},\qquad \lambda = \frac{\ln 2}{h}"],
        "h est la demi-vie : un film aimé il y a h jours compte moitié moins qu'un film aimé aujourd'hui, "
        "un film de 2h jours compte un quart, et ainsi de suite. Petit h = mémoire courte.")
a, b = st.columns([1, 2])
with a:
    hs = st.multiselect("Demi-vies à comparer (jours)", [7, 14, 30, 60, 90, 180, 365, 730], default=[7, 30, 180])
    wdemo = st.slider("Fenêtre W (jours)", 7, 365, 30)
with b:
    t = np.arange(0, 401)
    fig = go.Figure()
    palette = [GOLD, SKY, VIOLET, TEAL, ROSE, "#F59E0B", "#22D3EE", "#E879F9"]
    for k, h in enumerate(sorted(hs)):
        fig.add_scatter(x=t, y=2 ** (-t / h), name=f"h = {h} j", line=dict(width=2.6, color=palette[k % 8]))
    fig.add_scatter(x=t, y=(t <= wdemo).astype(float), name=f"fenêtre W = {wdemo} j",
                    line=dict(width=2, dash="dot", color=MUTED), line_shape="hv")
    fig.add_hline(y=0.5, line=dict(color="rgba(255,255,255,.25)", dash="dash"),
                  annotation_text="moitié", annotation_font_color=MUTED)
    fig.update_layout(xaxis_title="âge du film aimé Δt (jours)", yaxis_title="poids w",
                      legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig_style(fig, 340), width="stretch", config={"displayModeBar": False})
st.html('<p class="muted" style="font-size:.86rem">Propriété utilisée dans le code : après normalisation, '
        'mesurer Δt depuis la date de prédiction ou depuis le dernier positif de l\'utilisateur donne le même '
        'profil, car le facteur commun 2<sup>-(T - t<sub>last</sub>)/h</sup> disparaît. Conséquence : si tous '
        'les films ont été aimés le même jour, tous les poids sont égaux et la décroissance = le statique.</p>')

# ------------------------------------------------------------------ drift
formula("F6", "Dérive des préférences d(u)",
        [r"P_u^{\text{old}} = \text{premiers } \lfloor n/2 \rfloor \text{ positifs},\qquad "
         r"P_u^{\text{recent}} = \text{les autres (tri par date)}",
         r"d(u) = \operatorname{clip}\!\left(1 - \cos\!\big(\mathbf{p}_u^{\text{old}},\ \mathbf{p}_u^{\text{recent}}\big),\ 0,\ 1\right)"],
        "On compare la carte des goûts de la première moitié de l'histoire avec celle de la seconde. "
        "Même direction → d ≈ 0 (goûts stables). Directions très différentes → d ≈ 1 (goûts qui changent). "
        "Il faut au moins m positifs dans chaque moitié (m = 2 choisi en validation), sinon on utilise h<sub>global</sub>.")

formula("F7", "Demi-vie adaptative h(u)",
        [r"h(u) = h_{\max} - d(u)\,\big(h_{\max} - h_{\min}\big)",
         r"h(u) = h_{\text{global}} \quad \text{si } d(u) \text{ n'est pas calculable}"],
        "Une simple droite : d = 0 donne la mémoire la plus longue h<sub>max</sub>, d = 1 donne la plus courte "
        "h<sub>min</sub>. Sur ML-1M, la validation a choisi [h<sub>min</sub>, h<sub>max</sub>] = [7, 14] jours "
        "et h<sub>global</sub> = 30 jours.")
a, b = st.columns([1, 2])
with a:
    hmin, hmax = st.select_slider("[h_min, h_max] (jours)", [7, 14, 30, 60, 90, 180, 365, 730], value=(7, 180))
    d = st.slider("Dérive d'un utilisateur d(u)", 0.0, 1.0, 0.3, 0.01)
    hu = hmax - d * (hmax - hmin)
    st.metric("Demi-vie de cet utilisateur h(u)", f"{hu:.1f} jours")
with b:
    dd = np.linspace(0, 1, 101)
    fig = go.Figure()
    fig.add_scatter(x=dd, y=hmax - dd * (hmax - hmin), line=dict(color=GOLD, width=3), name="h(u)")
    fig.add_scatter(x=[d], y=[hu], mode="markers", marker=dict(size=14, color=TEAL, line=dict(color="#fff", width=2)),
                    name="cet utilisateur")
    fig.update_layout(xaxis_title="dérive d(u)", yaxis_title="demi-vie h(u) (jours)", showlegend=False)
    st.plotly_chart(fig_style(fig, 300), width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ metrics
formula("F8", "Métriques de classement (top-K)",
        [r"\mathrm{Precision@}K = \frac{|\mathrm{Top}_K \cap R_u|}{K},\qquad "
         r"\mathrm{Recall@}K = \frac{|\mathrm{Top}_K \cap R_u|}{|R_u|}",
         r"\mathrm{DCG@}K = \sum_{k=1}^{K} \frac{\mathrm{rel}_k}{\log_2(k+1)},\qquad "
         r"\mathrm{NDCG@}K = \frac{\mathrm{DCG@}K}{\mathrm{IDCG@}K}"],
        "R<sub>u</sub> = les films que l'utilisateur aimera vraiment après la date de coupure. Le NDCG donne plus "
        "de points à un bon film placé en haut de la liste. IDCG = le meilleur score possible, donc NDCG va de 0 à 1.")
st.caption("Cliquez sur les positions qui sont de « bons » films (5 films aimés au total dans le futur) :")
picks = st.pills("Positions pertinentes dans le top-10", list(range(1, 11)), selection_mode="multi", default=[1, 4])
rel = np.array([1.0 if k in (picks or []) else 0.0 for k in range(1, 11)])
dcg = float(np.sum(rel / np.log2(np.arange(2, 12))))
idcg = float(np.sum(1 / np.log2(np.arange(2, 2 + min(10, 5)))))
c = st.columns(4)
c[0].metric("Precision@10", f"{rel.sum() / 10:.2f}")
c[1].metric("Recall@10", f"{rel.sum() / 5:.2f}")
c[2].metric("DCG@10", f"{dcg:.3f}")
c[3].metric("NDCG@10", f"{dcg / idcg:.3f}")

# ------------------------------------------------------------------ statistics
formula("F9", "Bootstrap apparié (intervalle de confiance)",
        [r"\Delta_u = \mathrm{NDCG}_A(u) - \mathrm{NDCG}_B(u),\qquad \bar\Delta = \frac{1}{n}\sum_u \Delta_u",
         r"\bar\Delta^{*(b)} = \frac{1}{n}\sum_{u \in S_b} \Delta_u,\quad b = 1..10\,000,\qquad "
         r"\mathrm{IC}_{95\%} = \big[\,Q_{0.025}(\bar\Delta^{*}),\ Q_{0.975}(\bar\Delta^{*})\,\big]"],
        "On calcule la différence entre deux modèles pour chaque utilisateur, puis on rééchantillonne les "
        "utilisateurs 10 000 fois (avec remise, graine 42). Si l'intervalle ne contient pas 0, la différence est "
        "considérée comme réelle. « Apparié » : les deux modèles sont jugés sur exactement les mêmes personnes.",
        "S<sub>b</sub> : échantillon de n utilisateurs tirés avec remise.")
