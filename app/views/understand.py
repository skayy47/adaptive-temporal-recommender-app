import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.theme import GOLD, MUTED, SKY, TEAL, VIOLET, card, fig_style, hero, section, simple, warn

hero("Explication simple", "Le système, expliqué comme à un ami",
     "Pas de formule ici : seulement des idées et un petit exemple qu'on peut manipuler. "
     "Chaque bloc correspond à une partie du rapport.")

section("01", "C'est quoi un système de recommandation ?")
c1, c2 = st.columns(2)
with c1:
    card("L'idée", "<p>Netflix, YouTube ou Spotify devinent ce qui va vous plaire parmi des milliers de choix. "
         "Ils regardent ce que vous avez aimé avant et proposent une courte liste : le <b>top-K</b> "
         "(ici K = 5, 10 ou 20 films).</p>", step="1")
    card("Deux grandes familles", "<p><b>Collaboratif</b> : « les gens qui ont aimé ce film ont aussi aimé "
         "celui-là » (Item-Based CF, popularité).<br><b>Basé sur le contenu</b> : « vous aimez la comédie, "
         "voici d'autres comédies ». Notre projet améliore cette deuxième famille.</p>", step="2", delay=2)
with c2:
    card("Nos données", "<p>MovieLens : de vraies notes de 1 à 5 étoiles, avec la date. Le professeur fixe "
         "la règle : <b>une note ≥ 4 veut dire que le film a plu</b>. Ce sont les « positifs ».</p>",
         step="3")
    card("Le profil de goûts", "<p>Chaque film a des genres (Action, Comédie…). On additionne les genres des "
         "films aimés : cela donne une « carte des goûts » de l'utilisateur. On recommande les films dont "
         "les genres ressemblent le plus à cette carte.</p>", step="4", delay=2)

section("02", "Le problème : les goûts changent")
simple("Imaginez Sara. Il y a deux ans, elle ne regardait que des dessins animés. Depuis six mois, elle "
       "ne regarde que des thrillers. Un profil qui met tous ses films au même niveau lui proposera encore "
       "des dessins animés. Il faut <b>oublier progressivement</b> le passé : c'est la <b>décroissance "
       "temporelle</b>.")

section("03", "Essayez : le profil de Sara")
films = pd.DataFrame({
    "Film": ["Toy Story", "Le Roi lion", "Shrek", "Se7en", "Zodiac", "Gone Girl"],
    "Genres": [["Animation", "Comédie"], ["Animation", "Drame"], ["Animation", "Comédie"],
               ["Thriller", "Crime"], ["Thriller", "Crime"], ["Thriller", "Drame"]],
    "Il y a (jours)": [720, 690, 650, 150, 60, 10],
})
a, b = st.columns([1, 1.35])
with a:
    mode = st.segmented_control("Façon de compter le passé",
                                ["Statique", "Fenêtre récente", "Décroissance"], default="Décroissance")
    h = st.slider("Demi-vie h (jours) : au bout de h jours, un film compte moitié moins", 7, 730, 90, step=1,
                  disabled=mode != "Décroissance")
    w = st.slider("Fenêtre W (jours) : on ne garde que les films de moins de W jours", 7, 730, 180,
                  disabled=mode != "Fenêtre récente")
    age = films["Il y a (jours)"].to_numpy(float)
    weights = {"Statique": np.ones_like(age), "Fenêtre récente": (age <= w).astype(float),
               "Décroissance": 2 ** (-age / h)}[mode or "Décroissance"]
    if weights.sum() == 0:
        weights = np.ones_like(age)
        st.caption("Fenêtre vide : on revient au profil statique (règle du projet).")
    show = films.assign(Poids=weights.round(3), Genres=films.Genres.map(", ".join))
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Poids": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
with b:
    genres = sorted({g for gs in films.Genres for g in gs})
    prof = {g: 0.0 for g in genres}
    for gs, wt in zip(films.Genres, weights):
        for g in gs:
            prof[g] += wt / np.sqrt(len(gs))
    vec = np.array(list(prof.values()))
    vec = vec / (np.linalg.norm(vec) or 1)
    static = {g: 0.0 for g in genres}
    for gs in films.Genres:
        for g in gs:
            static[g] += 1 / np.sqrt(len(gs))
    sv = np.array(list(static.values()))
    sv = sv / np.linalg.norm(sv)
    fig = go.Figure()
    fig.add_bar(x=genres, y=sv, name="Profil statique", marker_color="rgba(167,139,250,.45)")
    fig.add_bar(x=genres, y=vec, name=f"Profil « {mode} »", marker_color=GOLD)
    fig.update_layout(barmode="group", yaxis_title="poids du genre (normalisé)",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_style(fig, 360, "La carte des goûts de Sara"), width="stretch",
                    config={"displayModeBar": False})
    top = genres[int(np.argmax(vec))]
    st.caption(f"Genre dominant : **{top}**. Baissez h : les thrillers récents prennent le dessus.")

section("04", "Notre idée : oublier à la bonne vitesse")
c1, c2, c3 = st.columns(3)
with c1:
    card("Mesurer le changement (dérive)", "<p>On coupe les films aimés de l'utilisateur en deux moitiés : "
         "les anciens et les récents. Si les deux cartes de goûts se ressemblent, la dérive est proche de 0. "
         "Si elles sont très différentes, elle est proche de 1.</p>", step="d")
with c2:
    card("Choisir la vitesse d'oubli", "<p>Goûts stables → mémoire longue (on garde le passé). "
         "Goûts qui changent → mémoire courte (on oublie vite). La demi-vie de chaque personne glisse "
         "entre h<sub>min</sub> et h<sub>max</sub> selon sa dérive.</p>", step="h", delay=2)
with c3:
    card("Si on ne peut pas mesurer", "<p>Trop peu de films aimés pour faire deux moitiés ? On utilise la "
         "demi-vie commune, la meilleure trouvée en validation (30 jours sur ML-1M).</p>", step="?", delay=3)

section("05", "Évaluer sans tricher")
simple("On fait comme dans la vraie vie : on se place à une date, on n'utilise que le passé pour recommander, "
       "puis on regarde ce que les gens ont vraiment aimé <b>après</b>. Deux dates coupent le temps : "
       "T1 (fin de l'entraînement) et T2 (début du test). La période entre les deux sert à choisir les "
       "réglages. Le test ne sert qu'une seule fois, à la fin.")
c1, c2, c3 = st.columns(3)
with c1:
    card("Précision@K", "<p>Sur les K films proposés, combien ont vraiment plu ? 3 bons sur 10 → 0,3.</p>")
with c2:
    card("Rappel@K", "<p>Sur tous les films que la personne a aimés ensuite, combien étaient dans la liste ?</p>",
         delay=2)
with c3:
    card("NDCG@K", "<p>Comme la précision, mais un bon film en 1<sup>re</sup> position compte plus qu'en "
         "10<sup>e</sup>. C'est notre métrique principale (K = 10).</p>", delay=3)
card("Le bootstrap : sommes-nous sûrs ?", "<p>On tire au hasard, 10 000 fois, un échantillon d'utilisateurs "
     "et on recalcule la différence entre deux modèles. On obtient une fourchette (intervalle à 95 %). "
     "Si la fourchette contient 0, on ne peut pas dire qu'un modèle est meilleur.</p>", step="B")

section("06", "Ce qu'on a trouvé, et pourquoi")
warn("<b>L'adaptatif ne bat pas la décroissance fixe.</b> La différence est minuscule et la fourchette du "
     "bootstrap contient 0.")
simple("La raison est mesurée, pas devinée : sur ML-1M, la plupart des utilisateurs ont noté presque tous "
       "leurs films le même jour, en une seule séance. Pour eux, tous les films ont « le même âge » : "
       "oublier vite ou lentement donne exactement la même liste. L'idée n'est pas fausse, mais ces données "
       "ne permettent pas de la mettre à l'épreuve. Il faudrait des historiques étalés sur des mois.",
       tag="Pourquoi")
st.html(f'<p class="muted" style="font-size:.85rem">Couleurs : <span style="color:{SKY}">entraînement</span> · '
        f'<span style="color:{VIOLET}">validation</span> · <span style="color:{GOLD}">test</span> · '
        f'<span style="color:{TEAL}">explications</span> · <span style="color:{MUTED}">contexte</span></p>')
