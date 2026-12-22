import plotly.graph_objects as go
import streamlit as st

from ui import data
from ui.theme import MODEL_COLORS, MODEL_LABELS, card, fig_style, finding, hero, kpis, section, simple

ds = st.session_state.get("dataset", "ml-1m")

hero("ISGA · Systèmes de recommandation · Projet 05",
     "Quand faut-il oublier le passé ?",
     "Un système de recommandation de films qui donne moins de poids aux vieux goûts. "
     "Nous testons une idée : chaque utilisateur devrait oublier à sa propre vitesse, selon à quel point "
     "ses goûts ont changé. Résultat honnête : sur MovieLens, cette adaptation n'apporte rien de mesurable, "
     "et ce site montre pourquoi.")

if not data.has_run(ds):
    st.warning("Aucun run officiel pour ce jeu de données. Lancez scripts/run_experiment.py.")
    st.stop()

info = data.run_info(ds)
summ = data.table("dataset_summary.csv")
row = summ[summ.Dataset.str.contains("1M" if ds == "ml-1m" else "Small")].iloc[0]
test_users = info["test_exclusions"]["all"]["evaluated_users"]
kpis([
    ("Notes", f"{int(row.Ratings):,}".replace(",", "\u202f"), "toutes périodes"),
    ("Utilisateurs", f"{int(row.Users):,}".replace(",", "\u202f"), "MovieLens"),
    ("Films notés", f"{int(row['Rated Movies']):,}".replace(",", "\u202f"), "18 genres"),
    ("Utilisateurs testés", f"{test_users:,}".replace(",", "\u202f"), "après T2"),
    ("Modèles", "6", "2 références + 4 contenus"),
])

section("01", "Le projet en 5 étapes")
steps = [
    ("Données", "Notes de films datées. Une note ≥ 4 = le film a plu."),
    ("Découpage temporel", "On coupe le temps : passé = entraînement, futur = test. Jamais de triche."),
    ("Profil de goûts", "Chaque utilisateur = un vecteur de genres, construit à partir des films aimés."),
    ("Oubli", "Les vieux films comptent moins. Vitesse fixe ou adaptée à chaque personne."),
    ("Évaluation", "Top-10 comparé aux films vraiment aimés ensuite. Bootstrap pour la certitude."),
]
st.html('<div class="pipeline">' + "".join(
    f'<div class="node reveal d{i + 1}"><div class="n">0{i + 1}</div><div class="t">{t}</div>'
    f'<div class="d">{d}</div></div>' for i, (t, d) in enumerate(steps)) + "</div>")

section("02", "Le résultat principal")
test = data.csv(ds, "test_summary.csv")
boot = data.csv(ds, "bootstrap.csv")
main = test[(test.horizon == "all") & (test.variant == test.model)]
c = boot[(boot.horizon == "all") & (boot.a == "adaptive_decay") & (boot.b == "fixed_decay") & (boot.metric == "ndcg@10")]
left, right = st.columns([1.05, 1])
with left:
    if len(c):
        r = c.iloc[0]
        finding(f"Adaptative − fixe = {r.mean_diff:+.5f} NDCG@10",
                f"Intervalle de confiance à 95 % : [{r.ci_low:+.5f} ; {r.ci_high:+.5f}]. Il contient 0, donc "
                f"aucune différence démontrée. {int(r.ties)} utilisateurs sur {int(r.n)} ont exactement le même "
                f"score avec les deux modèles.")
    simple("Les modèles « à oubli » sont quasi identiques entre eux, car la plupart des utilisateurs de MovieLens "
           "ont noté tous leurs films en quelques minutes. Sans histoire étalée dans le temps, il n'y a rien à "
           "oublier. Les méthodes collaboratives (Item-Based CF, popularité) restent loin devant le contenu.")
    card("Ce qu'on retient pour la soutenance",
         "<ul><li>Protocole sans fuite : découpage global par dates (T1, T2).</li>"
         "<li>Paramètres choisis sur la validation uniquement, puis gelés pour le test.</li>"
         "<li>Résultat négatif mais solide : même conclusion par horizon, par dérive et avec d'autres dates.</li>"
         "<li>Explication mesurée : l'histoire des utilisateurs est trop courte.</li></ul>", delay=2)
with right:
    order = ["popularity", "item_based", "static_content", "recent_window", "fixed_decay", "adaptive_decay"]
    m = main.set_index("model").loc[[o for o in order if o in set(main.model)]]
    fig = go.Figure(go.Bar(
        x=m["ndcg@10"], y=[MODEL_LABELS[i] for i in m.index], orientation="h",
        marker=dict(color=[MODEL_COLORS[i] for i in m.index], line=dict(width=0)),
        text=[f"{v:.4f}" for v in m["ndcg@10"]], textposition="outside",
        textfont=dict(family="JetBrains Mono", size=12),
        hovertemplate="%{y}<br>NDCG@10 = %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="NDCG@10 (test, tout l'horizon)", range=[0, m["ndcg@10"].max() * 1.25])
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_style(fig, 380, "Qualité du top-10 par modèle"), width="stretch",
                    config={"displayModeBar": False})

section("03", "Comment lire ce site")
cols = st.columns(3)
with cols[0]:
    card("Comprendre", "<p><b>Comprendre simplement</b> explique le système sans maths. "
         "<b>Formules</b> donne chaque équation avec un exemple chiffré.</p>", step="A", delay=1)
with cols[1]:
    card("Vérifier", "<p><b>Données</b> montre le découpage du temps. <b>Paramètres</b> suit chaque réglage "
         "de la validation au test. <b>Résultats</b> donne les intervalles de confiance.</p>", step="B", delay=2)
with cols[2]:
    card("Aller plus loin", "<p><b>Expériences pour l'article</b> : la demi-vie « oracle » et le lien "
         "dérive ↔ mémoire. <b>Explorer un utilisateur</b> : les listes en direct.</p>", step="C", delay=3)
