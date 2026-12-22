"""Design system of the Streamlit app: fonts, palette, CSS animations, Plotly template, components."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------- tokens
BG = "#0A0D14"
SURFACE = "#121826"
SURFACE_2 = "#182033"
BORDER = "rgba(255,255,255,0.08)"
TEXT = "#E8ECF4"
MUTED = "#8B95A9"
GOLD = "#F5B841"
TEAL = "#2DD4BF"
VIOLET = "#A78BFA"
SKY = "#38BDF8"
ROSE = "#FB7185"
SLATE = "#64748B"

MODEL_COLORS = {
    "popularity": SLATE, "item_based": SKY, "static_content": VIOLET,
    "recent_window": TEAL, "fixed_decay": ROSE, "adaptive_decay": GOLD,
}
MODEL_LABELS = {
    "popularity": "Popularité", "item_based": "Item-Based CF", "static_content": "Contenu statique",
    "recent_window": "Fenêtre récente", "fixed_decay": "Décroissance fixe", "adaptive_decay": "Décroissance adaptative",
}
SPLIT_COLORS = {"train": SKY, "validation": VIOLET, "test": GOLD}
SPLIT_LABELS = {"train": "Entraînement", "validation": "Validation", "test": "Test"}

FONTS = ("https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700"
         "&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap")

CSS = f"""
<style>
@import url('{FONTS}');
:root {{
  --bg:{BG}; --surface:{SURFACE}; --surface2:{SURFACE_2}; --border:{BORDER};
  --text:{TEXT}; --muted:{MUTED}; --gold:{GOLD}; --teal:{TEAL}; --violet:{VIOLET}; --sky:{SKY}; --rose:{ROSE};
  --ease: cubic-bezier(.22,1,.36,1);
}}
html, body, [class*="css"], .stMarkdown, p, li, label, .stRadio, .stSelectbox {{
  font-family: 'Inter', system-ui, sans-serif;
}}
.stApp {{
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(245,184,65,0.07), transparent 60%),
    radial-gradient(900px 500px at -10% 10%, rgba(56,189,248,0.06), transparent 60%),
    var(--bg);
}}
h1, h2, h3 {{ font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }}
h1 {{ font-weight: 700 !important; }}
h2, h3 {{ font-weight: 600 !important; }}
code, .mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0D1220 0%, #0A0D14 100%);
  border-right: 1px solid var(--border); }}
[data-testid="stSidebarNav"] a span {{ font-weight: 500; }}

/* ---------- motion ---------- */
@keyframes fadeUp {{ from {{ opacity:0; transform: translateY(14px); }} to {{ opacity:1; transform:none; }} }}
@keyframes shimmer {{ 0% {{ background-position: 0% 50%; }} 100% {{ background-position: 200% 50%; }} }}
@keyframes pulse {{ 0%,100% {{ opacity:.55; }} 50% {{ opacity:1; }} }}
@keyframes drawLine {{ from {{ stroke-dashoffset: 600; }} to {{ stroke-dashoffset: 0; }} }}
.reveal {{ animation: fadeUp .7s var(--ease) both; }}
.d1 {{ animation-delay:.06s }} .d2 {{ animation-delay:.12s }} .d3 {{ animation-delay:.18s }}
.d4 {{ animation-delay:.24s }} .d5 {{ animation-delay:.30s }} .d6 {{ animation-delay:.36s }}
@media (prefers-reduced-motion: reduce) {{
  .reveal, .hero-title, .dot, .curve {{ animation: none !important; }}
}}

/* ---------- hero ---------- */
.hero {{ position:relative; padding: 2.4rem 2.4rem 2rem; border-radius: 22px; overflow:hidden;
  background: linear-gradient(135deg, rgba(24,32,51,.92), rgba(12,16,26,.92));
  border: 1px solid var(--border); margin-bottom: 1.6rem; }}
.hero:before {{ content:""; position:absolute; inset:-1px; border-radius:22px; padding:1px;
  background: linear-gradient(120deg, rgba(245,184,65,.55), rgba(167,139,250,.25), rgba(56,189,248,.45));
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
  -webkit-mask-composite: xor; mask-composite: exclude; pointer-events:none; }}
.eyebrow {{ font-family:'JetBrains Mono',monospace; font-size:.74rem; letter-spacing:.18em; text-transform:uppercase;
  color: var(--gold); display:flex; align-items:center; gap:.55rem; }}
.dot {{ width:7px; height:7px; border-radius:50%; background:var(--gold); box-shadow:0 0 12px var(--gold);
  animation: pulse 2.4s ease-in-out infinite; }}
.hero-title {{ font-family:'Fraunces',serif; font-weight:700; font-size: clamp(2rem, 4vw, 3.2rem);
  line-height:1.08; margin:.7rem 0 .8rem;
  background: linear-gradient(90deg, #FFF 0%, #F5D48A 30%, #FFF 60%, #F5D48A 90%);
  background-size: 200% auto; -webkit-background-clip:text; background-clip:text; color:transparent;
  animation: shimmer 9s linear infinite; }}
.hero-sub {{ color: var(--muted); font-size:1.06rem; max-width: 760px; line-height:1.6; }}
.hero svg {{ position:absolute; right:-10px; bottom:-6px; opacity:.55; }}
.curve {{ stroke-dasharray: 600; animation: drawLine 2.6s var(--ease) both; }}

/* ---------- cards ---------- */
.kpi {{ background: var(--surface); border:1px solid var(--border); border-radius:16px; padding:1.05rem 1.2rem;
  transition: transform .25s var(--ease), border-color .25s var(--ease), box-shadow .25s var(--ease); height:100%; }}
.kpi:hover {{ transform: translateY(-3px); border-color: rgba(245,184,65,.35); box-shadow: 0 12px 30px rgba(0,0,0,.35); }}
.kpi .lbl {{ color: var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; overflow-wrap:anywhere; }}
.kpi .val {{ font-family:'JetBrains Mono',monospace; font-size:clamp(1.05rem, 1.7vw, 1.7rem); font-weight:600; margin-top:.25rem; white-space:nowrap; }}
.kpi .sub {{ color: var(--muted); font-size:.8rem; margin-top:.15rem; }}
.card {{ background: var(--surface); border:1px solid var(--border); border-radius:18px; padding:1.25rem 1.35rem;
  margin-bottom: .9rem; transition: border-color .25s var(--ease), transform .25s var(--ease); }}
.card:hover {{ border-color: rgba(255,255,255,.16); }}
.card h4 {{ font-family:'Fraunces',serif; font-weight:600; margin:0 0 .45rem; font-size:1.12rem; }}
.card p, .card li {{ color:#C9D1DE; line-height:1.62; font-size:.95rem; }}
.step {{ display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:9px;
  font-family:'JetBrains Mono',monospace; font-size:.85rem; font-weight:600; margin-right:.6rem;
  background: rgba(245,184,65,.12); color: var(--gold); border:1px solid rgba(245,184,65,.3); }}
.simple {{ border-left: 3px solid var(--teal); background: linear-gradient(90deg, rgba(45,212,191,.08), transparent);
  border-radius: 0 14px 14px 0; padding: .9rem 1.1rem; margin: .4rem 0 1rem; color:#D5DCE7; line-height:1.6; }}
.simple b.tag {{ color: var(--teal); font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.14em;
  text-transform: uppercase; display:block; margin-bottom:.3rem; }}
.warn {{ border-left: 3px solid var(--rose); background: linear-gradient(90deg, rgba(251,113,133,.08), transparent);
  border-radius: 0 14px 14px 0; padding: .9rem 1.1rem; margin: .4rem 0 1rem; color:#E7D5DA; }}
.finding {{ border-radius:18px; padding:1.3rem 1.45rem; margin:.4rem 0 1rem;
  background: linear-gradient(135deg, rgba(245,184,65,.13), rgba(167,139,250,.06));
  border:1px solid rgba(245,184,65,.28); }}
.finding .big {{ font-family:'Fraunces',serif; font-size:1.35rem; font-weight:600; color:#FFF; }}
.pill {{ display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.75rem; font-weight:500;
  border:1px solid var(--border); background: var(--surface2); color:#C9D1DE; margin:0 .3rem .3rem 0; }}
.pipeline {{ display:grid; grid-template-columns: repeat(5, 1fr); gap:.7rem; }}
.pipeline .node {{ background: var(--surface); border:1px solid var(--border); border-radius:16px; padding:1rem;
  position:relative; transition: transform .25s var(--ease), border-color .25s var(--ease); }}
.pipeline .node:hover {{ transform: translateY(-4px); border-color: rgba(245,184,65,.4); }}
.pipeline .node .n {{ font-family:'JetBrains Mono',monospace; color: var(--gold); font-size:.8rem; }}
.pipeline .node .t {{ font-family:'Fraunces',serif; font-weight:600; margin:.25rem 0 .3rem; }}
.pipeline .node .d {{ color: var(--muted); font-size:.85rem; line-height:1.45; }}
@media (max-width: 900px) {{ .pipeline {{ grid-template-columns: 1fr 1fr; }} }}
.section-title {{ display:flex; align-items:baseline; gap:.8rem; margin: 1.6rem 0 .6rem; }}
.section-title .k {{ font-family:'JetBrains Mono',monospace; color: var(--gold); font-size:.8rem; }}
.section-title h3 {{ margin:0 !important; }}
.muted {{ color: var(--muted); }}
[data-testid="stMetric"] {{ background: var(--surface); border:1px solid var(--border); border-radius:14px; padding:.7rem 1rem; }}
[data-testid="stMetricValue"] {{ font-family:'JetBrains Mono',monospace; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .3rem; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: .5rem 1rem; }}
[data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:14px; background: var(--surface); }}
.katex {{ font-size: 1.12em !important; }}
</style>
"""


def apply_theme() -> None:
    st.html(CSS)
    pio.templates["premium"] = go.layout.Template(layout=go.Layout(
        font=dict(family="Inter, sans-serif", color=TEXT, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[GOLD, SKY, VIOLET, TEAL, ROSE, SLATE],
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)",
                   linecolor="rgba(255,255,255,0.12)", tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)",
                   linecolor="rgba(255,255,255,0.12)", tickfont=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=GOLD, font=dict(family="Inter", color=TEXT)),
        margin=dict(l=10, r=10, t=40, b=10),
        title=dict(font=dict(family="Fraunces, serif", size=17, color=TEXT)),
    ))
    pio.templates.default = "premium"


# ---------------------------------------------------------------- components
def hero(eyebrow: str, title: str, subtitle: str) -> None:
    curve = ('<svg width="420" height="170" viewBox="0 0 420 170" fill="none" aria-hidden="true">'
             '<path class="curve" d="M10 20 C 120 30, 160 150, 410 160" stroke="#F5B841" stroke-width="2.2"/>'
             '<path class="curve" d="M10 20 C 60 40, 90 150, 410 165" stroke="#A78BFA" stroke-width="1.6" '
             'style="animation-delay:.4s" opacity=".8"/>'
             '<path class="curve" d="M10 20 C 200 25, 260 120, 410 150" stroke="#38BDF8" stroke-width="1.4" '
             'style="animation-delay:.8s" opacity=".7"/></svg>')
    st.html(f'<div class="hero reveal"><div class="eyebrow"><span class="dot"></span>{eyebrow}</div>'
            f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>{curve}</div>')


def kpis(items: list[tuple[str, str, str]]) -> None:
    """items: (label, value, sub)."""
    cols = st.columns(len(items))
    for i, (col, (lbl, val, sub)) in enumerate(zip(cols, items)):
        col.html(f'<div class="kpi reveal d{min(i + 1, 6)}"><div class="lbl">{lbl}</div>'
                 f'<div class="val">{val}</div><div class="sub">{sub}</div></div>')


def section(key: str, title: str) -> None:
    st.html(f'<div class="section-title reveal"><span class="k">{key}</span><h3>{html.escape(title)}</h3></div>')


def simple(text: str, tag: str = "En simple") -> None:
    st.html(f'<div class="simple reveal"><b class="tag">{tag}</b>{text}</div>')


def warn(text: str) -> None:
    st.html(f'<div class="warn reveal">{text}</div>')


def card(title: str, body: str, step: str | None = None, delay: int = 1) -> None:
    s = f'<span class="step">{step}</span>' if step else ""
    st.html(f'<div class="card reveal d{delay}"><h4>{s}{title}</h4>{body}</div>')


def finding(big: str, small: str) -> None:
    st.html(f'<div class="finding reveal"><div class="big">{big}</div><p class="muted" style="margin:.5rem 0 0">'
            f'{small}</p></div>')


def fig_style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, template="premium", title=title)
    if fig.layout.legend.orientation == "h":  # legend sits just above the plot, below the title
        fig.update_layout(legend=dict(y=1.02, yanchor="bottom", x=0, xanchor="left"),
                          margin=dict(t=88 if title else 48))
    elif title:
        fig.update_layout(margin=dict(t=56))
    return fig
