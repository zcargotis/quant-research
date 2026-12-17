"""Visual theme for the Quant Research Terminal.

"Cosmic violet" dark theme: near-black background with faint nebula glows,
a starfield and thin orbital rings, glassy large-radius cards, pill-shaped
nav/controls, and a single violet accent (#7B61FF). Plus Jakarta Sans for UI,
JetBrains Mono for tabular figures. Green/red stay reserved for P&L meaning.

Purely presentational — inject_theme() once after set_page_config(), and
app_header() in place of st.title().
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---- palette (cosmic violet) -----------------------------------------------
PRIMARY = "#7b61ff"    # violet — interactive / brand
PRIMARY2 = "#9b87ff"   # lighter violet (hover / active text)
ACCENT = "#9b87ff"     # highlight (winners / "Terminal") — violet, was amber
GOOD = "#3fb37e"       # profit
BAD = "#ef5350"        # loss
INK = "#f4f4f7"
INK2 = "#8b8b99"
GRID = "rgba(255,255,255,0.045)"
AXIS = "rgba(255,255,255,0.12)"
# categorical series (violet-led, still distinguishable for real data viz)
_SERIES = ["#7b61ff", "#22b8a6", "#e0972f", "#5aa9ff",
           "#ef5350", "#e070a8", "#9b87ff", "#3fb37e"]

_UI = '"Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif'
_MONO = '"JetBrains Mono", "Fira Code", ui-monospace, monospace'

# thin orbital rings, drawn once as a fixed decorative overlay
_ORBITS = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
    "viewBox='0 0 1440 900' preserveAspectRatio='xMidYMid slice'%3E"
    "%3Cellipse cx='1180' cy='110' rx='900' ry='640' fill='none' "
    "stroke='%23ffffff' stroke-opacity='0.05' stroke-width='1'/%3E"
    "%3Cellipse cx='300' cy='850' rx='760' ry='560' fill='none' "
    "stroke='%239b87ff' stroke-opacity='0.07' stroke-width='1'/%3E"
    "%3Cellipse cx='1240' cy='780' rx='520' ry='430' fill='none' "
    "stroke='%23ffffff' stroke-opacity='0.035' stroke-width='1'/%3E%3C/svg%3E\")"
)

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
  --bg:#050509; --surface:rgba(20,20,30,0.55); --surface-solid:#0e0e16;
  --surface2:rgba(30,30,44,0.6);
  --border:rgba(255,255,255,0.06); --border2:rgba(255,255,255,0.14);
  --ink:#f4f4f7; --ink2:#8b8b99; --muted:#5e5e6b;
  --primary:#7b61ff; --primary-2:#9b87ff; --on-primary:#ffffff;
  --accent:#9b87ff; --accent-ink:#100a24;
  --good:#3fb37e; --bad:#ef5350; --r:20px; --r-sm:999px;
  --glow:0 8px 30px rgba(123,97,255,0.30);
  --mono:'JetBrains Mono','Fira Code',ui-monospace,monospace;
}

/* ---- base ---- */
html, body, .stApp, [data-testid="stAppViewContainer"], [class*="css"] {
  font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 600px at 82% -12%, rgba(96,64,190,0.20), transparent 60%),
    radial-gradient(820px 640px at 10% 6%, rgba(60,50,150,0.15), transparent 55%),
    radial-gradient(1100px 720px at 50% 122%, rgba(90,60,180,0.12), transparent 60%),
    radial-gradient(1.4px 1.4px at 15% 22%, rgba(255,255,255,0.55), transparent),
    radial-gradient(1.2px 1.2px at 72% 16%, rgba(255,255,255,0.40), transparent),
    radial-gradient(1px 1px   at 42% 34%, rgba(255,255,255,0.35), transparent),
    radial-gradient(1.3px 1.3px at 88% 42%, rgba(255,255,255,0.45), transparent),
    radial-gradient(1px 1px   at 26% 62%, rgba(255,255,255,0.30), transparent),
    radial-gradient(1.5px 1.5px at 62% 70%, rgba(255,255,255,0.50), transparent),
    radial-gradient(1px 1px   at 8% 82%,  rgba(255,255,255,0.28), transparent),
    radial-gradient(1.2px 1.2px at 94% 76%, rgba(255,255,255,0.40), transparent),
    radial-gradient(1px 1px   at 50% 90%, rgba(255,255,255,0.30), transparent),
    radial-gradient(1.1px 1.1px at 34% 12%, rgba(255,255,255,0.34), transparent),
    var(--bg);
  background-attachment: fixed;
  background-repeat: no-repeat;
}
/* thin orbital rings, fixed behind content */
.stApp::before {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image: %ORBITS%;
  background-size: cover; background-position: center; opacity: 0.9;
}
[data-testid="stAppViewContainer"] > * { position: relative; z-index: 1; }
.stApp { color: var(--ink); }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1600px; }
::selection { background: rgba(123,97,255,0.32); }

/* ---- scrollbars ---- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #23233a; border-radius: 8px; border: 2px solid var(--bg); }
::-webkit-scrollbar-thumb:hover { background: #34345a; }

/* ---- headings & text ---- */
h1,h2,h3,h4,h5 { color: var(--ink) !important; letter-spacing: -0.02em; font-weight: 600; }
h1 { font-weight: 800; letter-spacing: -0.035em; }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--ink2) !important; }
a { color: var(--primary-2); text-decoration: none; }
a:hover { text-decoration: underline; }
hr { border-color: var(--border); }
code, kbd { font-family: var(--mono); }

/* ---- hero header ---- */
.qr-hero { display:flex; align-items:center; gap:16px; padding: 8px 4px 18px;
  border-bottom: 1px solid var(--border); margin-bottom: 16px; }
.qr-badge { flex:none; width:48px; height:48px; border-radius:16px;
  display:grid; place-items:center;
  background: linear-gradient(155deg,#8b70ff,#5b3fe0);
  border:1px solid rgba(155,135,255,0.5);
  box-shadow: 0 8px 24px rgba(123,97,255,0.40), inset 0 1px 0 rgba(255,255,255,0.25); }
.qr-h-txt { display:flex; flex-direction:column; gap:3px; }
.qr-title { font-size: 1.55rem; font-weight: 800; letter-spacing:-0.035em; line-height:1.05; color:var(--ink); }
.qr-title span { background: linear-gradient(90deg,#9b87ff,#c4b5ff);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.qr-sub { color: var(--ink2); font-size: 0.85rem; max-width: 900px; line-height:1.4; }
.qr-chips { margin-left:auto; display:flex; flex-wrap:wrap; gap:7px; justify-content:flex-end; max-width: 42%; }
.qr-chip { font-size: 0.7rem; font-weight:500; letter-spacing:0.02em; color: var(--ink2);
  background: rgba(255,255,255,0.03); border:1px solid var(--border); border-radius: 999px; padding: 4px 12px;
  backdrop-filter: blur(6px); }
.qr-chip b { color: var(--primary-2); font-weight:600; font-family: var(--mono); }

/* ---- sidebar (glass) ---- */
[data-testid="stSidebar"] { background: rgba(10,10,18,0.55); backdrop-filter: blur(14px);
  border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label { color: var(--ink2) !important; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color: var(--ink) !important; }

/* ---- metric cards (glassy KPI tiles) ---- */
[data-testid="stMetric"] { background: var(--surface); border:1px solid var(--border);
  border-radius: var(--r); padding: 16px 18px 14px; backdrop-filter: blur(12px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05); transition: border-color .18s, transform .18s; }
[data-testid="stMetric"]:hover { border-color: var(--border2); transform: translateY(-2px); }
[data-testid="stMetricLabel"] p { color: var(--ink2) !important; font-size: 0.68rem !important;
  letter-spacing: 0.07em; text-transform: uppercase; font-weight: 500; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 600;
  font-family: var(--mono); font-size: 1.9rem; font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em; }
[data-testid="stMetricDelta"] { font-family: var(--mono); font-variant-numeric: tabular-nums; font-weight: 500; }

/* ---- tabs: pill nav (both dataset tabs & sub-tabs) ---- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: none; flex-wrap: wrap;
  background: rgba(255,255,255,0.02); border:1px solid var(--border);
  border-radius: 999px; padding: 5px; backdrop-filter: blur(8px); }
.stTabs [data-baseweb="tab"] { background: transparent; padding: 8px 18px;
  color: var(--ink2); font-weight: 500; font-size: 0.88rem; border-radius: 999px;
  border: 1px solid transparent; transition: all .15s; }
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); background: rgba(255,255,255,0.05); }
.stTabs [aria-selected="true"] { color: #ffffff !important; font-weight: 600;
  background: rgba(123,97,255,0.16) !important; border-color: rgba(155,135,255,0.35) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: transparent !important; height: 0; }
.stTabs [data-baseweb="tab-border"] { background: transparent !important; height: 0; }

/* ---- buttons: pill-shaped, primary = violet gradient + glow ---- */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px; border:1px solid var(--border2); background: rgba(255,255,255,0.03);
  color: var(--ink); font-weight: 500; padding: 6px 18px; transition: all .15s;
  backdrop-filter: blur(6px); }
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--primary); color: var(--primary-2); background: rgba(123,97,255,0.10); }
.stButton > button[kind="primary"], .stButton > button[kind="primaryFormSubmit"] {
  background: linear-gradient(180deg,#8b70ff,#6a4bf0); color: var(--on-primary);
  border:none; font-weight: 600; box-shadow: var(--glow), inset 0 1px 0 rgba(255,255,255,0.25); }
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); color: var(--on-primary); transform: translateY(-1px); }

/* ---- inputs / selects (rounded rect — NOT a full pill, so tall multi-
   selects with wrapped tags don't render as a giant stadium oval) ---- */
[data-baseweb="select"] > div, [data-baseweb="input"], .stTextInput input, .stNumberInput input {
  background: rgba(255,255,255,0.03) !important; border-color: var(--border) !important;
  border-radius: 14px !important; }
[data-baseweb="select"] > div:focus-within { border-color: var(--primary) !important; }
[data-baseweb="tag"] { background: rgba(123,97,255,0.20) !important; border:1px solid rgba(155,135,255,0.4); }

/* ---- expander / dataframe / code (glass) ---- */
[data-testid="stExpander"] details { background: var(--surface); border:1px solid var(--border);
  border-radius: var(--r); overflow: hidden; backdrop-filter: blur(12px); }
[data-testid="stExpander"] summary { font-weight: 500; color: var(--ink2); }
[data-testid="stExpander"] summary:hover { color: var(--primary-2); }
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius: var(--r); overflow: hidden; }
[data-testid="stDataFrameResizable"] { background: var(--surface-solid); }
pre, code, [data-testid="stCodeBlock"] { border-radius: 14px !important; }
[data-testid="stCodeBlock"] { border:1px solid var(--border); }

/* ---- alerts ---- */
[data-testid="stAlert"], [data-testid="stNotification"] {
  border-radius: var(--r); border:1px solid var(--border); backdrop-filter: blur(8px); }

/* ---- progress (violet) ---- */
[data-testid="stProgress"] > div > div { background: rgba(255,255,255,0.06); border-radius: 999px; height: 8px; }
[data-testid="stProgress"] > div > div > div { background: linear-gradient(90deg,#7b61ff,#9b87ff); border-radius: 999px; }

[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: var(--ink2); }

/* ---- main-area radios as pill nav (dataset & section pickers; sidebar
   radios keep the classic dot look) ---- */
.block-container [data-testid="stRadio"] [role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
.block-container [data-testid="stRadio"] label {
  border: 1px solid var(--border); border-radius: 999px; padding: 7px 16px;
  background: rgba(255,255,255,0.02); transition: all .15s; margin: 0;
  backdrop-filter: blur(6px); }
.block-container [data-testid="stRadio"] label:hover {
  border-color: var(--border2); background: rgba(255,255,255,0.05); }
.block-container [data-testid="stRadio"] label:has(input:checked) {
  background: rgba(123,97,255,0.16); border-color: rgba(155,135,255,0.35); }
.block-container [data-testid="stRadio"] label:has(input:checked) p {
  color: #ffffff; font-weight: 600; }
.block-container [data-testid="stRadio"] label > div:first-child { display: none; }

/* ---- de-Streamlit chrome ---- */
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stStatusWidget"] { display: none !important; }
#MainMenu, footer { display: none !important; }
[data-testid="stHeader"] { height: 0; background: transparent; }

/* ---- accessibility: focus + reduced motion ---- */
:focus-visible { outline: 2px solid var(--primary) !important; outline-offset: 2px; border-radius: 999px; }
.stButton > button:focus-visible, [data-baseweb="tab"]:focus-visible { outline: 2px solid var(--primary) !important; }
button, [role="button"], [data-baseweb="tab"], summary, label[data-baseweb] { cursor: pointer; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important; animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important; scroll-behavior: auto !important; }
  [data-testid="stMetric"]:hover { transform: none; }
}
</style>
""".replace("%ORBITS%", _ORBITS)


def _plotly_template() -> go.layout.Template:
    t = go.layout.Template(pio.templates["plotly_dark"])
    t.layout.paper_bgcolor = "rgba(0,0,0,0)"
    t.layout.plot_bgcolor = "rgba(0,0,0,0)"
    t.layout.font = dict(family=_UI, color=INK2, size=12)
    t.layout.colorway = _SERIES
    t.layout.title = dict(font=dict(family=_UI, color=INK, size=15))
    axis = dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
                tickfont=dict(family=_MONO, color=INK2, size=11),
                title=dict(font=dict(family=_UI, color=INK2)))
    t.layout.xaxis = axis
    t.layout.yaxis = axis
    t.layout.legend = dict(font=dict(color=INK2, size=11),
                           bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)")
    t.layout.hoverlabel = dict(font=dict(family=_MONO, size=12),
                               bgcolor="#14141e", bordercolor="rgba(155,135,255,0.35)")
    t.layout.margin = dict(l=0, r=0, t=28, b=0)
    return t


def inject_theme() -> None:
    """Inject the CSS and register+select the custom Plotly template."""
    pio.templates["quant"] = _plotly_template()
    pio.templates.default = "quant"
    st.markdown(_CSS, unsafe_allow_html=True)


# brand mark: 4-point sparkle (white on the violet badge)
_MARK = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none">
  <path d="M12 2 L13.9 9.1 L21 12 L13.9 14.9 L12 22 L10.1 14.9 L3 12 L10.1 9.1 Z" fill="#ffffff"/>
  <circle cx="18.5" cy="5.5" r="1.15" fill="#ffffff" opacity="0.85"/>
</svg>"""


def app_header(title: str, highlight: str, subtitle: str, chips: list[str]) -> None:
    """Branded hero header — replaces st.title()/st.caption()."""
    chip_html = "".join(f'<span class="qr-chip">{c}</span>' for c in chips)
    st.markdown(f"""
<div class="qr-hero">
  <div class="qr-badge">{_MARK}</div>
  <div class="qr-h-txt">
    <div class="qr-title">{title} <span>{highlight}</span></div>
    <div class="qr-sub">{subtitle}</div>
  </div>
  <div class="qr-chips">{chip_html}</div>
</div>
""", unsafe_allow_html=True)
