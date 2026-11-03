"""Project site + live GSM estimator.

Every number on this site is computed from the files in outputs/ (the out-of-fold predictions the
scripts produced), so the site always matches the actual runs. Pages whose files are missing say which
script to run.

Run:  streamlit run app.py
"""
import base64
import io
import json
import math
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as C
from common import COVERED_MAX, metrics
from live_camera import camera_input
from predict import interval, load_interval, load_model, predict_image
from train_cv import device

TITLE = "Non-Destructive Fabric GSM Estimation"
SUBTITLE = "Estimating fabric weight (grams per square metre) from a microscope photo, without cutting the fabric"
ORG = "Centre for Computer Vision Research, RV College of Engineering, Bengaluru"

OUT = C.OUT_DIR
DARK, MID, LIGHT, PALE = "#3d2c77", "#6a4fab", "#b9acdf", "#f3eff9"
GREEN, AMBER, RED, GREY = "#2e8b57", "#d58a1c", "#c0392b", "#9a93ad"
BANDS = [(0, 110, "Light", "up to 110 GSM", "shirts, linings"), (110, 200, "Medium", "111–200 GSM", "trousers, light jackets"),
         (200, 10_000, "Heavy", "above 200 GSM", "denim, upholstery")]

st.set_page_config(page_title="Fabric GSM Estimation", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
:root {{--ink:#1f1a33; --ink2:#4a4560; --line:#e7e1f2; --body:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;
        --head:'Plus Jakarta Sans','Inter','Segoe UI',system-ui,sans-serif;}}
html {{font-size: 16px;}}
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, input, button, textarea, select,
[data-testid="stSidebar"], [data-baseweb] {{font-family: var(--body);}}
.stApp {{background: linear-gradient(180deg, #faf8fe 0%, #ffffff 340px);}}
.stMarkdown p, .stMarkdown li {{font-size: .98rem; line-height: 1.65; color: var(--ink);}}
.stMarkdown h2, .stMarkdown h2 * {{font-family: var(--head) !important; font-size: 1.38rem !important; color: {DARK} !important;
        font-weight: 800 !important; letter-spacing: -.01em;}}
.stMarkdown h2 {{margin-top: 1.9rem !important; padding-bottom: .45rem !important; border-bottom: 1px solid var(--line);}}
.stMarkdown h3, .stMarkdown h3 * {{font-family: var(--head) !important; font-size: 1.08rem !important; color: {DARK} !important;
        font-weight: 700 !important;}}
.stMarkdown h3 {{margin-top: 1.2rem !important;}}
[data-testid="stHeaderActionElements"], .stMarkdown h2 a, .stMarkdown h3 a {{display:none !important;}}
.block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; margin-left: auto !important;
        margin-right: auto !important; width: 100%;}}
[data-testid="stToolbar"], [data-testid="stDeployButton"], #MainMenu {{visibility: hidden;}}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="collapsedControl"] * {{
        visibility: visible !important;}}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button, [data-testid="collapsedControl"] button {{
        background:{MID} !important; color:#fff !important; border-radius:10px !important;
        box-shadow:0 4px 12px rgba(61,44,119,.3);}}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *, [data-testid="collapsedControl"] button * {{
        color:#fff !important;}}
/* ---- hero */
.hero {{position:relative; overflow:hidden; background: radial-gradient(circle at 88% 15%, #8f74d6 0%, {MID} 38%, {DARK} 100%);
        color:#fff; border-radius: 20px; padding: 30px 34px; margin-bottom: 18px; box-shadow: 0 14px 34px rgba(61,44,119,.22);}}
.hero:after {{content:''; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
        background: repeating-linear-gradient(45deg, rgba(255,255,255,.07) 0 6px, transparent 6px 14px);}}
.hero .kick {{font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:#d9cff7; font-weight:600; margin-bottom:8px;}}
.hero h1 {{font-family: var(--head) !important; color:#fff !important; font-size: 2rem !important; font-weight: 800 !important;
        margin: 0 0 8px 0; line-height: 1.15; letter-spacing:-.015em; padding:0 !important;}}
.hero p {{color:#ece6fb !important; margin: 0; font-size: 1.02rem; max-width: 760px;}}
.hero .org {{color:#cfc4ef; font-size: .84rem; margin-top: 12px;}}
.hero .chips {{margin-top:16px; display:flex; gap:8px; flex-wrap:wrap;}}
.hero .chips span {{background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); border-radius:999px;
        padding:4px 12px; font-size:.8rem; color:#fff;}}
/* ---- cards */
.card {{background:#fff; border:1px solid var(--line); border-radius:14px; padding:15px 17px; height:100%;
        box-shadow:0 1px 2px rgba(31,26,51,.04), 0 6px 18px rgba(61,44,119,.06); position:relative; overflow:hidden;}}
.card:before {{content:''; position:absolute; left:0; top:0; bottom:0; width:4px; background:linear-gradient({MID},{DARK});}}
.card .k {{color:#6a5ca0; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600;}}
.card .v {{font-family: var(--head); color:{DARK}; font-size:1.65rem; font-weight:800; line-height:1.15; margin:5px 0 4px 0;
        font-variant-numeric: tabular-nums;}}
.card .s {{color:var(--ink2); font-size:.85rem; line-height:1.45;}}
.grade {{border-radius:14px; padding:17px 19px; color:#fff; height:100%; box-shadow:0 8px 20px rgba(31,26,51,.12);}}
.grade .t {{font-size:.72rem; opacity:.92; text-transform:uppercase; letter-spacing:.08em; font-weight:600;}}
.grade .g {{font-family: var(--head); font-size:1.32rem; font-weight:800; margin:6px 0 8px 0;}}
.grade .d {{font-size:.88rem; line-height:1.55;}}
.big-sentence {{font-size:1.14rem; line-height:1.6; color:var(--ink); background:#fff; border-radius:16px;
        padding:18px 22px; border:1px solid var(--line); border-left:6px solid {MID}; box-shadow:0 6px 18px rgba(61,44,119,.06);}}
.big-sentence b {{color:{DARK};}}
.note {{background:#f8f5fd; border:1px solid #ebe4f7; border-left:4px solid {MID}; padding:12px 16px; border-radius:10px;
        font-size:.92rem; line-height:1.6; color:var(--ink);}}
.warn {{background:#fff8ee; border:1px solid #f6e3c6; border-left:4px solid {AMBER}; padding:12px 16px; border-radius:10px;
        font-size:.92rem; line-height:1.6; color:var(--ink);}}
.result {{background:#fff; border:1px solid var(--line); border-top:5px solid {MID}; border-radius:18px; padding:22px 26px;
        box-shadow:0 10px 26px rgba(61,44,119,.10);}}
.result .big {{font-family: var(--head); font-size:2.8rem; font-weight:800; color:{DARK}; line-height:1;}}
.result .big small {{font-size:1rem; color:var(--ink2); font-weight:600; margin-left:6px;}}
.dots {{display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 8px 0;}}
.dot {{width:20px; height:20px; border-radius:50%; box-shadow: inset 0 -2px 0 rgba(0,0,0,.12);}}
.legend span {{display:inline-flex; align-items:center; margin-right:20px; font-size:.85rem; color:var(--ink2);}}
.legend i {{width:11px; height:11px; border-radius:50%; display:inline-block; margin-right:7px;}}
.step {{background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; height:100%;
        box-shadow:0 4px 14px rgba(61,44,119,.05);}}
.step .n {{display:inline-block; background:linear-gradient(135deg,{MID},{DARK}); color:#fff; border-radius:8px; width:26px; height:26px;
          text-align:center; line-height:26px; font-size:.8rem; font-weight:700; margin-bottom:8px;}}
.step .h {{font-family: var(--head); font-weight:700; color:{DARK}; font-size:1rem; margin-bottom:6px;}}
.step .old {{color:#8a3b3b; font-size:.85rem; line-height:1.5;}}
.step .new {{color:#22613f; font-size:.85rem; margin-top:5px; line-height:1.5;}}
.flow {{display:flex; align-items:stretch; gap:0; flex-wrap:wrap; margin: 6px 0 14px 0;}}
.flow .box {{flex:1; min-width:140px; background:#fff; border:1px solid var(--line); border-top:3px solid {MID};
        border-radius:12px; padding:12px 14px; font-size:.86rem; color:var(--ink2); box-shadow:0 4px 12px rgba(61,44,119,.05);}}
.flow .box b {{font-family: var(--head); color:{DARK}; display:block; margin-bottom:4px; font-size:.95rem;}}
.flow .arr {{align-self:center; color:{MID}; font-size:1.5rem; padding:0 6px;}}
table.nice {{border-collapse:separate; border-spacing:0; width:100%; font-size:.88rem; border:1px solid var(--line);
        border-radius:12px; overflow:hidden; box-shadow:0 4px 14px rgba(61,44,119,.05);}}
table.nice th {{background:{DARK}; color:#fff; padding:10px 12px; font-weight:600; text-align:left; font-size:.8rem;
        letter-spacing:.02em;}}
table.nice td {{padding:9px 12px; border-bottom:1px solid #f0ebf8; font-variant-numeric: tabular-nums; color:var(--ink);}}
table.nice tr:last-child td {{border-bottom:none;}}
table.nice tr:nth-child(even) td {{background:#fbfafe;}}
table.nice tr.hl td {{background:#ece5fa; font-weight:700;}}
.foot {{color:#8a849c; font-size:.8rem; border-top:1px solid var(--line); margin-top:40px; padding-top:14px;
        display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;}}
[data-testid="stCaptionContainer"] p {{font-size:.82rem !important; color:#7a7490 !important;}}
/* ---- photo cards */
.photos {{display:grid; gap:14px; margin:8px 0 6px 0;}}
.ph {{background:#fff; border:1px solid var(--line); border-radius:14px; overflow:hidden; box-shadow:0 6px 16px rgba(61,44,119,.08);}}
.ph .im {{position:relative;}}
.ph img {{width:100%; display:block; aspect-ratio: 4 / 3; object-fit:cover;}}
.ph .tag {{position:absolute; left:10px; top:10px; background:rgba(31,26,51,.78); color:#fff; font-size:.72rem; font-weight:600;
        letter-spacing:.05em; text-transform:uppercase; padding:4px 9px; border-radius:999px;}}
.ph .cap {{padding:10px 13px 12px 13px;}}
.ph .cap b {{font-family: var(--head); color:{DARK}; font-size:.98rem; display:block;}}
.ph .cap span {{color:var(--ink2); font-size:.82rem; line-height:1.45; display:block; margin-top:3px;}}
.split {{background:#fff; border:1px solid var(--line); border-radius:16px; padding:14px 16px; height:100%;
        box-shadow:0 6px 16px rgba(61,44,119,.06);}}
.split .ttl {{font-family: var(--head); font-weight:700; color:{DARK}; font-size:1rem; margin-bottom:2px;}}
.split .sub {{font-size:.84rem; color:var(--ink2); margin-bottom:10px;}}
.pair {{display:grid; grid-template-columns:1fr 1fr; gap:10px;}}
.pair .im {{position:relative;}}
.pair img {{width:100%; border-radius:10px; display:block; aspect-ratio: 4 / 3; object-fit:cover;}}
.pair .lab {{position:absolute; left:8px; bottom:8px; color:#fff; font-size:.72rem; font-weight:700; padding:3px 8px;
        border-radius:6px; letter-spacing:.04em;}}
/* ---- page header */
.phead {{display:flex; align-items:center; gap:18px; padding:20px 24px; margin:0 0 20px 0; border-radius:18px;
        background:#fff; border:1px solid var(--line); box-shadow:0 8px 22px rgba(61,44,119,.07); position:relative; overflow:hidden;}}
.phead:after {{content:''; position:absolute; right:0; top:0; bottom:0; width:38%;
        background:linear-gradient(90deg, rgba(255,255,255,0), #f1ecfb);}}
.phead .ic {{flex:0 0 50px; height:50px; border-radius:14px; background:linear-gradient(135deg,{MID},{DARK});
        color:#fff; display:flex; align-items:center; justify-content:center; font-size:1.4rem;
        box-shadow:0 6px 16px rgba(61,44,119,.25); z-index:1;}}
.phead > div:last-child {{z-index:1;}}
.phead .ey {{font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:{MID}; font-weight:700;}}
.phead .ti {{font-family: var(--head); font-size:1.6rem; font-weight:800; color:{DARK}; line-height:1.2; margin:3px 0;
        letter-spacing:-.01em;}}
.phead .de {{font-size:.93rem; color:#555069;}}
/* ---- widgets */
div[data-baseweb="select"] > div {{border-radius:10px !important;}}
[data-testid="stImageCaption"], [data-testid="caption"] {{font-size:.8rem !important; color:#6f6888 !important;}}
.stRadio [role="radiogroup"] label p {{font-size:.92rem;}}
/* ---- sidebar */
[data-testid="stSidebar"] {{background:linear-gradient(180deg, {DARK} 0%, #2a1f55 100%);}}
[data-testid="stSidebar"] * {{color:#ece6fb;}}
[data-testid="stSidebar"] .sb-logo {{width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#8f74d6,{MID});
        display:flex; align-items:center; justify-content:center; font-size:1.25rem; margin-bottom:10px;
        box-shadow:0 6px 16px rgba(0,0,0,.25);}}
[data-testid="stSidebar"] .sb-title {{font-family: var(--head); font-size:1.12rem; font-weight:800; color:#fff; line-height:1.3;}}
[data-testid="stSidebar"] .sb-org {{font-size:.76rem; color:#bfb2e6; margin:4px 0 14px 0; line-height:1.45;}}
[data-testid="stSidebar"] .sb-h {{font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; color:#a99bd8;
        font-weight:700; margin:18px 0 6px 0;}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:2px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; box-sizing:border-box; border-left:3px solid transparent; padding:9px 12px; border-radius:10px; margin:0;
        cursor:pointer; transition:background .15s;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid]) {{display:none !important;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:.93rem; font-weight:500;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:rgba(255,255,255,.08);}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:#fff; border-left-color:#b9acdf; box-shadow:0 4px 12px rgba(0,0,0,.18);}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{color:{DARK} !important; font-weight:700;}}
[data-testid="stSidebar"] .kv {{display:flex; justify-content:space-between; align-items:baseline; padding:8px 0;
        border-bottom:1px solid rgba(255,255,255,.1); font-size:.83rem;}}
[data-testid="stSidebar"] .kv b {{font-family: var(--head); color:#fff; font-size:1rem; font-variant-numeric: tabular-nums;}}
[data-testid="stSidebar"] .sb-note {{font-size:.76rem; color:#bfb2e6; line-height:1.5; margin-top:12px;}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def full(fn, *a, **k):
    try:
        return fn(*a, width="stretch", **k)
    except TypeError:
        return fn(*a, use_container_width=True, **k)


FONT = "Inter, Segoe UI, sans-serif"


def chart(c, height):
    full(st.altair_chart, c.properties(height=height)
         .configure(font=FONT)
         .configure_axis(labelFontSize=12, titleFontSize=12.5, titleFontWeight=600, labelColor="#4a4560",
                         titleColor="#2a2340", gridColor="#eee9f6", domainColor="#d8d0ea", tickColor="#d8d0ea",
                         titlePadding=10, labelPadding=6)
         .configure_legend(labelFontSize=12, titleFontSize=12, labelColor="#4a4560", symbolSize=110)
         .configure_title(font=FONT, fontSize=14, color=DARK, anchor="start")
         .configure_view(strokeWidth=0))


def pil_b64(im, q=86):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def photo_b64(path, w=480, h=360):
    try:
        return pil_b64(ImageOps.fit(Image.open(path).convert("RGB"), (w, h)))
    except Exception:
        return None


def photo_cards(items, cols=3):
    """items = [(path_or_PIL, title, sub, tag)]"""
    html = []
    for src, title, sub, tag in items:
        b = pil_b64(src) if isinstance(src, Image.Image) else photo_b64(str(src))
        if not b:
            continue
        badge = f"<div class='tag'>{tag}</div>" if tag else ""
        html.append(f"<div class='ph'><div class='im'><img src='data:image/jpeg;base64,{b}'/>{badge}</div>"
                    f"<div class='cap'><b>{title}</b><span>{sub}</span></div></div>")
    if html:
        st.markdown(f"<div class='photos' style='grid-template-columns:repeat({cols},1fr)'>{''.join(html)}</div>",
                    unsafe_allow_html=True)


def pair_card(col, title, sub, a, la, ca, b, lb, cb):
    ia, ib = photo_b64(str(a)), photo_b64(str(b))
    if not (ia and ib):
        return
    col.markdown(f"<div class='split'><div class='ttl'>{title}</div><div class='sub'>{sub}</div><div class='pair'>"
                 f"<div class='im'><img src='data:image/jpeg;base64,{ia}'/><div class='lab' style='background:{ca}'>{la}</div></div>"
                 f"<div class='im'><img src='data:image/jpeg;base64,{ib}'/><div class='lab' style='background:{cb}'>{lb}</div></div>"
                 f"</div></div>", unsafe_allow_html=True)


def card(col, label, value, sub=""):
    col.markdown(f"<div class='card'><div class='k'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def html_table(df, fmts=None, highlight=None, hide=()):
    fmts = fmts or {}
    shown = [c for c in df.columns if c not in hide]
    head = "".join(f"<th>{c}</th>" for c in shown)
    body = ""
    for i, r in df.iterrows():
        cls = " class='hl'" if highlight is not None and highlight(r) else ""
        cells = "".join(f"<td>{fmts[c].format(r[c]) if c in fmts and pd.notna(r[c]) else ('–' if pd.isna(r[c]) else r[c])}</td>"
                        for c in shown)
        body += f"<tr{cls}>{cells}</tr>"
    st.markdown(f"<table class='nice'><tr>{head}</tr>{body}</table>", unsafe_allow_html=True)


def todo(cmd):
    st.info(f"Not generated yet. Run `{cmd}` and refresh.")


def mtime(p):
    return p.stat().st_mtime if p.exists() else 0


@st.cache_data
def _csv(path, _mt):
    return pd.read_csv(path)


def csv(name):
    p = OUT / name
    return _csv(str(p), mtime(p)) if p.exists() else None


def describe(tag):
    parts = tag.split("_")
    base = "EfficientNet-B0" if tag.startswith("efficientnet") else "ResNet-18"
    extra = [n for k, n in [("log", "log target"), ("huber", "Huber loss"), ("fn", "extra public data"),
                            ("src", "microscope embedding"), ("mt", "thread-density learning")] if k in parts]
    return base + (" + " + ", ".join(extra) if extra else "")


def band_name(g):
    for lo, hi, name, *_ in BANDS:
        if lo < g <= hi:
            return name
    return BANDS[0][2]


def grade(mre):
    if mre < 10:
        return "Reliable", GREEN
    if mre <= 20:
        return "Good for screening", AMBER
    return "Not reliable yet", RED


def row_metrics(sw):
    m = metrics(sw.gsm, sw.pred)
    out = {"MAE (GSM)": m["MAE"], "MRE %": m["MRE_pct"], "R²": m["R2"], "Within ±10 GSM %": m["within_10gsm_pct"]}
    for lo, hi, name, *_ in BANDS:
        g = sw[(sw.gsm > lo) & (sw.gsm <= hi)]
        out[f"{name} MAE"] = metrics(g.gsm, g.pred)["MAE"] if len(g) else np.nan
    return out


@st.cache_data
def experiments(_key):
    rows = []
    for f in sorted(OUT.glob("oof_*_gsm.csv")):
        stem = f.stem.replace("oof_", "")[:-4]
        if stem.startswith("frames"):
            continue
        if stem == "pred_mean":
            name, kind = "Always guess the average (reference)", "baseline"
        elif stem.startswith("pred_rf"):
            name, kind = "Texture features + Random Forest" + (" (variant)" if stem != "pred_rf" else ""), "baseline"
        elif stem.startswith("cnn_"):
            name, kind = describe(stem[4:]), "cnn"
        elif stem.startswith("ensemble_"):
            name, kind = "Ensemble: " + describe(stem[9:]) + " + Random Forest", "ensemble"
        else:
            continue
        rows.append({"Method": name, "kind": kind, "file": f.name, "tag": stem, **row_metrics(pd.read_csv(f))})
    return pd.DataFrame(rows).sort_values("MAE (GSM)").reset_index(drop=True) if rows else None


def exp_table():
    return experiments(tuple((f.name, mtime(f)) for f in sorted(OUT.glob("oof_*_gsm.csv"))))


def with_band(sw):
    """Our estimates given the SAME information as the earlier approach: the correct weight band.
    The estimate is kept inside that band (exactly how the earlier system clamps its own output)."""
    from junior_baseline import RANGES, oracle_category
    cats = [c for c in RANGES if c != "heavyweight_denim"]       # the band that never had training data
    out = sw.copy()
    out["pred"] = [min(max(p, RANGES[oracle_category(g, cats)][0]), RANGES[oracle_category(g, cats)][1])
                   for p, g in zip(sw.pred, sw.gsm)]
    return out


def blind_metrics(name):
    b = csv(name)
    if b is None:
        return None
    per = pd.DataFrame([metrics(g.gsm, g.pred) for _, g in b.groupby("draw")])
    return per.mean().to_dict()


@st.cache_resource
def get_model(path):
    dev = device()
    model, ck = load_model(path, dev)
    for p in model.parameters():
        p.requires_grad_(True)
    return model, ck, dev


def cam_overlay(img_arr, cam):
    import matplotlib
    c = cam / (np.abs(cam).max() + 1e-8)
    rgb = matplotlib.colormaps["bwr"]((c + 1) / 2)[..., :3]
    a = (0.6 * np.abs(c))[..., None]
    return np.clip(img_arr / 255.0 * (1 - a) + rgb * a, 0, 1)


EX = exp_table()
CNN = EX[EX.kind == "cnn"] if EX is not None else None
FINAL = CNN.iloc[0].tag[4:] if CNN is not None and len(CNN) else None      # lowest held-out MAE (pre-set rule)
if FINAL:
    BEST_TAG, BEST_NAME = f"cnn_{FINAL}", describe(FINAL)
elif EX is not None and len(EX[EX.tag != "pred_mean"]):
    # CNN cross-validation not run on this dataset yet: show the best validated method instead, by name
    _b = EX[EX.tag != "pred_mean"].iloc[0]
    BEST_TAG, BEST_NAME = _b.tag, _b.Method
else:
    BEST_TAG, BEST_NAME = None, None
FIN = pd.read_csv(OUT / f"oof_{BEST_TAG}_gsm.csv") if BEST_TAG else None
_mj = OUT / f"metrics_cnn_{FINAL}_gsm.json" if FINAL else None
PROTOCOL = json.loads(_mj.read_text()).get("protocol") if _mj is not None and _mj.exists() else None
meta = pd.read_csv(C.META_CSV) if C.META_CSV.exists() else None
if meta is not None:
    meta = meta[meta.keep]
_fnp = C.ROOT / "data" / "fabricnet_meta.csv"
FNM = pd.read_csv(_fnp) if _fnp.exists() else None


def img_path(rel):
    return C.ROOT / rel


def first_photo(sid, k=0):
    ims = meta[meta.swatch_id == sid].image.tolist()
    return img_path(ims[min(k, len(ims) - 1)]) if ims else None


@st.cache_data(show_spinner=False)
def most_similar_pair(groups):
    """(swatch, i, j) whose two photos look most alike: shows why a random split leaks."""
    best, best_d = None, 1e9
    for sid, paths in groups:
        ar = [np.asarray(Image.open(img_path(q)).convert("L").resize((64, 48)), float) for q in paths[:6]]
        for i in range(len(ar)):
            for j in range(i + 1, len(ar)):
                d = np.abs(ar[i] - ar[j]).mean()
                if d < best_d:
                    best, best_d = (sid, i, j), d
    return best


def typical_examples():
    """One fabric per weight band: the one with the median held-out error (a typical case, not the best)."""
    out = []
    for lo, hi, name, rng_txt, eg in BANDS:
        g = FIN[(FIN.gsm > lo) & (FIN.gsm <= hi)].copy()
        if not len(g):
            continue
        g["e"] = (g.pred - g.gsm).abs()
        r = g.sort_values("e").iloc[len(g) // 2]
        out.append((name, r, eg))
    return out

PAGES = [
    ("Overview", "◎", "Summary", "What the system does, how accurate it is in plain terms, and how it compares with the earlier approach"),
    ("Results", "▤", "Evaluation", "Every configuration we tried, measured on fabrics held out from training"),
    ("Leakage study", "⚠", "Evaluation", "Why testing on photos of fabrics the model has already seen inflates accuracy"),
    ("Reliability", "✓", "Validation", "Significance tests, confidence ranges, a second microscope and what the model looks at"),
    ("Method", "⚙", "Approach", "The pipeline from microscope photo to GSM estimate, and the problems it addresses"),
    ("Data", "▦", "Dataset", "The microscope photos and weighed GSM values used for training and testing"),
    ("Try the estimator", "▶", "Live demo", "Estimate the GSM of a fabric from its microscope photos"),
]
NAMES = [p[0] for p in PAGES]


def page_head(i):
    name, icon, eyebrow, desc = PAGES[i]
    st.markdown(f"<div class='phead'><div class='ic'>{icon}</div><div><div class='ey'>{eyebrow} · {i + 1} of {len(PAGES)}</div>"
                f"<div class='ti'>{name}</div><div class='de'>{desc}</div></div></div>", unsafe_allow_html=True)


with st.sidebar:
    st.markdown(f"<div class='sb-logo'>◎</div><div class='sb-title'>Fabric GSM Estimation</div><div class='sb-org'>{ORG}</div>"
                "<div class='sb-h'>Navigate</div>", unsafe_allow_html=True)
    page = st.radio("Navigate", NAMES, label_visibility="collapsed")
    if FIN is not None:
        _m = metrics(FIN.gsm, FIN.pred)
        _jb = blind_metrics("junior_blind_gsm.csv")
        rows_ = [("Typical error", f"±{_m['MAE']:.0f} GSM"), ("Relative error", f"{_m['MRE_pct']:.0f}%"),
                 ("Within ±10 GSM", f"{_m['within_10gsm_pct']:.0f}%"), ("Unseen fabrics tested", f"{len(FIN)}")]
        if _jb:
            rows_.append(("vs earlier (photo only)", f"{_jb['MAE'] / _m['MAE']:.1f}× better"))
        st.markdown("<div class='sb-h'>Final model at a glance</div>" +
                    "".join(f"<div class='kv'><span>{k}</span><b>{v}</b></div>" for k, v in rows_) +
                    "<div class='sb-note'>All numbers are measured on fabrics the model never saw during training. "
                    "GSM = grams per square metre.</div>", unsafe_allow_html=True)


# ================================================================== OVERVIEW
if page == NAMES[0]:
    chips = "".join(f"<span>{c}</span>" for c in ["USB microscope", "ResNet-18", "Grouped 5-fold testing",
                                                  "Confidence ranges", "Grad-CAM"])
    st.markdown(f'<div class="hero"><div class="kick">Computer vision · Textile testing</div><h1>{TITLE}</h1>'
                f'<p>{SUBTITLE}</p><div class="chips">{chips}</div><div class="org">{ORG}</div></div>',
                unsafe_allow_html=True)
    if FIN is None:
        todo("python src/train_cv.py")
    else:
        m = metrics(FIN.gsm, FIN.pred)
        n = len(FIN)
        within = int(round(m["within_10gsm_pct"] / 100 * n))
        st.markdown(
            f"<div class='big-sentence'>On fabric it has <b>never seen</b>, our system estimates GSM from a "
            f"microscope photo with a typical error of <b>about ±{m['MAE']:.0f} GSM ({m['MRE_pct']:.0f}%)</b>. "
            f"It needs <b>only the photo</b>: no fabric type, no weight category, no cutting.</div>",
            unsafe_allow_html=True)
        if not FINAL:
            st.caption(f"Scores shown: {BEST_NAME}, tested on {n} unseen fabrics. The CNN's cross-validation on this "
                       "dataset is pending; the live estimator uses the CNN.")

        if meta is not None:
            st.markdown("## What the system sees")
            items = []
            for name, r, eg in typical_examples():
                ph = first_photo(r.swatch_id)
                if ph is not None:
                    items.append((ph, f"Weighed {r.gsm:.0f} GSM · estimated {r.pred:.0f}",
                                  f"Typical {name.lower()} fabric ({eg}), estimated while unseen: off by "
                                  f"{r.pred - r.gsm:+.0f} GSM.", f"{name} fabric"))
            photo_cards(items)
            st.caption("For each weight band, the fabric with the median error is shown: a typical case, not the best one.")

        st.markdown("## How accurate is it, in plain terms?")
        cols = st.columns(3, gap="medium")
        for col, (lo, hi, name, rng_txt, eg) in zip(cols, BANDS):
            g = FIN[(FIN.gsm > lo) & (FIN.gsm <= hi)]
            if not len(g):
                continue
            mb = metrics(g.gsm, g.pred)
            label, colr = grade(mb["MRE_pct"])
            ref = int(round(g.gsm.median()))
            col.markdown(
                f"<div class='grade' style='background:{colr}'><div class='t'>{name} fabrics · {rng_txt}</div>"
                f"<div class='g'>{label}</div><div class='d'>Typical error ±{mb['MAE']:.0f} GSM ({mb['MRE_pct']:.0f}%). "
                f"A {ref} GSM fabric typically reads between {ref - mb['MAE']:.0f} and {ref + mb['MAE']:.0f}.<br>"
                f"<span style='opacity:.85'>{len(g)} test fabrics · e.g. {eg}</span></div></div>",
                unsafe_allow_html=True)
        st.caption("Grades: Reliable = under 10% typical error · Good for screening = 10–20% · "
                   "Not reliable yet = above 20%.")

        st.markdown("### Every dot is one fabric the system had never seen")
        err = (FIN.pred - FIN.gsm).abs()
        dots = "".join(
            f"<div class='dot' title='{s}: weighed {g:.0f}, estimated {p:.0f}' style='background:"
            f"{GREEN if e <= 10 else (AMBER if e <= 25 else RED)}'></div>"
            for s, g, p, e in sorted(zip(FIN.swatch_id, FIN.gsm, FIN.pred, err), key=lambda t: t[3]))
        st.markdown(f"<div class='dots'>{dots}</div><div class='legend'>"
                    f"<span><i style='background:{GREEN}'></i>within 10 GSM ({int((err <= 10).sum())})</span>"
                    f"<span><i style='background:{AMBER}'></i>10–25 GSM off ({int(((err > 10) & (err <= 25)).sum())})</span>"
                    f"<span><i style='background:{RED}'></i>more than 25 GSM off ({int((err > 25).sum())})</span></div>",
                    unsafe_allow_html=True)

        # ---------------- earlier approach vs ours
        st.markdown("## Compared with the earlier approach")
        jo = csv("oof_junior_oracle_gsm.csv")
        jb = blind_metrics("junior_blind_gsm.csv")
        ju = csv("oof_junior_oracle_gsm_untrained.csv")
        jt = csv("oof_junior_oracle_train.csv")
        if jo is None or jb is None:
            todo("python src/junior_baseline.py ; python src/junior_baseline.py --untrained ; "
                 "python src/junior_baseline.py --split train")
        else:
            mo = metrics(jo.gsm, jo.pred)
            mu = metrics(ju.gsm, ju.pred) if ju is not None else None
            mt = metrics(jt.gsm, jt.pred) if jt is not None else None
            mb = metrics(*(lambda d: (d.gsm, d.pred))(with_band(FIN)))
            st.markdown(
                "The earlier system used separate models per \"fabric category\", but the categories were "
                "**weight bands** (for example 80–140 GSM), and the user had to **pick the band before getting an "
                "estimate**. We re-ran its exact recipe on the same unseen fabrics and compared it with ours in "
                "the two real situations: an **unknown fabric** (photo only), and **checking a fabric against a "
                "known specification** (the expected weight band is known).")
            rows = [
                ("Unknown fabric: earlier approach (band unknown)", jb["MAE"], RED, "band chosen without knowing the weight"),
                ("Unknown fabric: our system, photo only", m["MAE"], DARK, "no input except the photo"),
                ("Known band: earlier approach", mo["MAE"], GREY, "user supplies the correct weight band"),
                ("Known band: our system, kept inside the same band", mb["MAE"], MID, "same information as the earlier approach"),
                ("Known band: same design, NEVER trained", mu["MAE"] if mu else None, "#c9c4d6",
                 "control: how much the band alone gives away"),
                ("Earlier approach on its own training photos", mt["MAE"] if mt else None, "#c9c4d6",
                 "how it was originally checked: not a test"),
            ]
            cmp_ = pd.DataFrame([r for r in rows if r[1] is not None], columns=["Setting", "MAE", "colour", "why"])
            bars = alt.Chart(cmp_).mark_bar(cornerRadiusEnd=6, size=26).encode(
                x=alt.X("MAE:Q", title="Typical error on unseen fabric (GSM), lower is better",
                        scale=alt.Scale(domain=[0, float(cmp_.MAE.max()) * 1.12], nice=False)),
                y=alt.Y("Setting:N", sort=None, title=None, axis=alt.Axis(labelLimit=520)),
                color=alt.Color("colour:N", scale=None), tooltip=["Setting", alt.Tooltip("MAE:Q", format=".1f"), "why"])
            text = bars.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold").encode(
                text=alt.Text("MAE:Q", format=".1f"), color=alt.value("#1f1a33"))
            chart(bars + text, 52 * len(cmp_))
            def cmp_word(a, b):
                return (f"ours is {b / a:.1f}× more accurate" if a < b else
                        f"earlier is {a / b:.1f}× more accurate" if a > b else "equally accurate")
            c1, c2, c3 = st.columns(3, gap="medium")
            card(c1, "Unknown fabric", f"±{m['MAE']:.0f} vs ±{jb['MAE']:.0f}",
                 f"ours vs earlier: {cmp_word(m['MAE'], jb['MAE'])}")
            card(c2, "Known weight band", f"±{mb['MAE']:.0f} vs ±{mo['MAE']:.0f}",
                 f"ours vs earlier: {cmp_word(mb['MAE'], mo['MAE'])}")
            if mu:
                card(c3, "Band alone, no training", f"±{mu['MAE']:.0f} GSM",
                     f"R² {mu['R2']:.2f}: the band itself carries most of the answer")
            st.write("")
            msg = (f"<b>Unknown fabric</b>: the earlier approach needs a weight band the user cannot know; picking one "
                   f"blindly gives ±{jb['MAE']:.0f} GSM. Ours gives ±{m['MAE']:.0f} GSM from the photo alone. "
                   f"<b>Known specification</b>: given the correct band, the earlier approach reaches ±{mo['MAE']:.0f} GSM "
                   f"and ours, kept inside the same band, reaches ±{mb['MAE']:.0f} GSM.")
            if mu:
                msg += (f" A network that was never trained already reaches ±{mu['MAE']:.0f} GSM (R² {mu['R2']:.2f}) "
                        "from the band alone, so most of the known-band accuracy comes from the information the user "
                        "supplies.")
            st.markdown(f"<div class='note'>{msg}</div>", unsafe_allow_html=True)

        st.markdown("## What we changed")
        steps = [
            ("Honest testing", "Never tested on unseen fabric", "Every result measured on fabrics held out from training"),
            ("One model", "Separate models per weight band, user picks the band", "One model for all fabrics, photo only"),
            ("Full range", "Output squashed and clamped to the chosen band", "Direct estimate across the whole range"),
            ("Clean data", "Duplicate and mislabelled photos", "Conflicting photos removed, photos of a fabric averaged"),
            ("Trust", "A single number, no explanation", "A confidence range and a heatmap with every estimate"),
            ("More data", "One small set from one microscope", "Extra public images, scale-matched, thread-density learning"),
        ]
        for row in (steps[:3], steps[3:]):
            cols = st.columns(3, gap="medium")
            for i, (col, (h, old, new)) in enumerate(zip(cols, row)):
                k = steps.index((h, old, new)) + 1
                col.markdown(f"<div class='step'><div class='n'>{k}</div><div class='h'>{h}</div>"
                             f"<div class='old'>Before: {old}</div><div class='new'>Now: {new}</div></div>",
                             unsafe_allow_html=True)
            st.write("")

# ================================================================== RESULTS
if page == NAMES[1]:
    page_head(1)
    if EX is None:
        todo("python src/baselines.py  and  python src/train_cv.py")
    else:
        fin = EX[EX.tag == BEST_TAG].iloc[0]
        st.markdown("## Final model on unseen fabrics")
        if not FINAL:
            st.markdown("<div class='warn'>The CNN's cross-validation has not been run on this dataset yet "
                        "(<code>python src/train_cv.py ...</code>). The best validated method is shown instead.</div>",
                        unsafe_allow_html=True)
            st.write("")
        st.markdown(f"<div class='note'><b>{BEST_NAME}</b>, chosen by a rule fixed before the experiments: "
                    "the lowest typical error on held-out fabrics. Every number here comes from fabrics the model "
                    "never saw during training (" + ("original fabrics: 5-fold cross-validation; new fabrics: "
                    "held out in 5 rounds" if PROTOCOL else "5-fold cross-validation, fabrics with the same GSM kept "
                    "together") + ")."
                    "</div>", unsafe_allow_html=True)
        st.write("")
        c = st.columns(4, gap="medium")
        card(c[0], "Typical error", f"±{fin['MAE (GSM)']:.1f}", "GSM (mean absolute error)")
        card(c[1], "Relative error", f"{fin['MRE %']:.0f}%", "of the true weight")
        card(c[2], "Light fabrics", f"±{fin['Light MAE']:.1f}", "GSM typical error")
        card(c[3], "Within ±10 GSM", f"{fin['Within ±10 GSM %']:.0f}%", f"of {len(FIN)} unseen fabrics")

        st.markdown("### Every configuration we tried")
        extra = []
        jo = csv("oof_junior_oracle_gsm.csv")
        jb = blind_metrics("junior_blind_gsm.csv")
        tab = EX.drop(columns=["kind", "file"]).copy()
        if jb is not None:
            extra.append({"Method": "Earlier approach, weight band not known", "tag": "junior_blind",
                          "MAE (GSM)": jb["MAE"], "MRE %": jb["MRE_pct"], "R²": jb["R2"],
                          "Within ±10 GSM %": jb["within_10gsm_pct"]})
        if jo is not None:
            extra.append({"Method": "Earlier approach, told the correct weight band", "tag": "junior_oracle",
                          **row_metrics(jo)})
            extra.append({"Method": f"{BEST_NAME}, kept inside the correct weight band", "tag": "ours_band",
                          **row_metrics(with_band(FIN))})
        tab = pd.concat([tab, pd.DataFrame(extra)], ignore_index=True).sort_values("MAE (GSM)")
        html_table(tab,
                   {k: "{:.1f}" for k in ["MAE (GSM)", "MRE %", "Light MAE", "Medium MAE", "Heavy MAE"]}
                   | {"R²": "{:.2f}", "Within ±10 GSM %": "{:.0f}"},
                   highlight=lambda r: r["tag"] == BEST_TAG, hide=("tag",))
        st.caption("Highlighted row = final model (photo only). Rows mentioning the weight band use the correct band "
                   "as extra input, so compare them with each other, not with photo-only methods.")

        cl, cr = st.columns(2, gap="large")
        with cl:
            st.markdown("### Error by fabric weight")
            pick = list(dict.fromkeys(t for t in ["pred_rf", "cnn_resnet18", BEST_TAG] if t in set(EX.tag)))
            order = [EX.set_index("tag").Method[t] for t in pick]
            bd = EX[EX.tag.isin(pick)].melt(id_vars=["Method"], value_vars=["Light MAE", "Medium MAE", "Heavy MAE"],
                                            var_name="band", value_name="MAE")
            bd["band"] = bd.band.str.replace(" MAE", "")
            ch = alt.Chart(bd).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("band:N", sort=["Light", "Medium", "Heavy"], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Method:N", sort=order), y=alt.Y("MAE:Q", title="Typical error (GSM)"),
                color=alt.Color("Method:N", scale=alt.Scale(domain=order, range=[LIGHT, MID, DARK][-len(order):]),
                                legend=alt.Legend(orient="bottom", labelLimit=420, columns=1, title=None)),
                tooltip=["Method", "band", alt.Tooltip("MAE:Q", format=".1f")])
            chart(ch, 360)
            st.caption("Heavy fabrics have very few examples, so their error stays high.")
        with cr:
            st.markdown("### Estimated vs weighed")
            sw = FIN.copy()
            sw["band"] = sw.gsm.map(band_name)
            hi = float(max(sw.gsm.max(), sw.pred.max()) + 15)
            line = alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]})).mark_line(color="#999", strokeDash=[5, 4], clip=True).encode(x="x", y="y")
            band = alt.Chart(pd.DataFrame({"x": [0, hi], "lo": [-10, hi - 10], "hi": [10, hi + 10]})).mark_area(
                opacity=.15, color=MID, clip=True).encode(x="x", y="lo", y2="hi")
            pts = alt.Chart(sw).mark_circle(size=120).encode(
                x=alt.X("gsm:Q", title="Weighed GSM", scale=alt.Scale(domain=[60, hi])),
                y=alt.Y("pred:Q", title="Estimated GSM (unseen)", scale=alt.Scale(domain=[60, hi])),
                color=alt.Color("band:N", scale=alt.Scale(domain=["Light", "Medium", "Heavy"], range=[MID, "#2f8f83", AMBER]),
                                title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["swatch_id", "gsm", alt.Tooltip("pred:Q", format=".1f")])
            chart(band + line + pts, 360)
            st.caption("Shaded band = within ±10 GSM; dashed line = perfect estimate.")
        steps_ = [("cnn_resnet18", "Baseline ResNet-18"), ("cnn_resnet18_log_huber", "+ log target, Huber loss"),
                  ("cnn_resnet18_log_huber_fn_src", "+ public data, microscope embedding"),
                  ("cnn_resnet18_log_huber_fn_src_mt", "+ thread-density learning")]
        have = [(t, n) for t, n in steps_ if t in set(EX.tag)]
        if len(have) >= 2:
            st.markdown("### How each change moved the error")
            sd = pd.DataFrame([{"step": f"{[x for x, _ in steps_].index(t) + 1}. {n}",
                                "MAE": float(EX.set_index("tag").loc[t, "MAE (GSM)"]),
                                "final": t == f"cnn_{FINAL}"} for t, n in have])
            base = alt.Chart(sd).encode(y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=360)))
            br = base.mark_bar(cornerRadiusEnd=5, size=24).encode(
                x=alt.X("MAE:Q", title="Typical error on unseen fabric (GSM)",
                        scale=alt.Scale(domain=[0, float(sd.MAE.max()) * 1.15], nice=False), axis=alt.Axis(tickCount=6)),
                color=alt.condition("datum.final", alt.value(DARK), alt.value(LIGHT)),
                tooltip=["step", alt.Tooltip("MAE:Q", format=".1f")])
            tx = base.mark_text(align="left", dx=6, fontSize=12.5, fontWeight=600, color="#1f1a33").encode(
                x="MAE:Q", text=alt.Text("MAE:Q", format=".1f"))
            chart(br + tx, 46 * len(sd) + 30)
            st.caption("Each step adds one change to the one above. The steps together lower the error; "
                       "single steps are too small to prove with 37 fabrics (see Reliability).")

        st.markdown("### Every unseen fabric: weighed vs estimated")
        dd = FIN.sort_values(["gsm", "pred"]).reset_index(drop=True).copy()
        dd["n"] = dd.index + 1
        dd["err"] = (dd.pred - dd.gsm).abs()
        dd["quality"] = np.where(dd.err <= 10, "within 10 GSM", np.where(dd.err <= 25, "10–25 GSM off", "over 25 GSM off"))
        qd = ["within 10 GSM", "10–25 GSM off", "over 25 GSM off"]
        xs = alt.X("n:O", title="Unseen fabrics, sorted by weighed GSM", axis=alt.Axis(labels=False, ticks=False))
        rule = alt.Chart(dd).mark_rule(strokeWidth=3, opacity=.75).encode(
            x=xs, y=alt.Y("gsm:Q", title="GSM (g/m²)"), y2="pred:Q",
            color=alt.Color("quality:N", scale=alt.Scale(domain=qd, range=[GREEN, AMBER, RED]), title=None,
                            legend=alt.Legend(orient="top")))
        wt = alt.Chart(dd).mark_point(shape="diamond", size=70, filled=True, color="#8a849c").encode(
            x=xs, y="gsm:Q", tooltip=["swatch_id", alt.Tooltip("gsm:Q", title="weighed"),
                                       alt.Tooltip("pred:Q", title="estimated", format=".1f")])
        es = alt.Chart(dd).mark_circle(size=70, color=DARK).encode(
            x=xs, y="pred:Q", tooltip=["swatch_id", alt.Tooltip("gsm:Q", title="weighed"),
                                        alt.Tooltip("pred:Q", title="estimated", format=".1f")])
        chart(rule + wt + es, 340)
        st.caption("Grey diamond = weighed GSM · purple dot = estimate made while the fabric was unseen · "
                   "line colour = size of the error.")

        st.markdown("<div class='note'><b>Reading the numbers.</b> Typical error (MAE): how far off the estimate is, "
                    "on average, in GSM. Relative error (MRE): the same as a percentage. R²: how much of the "
                    "difference between fabrics the model explains (1 = all of it, 0 = none).</div>",
                    unsafe_allow_html=True)

# ================================================================== LEAKAGE
if page == NAMES[2]:
    page_head(2)
    st.markdown("## Why an accuracy figure can be misleading")
    st.markdown("Each fabric was photographed several times, seconds apart. If photos are split **at random** into "
                "training and test, near-identical photos of the same fabric end up on both sides: the model is "
                "tested on fabric it has effectively already seen. Splitting **by fabric** keeps every photo of a "
                "fabric on one side. Same models, same data; only the way of testing differs.")
    if meta is not None:
        sw_ = meta.groupby("swatch_id").image.apply(list)
        best = most_similar_pair(tuple((s, tuple(l)) for s, l in sw_.items() if len(l) >= 2))
        if best:
            s1, i1, i2 = best
            gs = meta.groupby("swatch_id").gsm.first()
            s2 = (gs - (gs.max() if gs[s1] < gs.median() else gs.min())).abs().idxmin()
            c1, c2 = st.columns(2, gap="medium")
            pair_card(c1, "Random photo split", f"Two photos of the SAME fabric ({gs[s1]:.0f} GSM) land on both sides",
                      img_path(sw_[s1][i1]), "TRAIN", AMBER, img_path(sw_[s1][i2]), "TEST", AMBER)
            pair_card(c2, "Split by fabric (honest)", "The test fabric was never seen in training",
                      img_path(sw_[s1][i1]), "TRAIN", DARK, first_photo(s2), "TEST", DARK)
            st.write("")
    lk = csv("leakage_study.csv")
    if lk is None:
        todo("python src/baselines.py --split random ; python src/train_cv.py --split random ; python src/leakage_report.py")
    else:
        cols = st.columns(len(lk), gap="medium")
        for c_, (_, r) in zip(cols, lk.iterrows()):
            card(c_, r.model, f"{r.MAE_inflation:.0f} GSM hidden",
                 f"random split says ±{r.MAE_random:.1f} · honest test says ±{r.MAE_grouped:.1f}")
        long = pd.concat([lk.assign(split="Random photo split (looks better)", MAE=lk.MAE_random, R2=lk.R2_random),
                          lk.assign(split="Split by fabric (honest)", MAE=lk.MAE_grouped, R2=lk.R2_grouped)])
        dom = ["Random photo split (looks better)", "Split by fabric (honest)"]
        st.write("")
        cl, cr = st.columns(2, gap="large")
        for col_, metric, title in [(cl, "MAE", "Typical error (GSM)"), (cr, "R2", "R² (1 = perfect)")]:
            ch = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=300)),
                xOffset=alt.XOffset("split:N", sort=dom), y=alt.Y(f"{metric}:Q", title=title),
                color=alt.Color("split:N", scale=alt.Scale(domain=dom, range=[AMBER, DARK]), title=None,
                                legend=alt.Legend(orient="bottom")),
                tooltip=["model", "split", alt.Tooltip(f"{metric}:Q", format=".2f")])
            with col_:
                chart(ch, 360)
        jt = csv("oof_junior_oracle_train.csv")
        if jt is not None:
            mt = metrics(jt.gsm, jt.pred)
            st.markdown(f"<div class='warn'>The earlier approach was only ever checked on its own training photos. "
                        f"Re-run that way, it reports ±{mt['MAE']:.1f} GSM, a figure that says nothing about new fabric."
                        f"</div>", unsafe_allow_html=True)
            st.write("")
        st.markdown("<div class='note'>Testing on photos the model has effectively seen makes it look far more "
                    "accurate than it is. Every other result on this site is measured with the honest split.</div>",
                    unsafe_allow_html=True)

# ================================================================== RELIABILITY
if page == NAMES[3]:
    page_head(3)
    sec = st.radio("Section", ["Statistical significance", "Confidence ranges", "Different microscope",
                               "What the model looks at", "Edge-shortcut check"], horizontal=True,
                   label_visibility="collapsed")

    if sec == "Statistical significance":
        st.markdown("## Are the improvements real or luck?")
        st.markdown("Two models are compared on the same unseen fabrics, fabric by fabric (paired Wilcoxon test, "
                    "plus a bootstrap 95% interval for the difference). A negative difference means A is better.")
        sg = csv("significance.csv")
        if sg is None:
            todo("python src/significance.py")
        else:
            def nm(s):
                if s.startswith("cnn_"):
                    return describe(s[4:-4] if s.endswith("_gsm") else s[4:])
                return {"pred_rf_gsm": "Texture + Random Forest", "pred_mean_gsm": "Always guess the average",
                        "junior_oracle_gsm": "Earlier approach (told band)", "junior_gsm": "Earlier approach (told band)"}.get(s, s)
            t = pd.DataFrame({
                "Model A": sg.A.map(nm), "Model B": sg.B.map(nm), "Error A": sg.MAE_A, "Error B": sg.MAE_B,
                "Difference": sg.MAE_diff,
                "95% interval": [f"{a:+.1f} to {b:+.1f}" for a, b in zip(sg.CI95_low, sg.CI95_high)],
                "p-value": sg.p_value,
                "Verdict": ["real difference" if p < 0.05 else ("likely real (interval excludes 0)" if (h < 0 or l > 0)
                            else "could be chance") for p, l, h in zip(sg.p_value, sg.CI95_low, sg.CI95_high)]})
            html_table(t, {"Error A": "{:.1f}", "Error B": "{:.1f}", "Difference": "{:+.1f}", "p-value": "{:.3f}"})
            st.caption(f"With {len(FIN) if FIN is not None else 'few'} test fabrics, small differences may not reach "
                       "statistical significance.")

    elif sec == "Confidence ranges":
        st.markdown("## A confidence range with every estimate")
        st.markdown("Instead of a single number, the system gives a range expected to contain the true weight 90% of "
                    "the time, built from the model's errors on unseen fabrics (conformal prediction). Each fabric's "
                    "range is checked using only the other fabrics.")
        cj = OUT / f"conformal_cnn_{FINAL}_gsm.json"
        cc = csv(f"conformal_cnn_{FINAL}_gsm.csv")
        if not cj.exists() or cc is None:
            todo(f"python src/conformal.py --oof cnn_{FINAL}_gsm")
        else:
            info = json.loads(cj.read_text())
            q = info["q_log"]
            c = st.columns(3, gap="medium")
            card(c[0], "Promised", f"{info['level_pct']}%", "of fabrics inside their range")
            card(c[1], "Achieved", f"{100 * info['loo_coverage']:.0f}%", "checked fabric by fabric")
            card(c[2], "For a 100 GSM estimate", f"{100 * math.exp(-q):.0f}–{100 * math.exp(q):.0f}", "GSM range")
            s = cc.sort_values("gsm").reset_index(drop=True)
            s["i"] = s.index
            err = alt.Chart(s).mark_rule(color=LIGHT, strokeWidth=5).encode(
                x=alt.X("i:O", title="Unseen fabrics, sorted by weighed GSM", axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("lo:Q", title="GSM (g/m²)"), y2="hi:Q")
            pr = alt.Chart(s).mark_circle(size=80, color=DARK).encode(x="i:O", y="pred:Q",
                                                                        tooltip=["swatch_id", "gsm", alt.Tooltip("pred:Q", format=".1f")])
            tr = alt.Chart(s).mark_point(shape="cross", size=110, color=AMBER, strokeWidth=3).encode(x="i:O", y="gsm:Q")
            chart(err + pr + tr, 380)
            st.caption("Bar = range · dot = estimate · orange cross = weighed GSM.")
            st.markdown("<div class='note'>The ranges keep their promise overall, but one range for all weights is "
                        "wide for light fabrics and too narrow for the few heavy ones.</div>", unsafe_allow_html=True)

    elif sec == "Different microscope":
        st.markdown("## Does it work on a different microscope?")
        st.markdown("A model trained without the public images is tested on them: another lab, another USB "
                    "microscope, lit from behind. Images are first rescaled to the same pixels per millimetre using "
                    "the thread spacing measured with a Fourier transform.")
        if meta is not None and FNM is not None and len(FNM):
            fn_ok = FNM[FNM.image.map(lambda r: img_path(r).exists())]
            if len(fn_ok):
                tgt = float(fn_ok.gsm.median())
                cs = meta.groupby("swatch_id").gsm.first()
                sid = (cs - tgt).abs().idxmin()
                fr = fn_ok.iloc[(fn_ok.gsm - tgt).abs().argsort().iloc[0]]
                photo_cards([(first_photo(sid), f"Our microscope · {cs[sid]:.0f} GSM", "CoE USB microscope, lit from the front",
                              "Training + testing"),
                             (img_path(fr.image), f"Public dataset · {fr.gsm:.0f} GSM",
                              f"FabricNET, another lab and microscope ({fr.weave if isinstance(fr.weave, str) else 'woven'})",
                              "Different microscope")], cols=2)
                st.write("")
        files = sorted(OUT.glob("external_fabricnet_*.csv"))
        if not files:
            todo("python src/external_test.py")
        for f in files:
            sw = pd.read_csv(f)
            mx = metrics(sw.gsm, sw.pred)
            c = st.columns(3, gap="medium")
            card(c[0], "Typical error", f"±{mx['MAE']:.1f}", f"GSM on {len(sw)} fabrics")
            card(c[1], "Relative error", f"{mx['MRE_pct']:.0f}%", "")
            card(c[2], "Within ±10 GSM", f"{mx['within_10gsm_pct']:.0f}%", "")
            hi = float(max(sw.gsm.max(), sw.pred.max()) + 15)
            line = alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]})).mark_line(color="#999", strokeDash=[5, 4], clip=True).encode(x="x", y="y")
            pts = alt.Chart(sw).mark_circle(size=110, color=MID).encode(
                x=alt.X("gsm:Q", title="Weighed GSM", scale=alt.Scale(domain=[60, hi])),
                y=alt.Y("pred:Q", title="Estimated GSM", scale=alt.Scale(domain=[60, hi])),
                tooltip=["swatch_id", "gsm", alt.Tooltip("pred:Q", format=".1f")])
            chart(line + pts, 320)
        st.markdown("<div class='note'>A model that has seen only one microscope does not transfer well to another, "
                    "which is why the final model is trained on both kinds of image with a microscope embedding.</div>",
                    unsafe_allow_html=True)

    elif sec == "What the model looks at":
        st.markdown("## What the model looks at")
        st.markdown("Signed Grad-CAM: **red** areas push the estimate up, **blue** areas push it down.")
        imgs_ = sorted((OUT / "gradcam").glob("gradcam_signed_*.png"))
        if not imgs_:
            todo("python src/gradcam.py --model models/<model>.pt")
        fin_first = sorted(imgs_, key=lambda q: q.stem != f"gradcam_signed_{FINAL}")
        for p in fin_first:
            tag_ = p.stem.replace("gradcam_signed_", "")
            st.markdown(f"<div class='step' style='padding:12px 14px 6px 14px'><div class='h'>{describe(tag_)}"
                        f"{' · final model' if tag_ == FINAL else ''}</div></div>", unsafe_allow_html=True)
            full(st.image, str(p))
            st.write("")
        st.markdown("<div class='note'>The model judges the texture of the whole frame. With thread-density "
                    "learning, its evidence in heavy fabric follows the yarn bundles more closely. Three examples "
                    "suggest, but do not prove, this.</div>", unsafe_allow_html=True)

    else:
        st.markdown("## Is the model reading the frame edges instead of the weave?")
        st.markdown("Microscope photos are slightly darker at the edges. We cover the border with a flat colour, "
                    "then an equally large central area, and see which changes the estimate more.")
        avail = sorted(OUT.glob("shortcut_check_*.csv"))
        pref = OUT / f"shortcut_check_{FINAL}.csv"
        f_sc = pref if pref.exists() else (avail[0] if avail else None)
        sc = csv(f_sc.name) if f_sc else None
        if sc is None:
            todo(f"python src/shortcut_check.py --model models/gsmnet_{FINAL}.pt")
        else:
            from scipy.stats import spearmanr, wilcoxon
            if meta is not None:
                try:
                    from shortcut_check import masks
                    from dataset import load_scaled
                    ex_sid = sc.sort_values("gsm").swatch_id.iloc[len(sc) // 2]
                    base_im = load_scaled(meta[meta.swatch_id == ex_sid].image.iloc[0])
                    arr0 = np.asarray(base_im).copy()
                    bmask, cmask = masks(*arr0.shape[:2])
                    grey = arr0.reshape(-1, 3).mean(0).astype(np.uint8)
                    a_b, a_c = arr0.copy(), arr0.copy()
                    a_b[bmask], a_c[cmask] = grey, grey
                    photo_cards([(base_im, "Full photo", "What the model normally sees", "Original"),
                                 (Image.fromarray(a_b), "Border hidden", f"{100 * bmask.mean():.0f}% of the frame covered",
                                  "Test 1"),
                                 (Image.fromarray(a_c), "Centre hidden", f"Same area ({100 * cmask.mean():.0f}%) in the middle",
                                  "Test 2")])
                    st.write("")
                except Exception:
                    pass
            _, p = wilcoxon(sc.shift_border, sc.shift_centre)
            rho, pv = spearmanr(sc.vignette, sc.gsm)
            edge_more = sc.shift_border.mean() > sc.shift_centre.mean()
            c = st.columns(3, gap="medium")
            card(c[0], "Border hidden", f"{sc.shift_border.mean():.1f}", "GSM average change")
            card(c[1], "Centre hidden", f"{sc.shift_centre.mean():.1f}", "GSM average change")
            card(c[2], "Verdict", "no difference" if p >= 0.05 else ("edges matter more" if edge_more else "centre matters more"),
                 f"p = {p:.3f}")
            long = pd.concat([sc.assign(region="Border hidden", shift=sc.shift_border),
                              sc.assign(region="Centre hidden", shift=sc.shift_centre)])
            ch = alt.Chart(long).mark_boxplot(size=70).encode(
                x=alt.X("region:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("shift:Q", title="Change in estimate (GSM)"),
                color=alt.Color("region:N", scale=alt.Scale(range=[MID, LIGHT]), legend=None))
            chart(ch, 320)
            verdict = ("hiding the edges and hiding the centre change the estimate by similar amounts, so the "
                       "model is not leaning on the edges" if p >= 0.05 else
                       ("hiding the edges changes the estimate more: a possible lighting shortcut" if edge_more else
                        "hiding the centre changes the estimate more, so the model relies on the fabric, not the edges"))
            data = (f"In the photos themselves, edge darkening does track weight (ρ = {rho:+.2f}), so future image "
                    "capture should use even lighting." if pv < 0.05 else "Edge darkening does not track weight.")
            st.markdown(f"<div class='note'>Result: {verdict}. {data}</div>", unsafe_allow_html=True)

# ================================================================== METHOD
if page == NAMES[4]:
    page_head(4)
    st.markdown("## How it works")
    flow = [("Photo", "USB microscope frames of one fabric"),
            ("Clean & calibrate", "Remove conflicting photos; match scale between microscopes"),
            ("Prepare", "Fixed-scale resize, 224×224 crops"),
            ("Model", "Pretrained ResNet-18, fine-tuned"),
            ("Estimate", "GSM + confidence range"),
            ("Explain", "Heatmap of the evidence")]
    st.markdown("<div class='flow'>" + "<div class='arr'>→</div>".join(
        f"<div class='box'><b>{a}</b>{b}</div>" for a, b in flow) + "</div>", unsafe_allow_html=True)
    if meta is not None:
        try:
            from dataset import load_scaled
            sid_m = meta.groupby("swatch_id").gsm.first().sort_values().index[len(meta.swatch_id.unique()) // 3]
            raw = Image.open(first_photo(sid_m)).convert("RGB")
            sc_im = load_scaled(meta[meta.swatch_id == sid_m].image.iloc[0]).copy()
            W_, H_ = sc_im.size
            k = C.CROP
            boxes = [(0, 0), (W_ - k, 0), (0, H_ - k), (W_ - k, H_ - k), ((W_ - k) // 2, (H_ - k) // 2)]
            ov = sc_im.copy()
            d = ImageDraw.Draw(ov)
            for i, (x, y) in enumerate(boxes):
                d.rectangle([x + 2, y + 2, x + k - 3, y + k - 3], outline=(255, 255, 255) if i < 4 else (255, 196, 61), width=3)
            crop = sc_im.crop((boxes[-1][0], boxes[-1][1], boxes[-1][0] + k, boxes[-1][1] + k))
            aug = ImageEnhance.Brightness(ImageOps.mirror(crop.rotate(90))).enhance(1.15)
            st.markdown("### From photo to model input")
            photo_cards([(raw, "1 · Microscope photo", f"{raw.width}×{raw.height} pixels, as captured", "Input"),
                         (ov, "2 · Fixed scale + 5 crops", f"Resized to {W_}×{H_} so 1 mm is the same size in every photo; "
                          f"5 crops of {k}×{k} (each also mirrored = 10 views)", "Test time"),
                         (aug, "3 · Training augmentation", "Random crop, flip, 90° rotation and brightness change",
                          "Training")])
            st.write("")
        except Exception:
            pass
    args = {}
    mj = OUT / f"metrics_cnn_{FINAL}_gsm.json"
    if FINAL and mj.exists():
        args = json.loads(mj.read_text()).get("args", {})
    details = [
        ("Data preparation", "Fabric ID and weight read from folder names; photos filed under two different weights "
         "removed; test groups fixed once, before any training, keeping fabrics of the same weight together."),
        ("Scale calibration", "Thread spacing measured with a 2-D Fourier transform, so images from different "
         "microscopes are resized to the same pixels per millimetre."),
        ("Model", f"ImageNet-pretrained ResNet-18; layers up to {args.get('freeze_upto', C.FREEZE_UPTO)} frozen, later "
         "layers fine-tuned; direct (linear) GSM output" + ("; microscope embedding" if args.get("source_emb") else "")
         + ("; second output for thread density" if args.get("multitask") else "") + "."),
        ("Training", f"AdamW, {'Huber' if args.get('loss') == 'huber' else 'MSE'} loss on "
         f"{'log(GSM)' if args.get('target') == 'log' else 'GSM'}, "
         + (f"{C.EPOCHS} epochs on the first 37 fabrics, then {args.get('epochs')} more epochs on all 64; "
            if PROTOCOL else f"{args.get('epochs', C.EPOCHS)} epochs; ")
         + "random crops, flips, rotations and brightness changes; every fabric weighted equally."),
        ("Estimate", "10 views per photo averaged over all photos of a fabric; 90% conformal range; signed Grad-CAM."),
        ("Evaluation", ("Original 37 fabrics: 5-fold cross-validation by fabric; 27 new fabrics: 5 rounds, each "
                        "holding one group of new fabrics out of training. " if PROTOCOL else
                        "5-fold cross-validation by fabric. ") + "Baselines; paired significance tests; leakage study; "
         "different-microscope test; edge-shortcut check."),
    ]
    cols = st.columns(2, gap="large")
    for i, (h, d) in enumerate(details):
        cols[i % 2].markdown(f"<div class='step' style='margin-bottom:14px'><div class='h'>{h}</div>"
                             f"<div style='font-size:.9rem;line-height:1.5'>{d}</div></div>", unsafe_allow_html=True)
    st.markdown("### Problems addressed")
    html_table(pd.DataFrame([
        ("Accuracy never tested on unseen fabric", "Honest testing by fabric; leakage study"),
        ("Categories were weight bands chosen by the user", "One model, photo only"),
        ("Output squashed and clamped to a band", "Direct linear output"),
        ("Duplicate and conflicting photos", "Cleaning and per-fabric averaging"),
        ("No confidence or explanation", "Conformal ranges; Grad-CAM"),
        ("One small dataset, one microscope", "Extra public data, scale calibration, thread-density learning"),
        ("Improvement claimed without proof", "Baselines and significance tests"),
    ], columns=["Problem in the earlier approach", "What we did"]))

# ================================================================== DATA
if page == NAMES[5]:
    page_head(5)
    st.markdown("## The dataset")
    fpath = C.ROOT / "data" / "fabricnet_meta.csv"
    fnm = pd.read_csv(fpath) if fpath.exists() else None
    if meta is None:
        todo("python src/prepare_data.py")
    else:
        parts = [meta[["swatch_id", "gsm", "image"]]]
        if fnm is not None:
            parts.append(fnm[["swatch_id", "gsm", "image"]])
        alld = pd.concat(parts, ignore_index=True)
        fab = alld.groupby("swatch_id").gsm.first()
        c = st.columns(3, gap="medium")
        card(c[0], "Microscope images", f"{len(alld)}", "each labelled with its weighed GSM")
        card(c[1], "Fabrics", f"{fab.size}", "several photos of each")
        card(c[2], "Weight range", f"{fab.min():.0f}–{fab.max():.0f}", "GSM (g/m²)")
        st.write("")
        dist = pd.DataFrame({"GSM": fab.values, "band": [band_name(g) for g in fab.values]})
        ch = alt.Chart(dist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("GSM:Q", bin=alt.Bin(step=20), title="Fabric weight (GSM)"),
            y=alt.Y("count():Q", title="Number of fabrics", stack=True),
            color=alt.Color("band:N", scale=alt.Scale(domain=["Light", "Medium", "Heavy"], range=[LIGHT, MID, DARK]),
                            title=None, legend=alt.Legend(orient="top")),
            tooltip=["band", alt.Tooltip("count():Q", title="fabrics")])
        chart(ch, 300)
        st.caption("Most fabrics are light to medium; heavy fabrics are rare, which is why they are the hardest to estimate.")
        st.markdown("### Example microscope photos, light to heavy")
        sw = meta.groupby("swatch_id").gsm.first().sort_values()
        idx = sorted(set(int(round(i)) for i in np.linspace(0, len(sw) - 1, 8)))
        photo_cards([(first_photo(sw.index[i]), f"{sw.iloc[i]:.0f} GSM", f"Fabric {sw.index[i]}",
                      band_name(sw.iloc[i])) for i in idx], cols=4)
        if fnm is not None:
            fn_ok = fnm[fnm.image.map(lambda r: img_path(r).exists())]
            if len(fn_ok):
                fsw = fn_ok.groupby("swatch_id").agg(gsm=("gsm", "first"), image=("image", "first")).sort_values("gsm")
                pick = sorted(set(int(round(i)) for i in np.linspace(0, len(fsw) - 1, 4)))
                st.write("")
                photo_cards([(img_path(fsw.image.iloc[i]), f"{fsw.gsm.iloc[i]:.0f} GSM", "Public dataset, second microscope",
                              band_name(fsw.gsm.iloc[i])) for i in pick], cols=4)
        if fnm is not None:
            st.caption("Includes images from the public FabricNET dataset (Seçkin et al., Sustainability, 2023; "
                       "CC BY-NC-SA 4.0). Accuracy is reported on held-out fabrics photographed at the centre.")

# ================================================================== ESTIMATOR (last)
if page == NAMES[6]:
    page_head(6)
    ckpts = sorted((C.ROOT / "models").glob("gsmnet_*.pt"))
    if not ckpts:
        st.error("No trained model in models/. Run `python src/train_final.py` first.")
    else:
        names = [p.stem.replace("gsmnet_", "") for p in ckpts]
        default = names.index(FINAL) if FINAL in names else 0
        left, right = st.columns([1, 1.35], gap="large")
        with left:
            st.markdown("## Try it")
            mi = st.selectbox("Model", range(len(ckpts)), index=default,
                              format_func=lambda i: describe(names[i]) + ("  (final)" if names[i] == FINAL else ""))
            ckpt, tag = ckpts[mi], names[mi]
            src = st.radio("Photos", ["Live microscope camera", "Example fabric from the dataset",
                                      "Upload microscope photos"])
            imgs, true_gsm, sid = [], None, None
            cscale = getattr(C, "COLLECTION_SCALE", {"junior": C.SCALE})
            img_scale = cscale.get("junior", C.SCALE)
            if src.startswith("Live"):
                st.caption("Choose the front or back camera, or connect a USB microscope. Start the camera and allow "
                           "access; connected devices appear in the list after permission is granted. "
                           "Capture 3-5 spots of the SAME fabric; the estimate is their average.")
                shots = st.session_state.setdefault("live_shots", [])
                snap = camera_input(key="live_microscope_camera", default=None)
                if snap is not None:
                    key = snap["id"]
                    if key not in st.session_state.setdefault("live_keys", set()):
                        st.session_state["live_keys"].add(key)
                        im = Image.open(io.BytesIO(base64.b64decode(snap["data"].split(",", 1)[1]))).convert("RGB")
                        if im.width != 640:            # the model expects the microscope's 640x480 frame scale
                            im = im.resize((640, round(im.height * 640 / im.width)), Image.BILINEAR)
                        shots.append(im)
                c_a, c_b = st.columns(2)
                c_a.markdown(f"**{len(shots)} photo(s) captured**")
                if c_b.button("Start a new fabric"):
                    st.session_state["live_shots"] = []
                    shots = []
                imgs = list(shots)
                w = st.number_input("Weighed GSM, if known (optional)", min_value=0, max_value=1000, value=0, step=1)
                true_gsm = int(w) if w else None
                if len(set(cscale.values())) > 1:
                    img_scale = cscale.get("new_data", C.SCALE)
            elif src.startswith("Upload"):
                files = st.file_uploader("Photos of ONE fabric (jpg/png)", type=["jpg", "jpeg", "png", "bmp"],
                                         accept_multiple_files=True)
                imgs = [Image.open(f).convert("RGB") for f in files or []]
                if len(set(cscale.values())) > 1:
                    setup = st.radio("Microscope setup used", ["New setup (3.5 cm from the cloth)", "Original setup"])
                    img_scale = cscale.get("new_data", C.SCALE) if setup.startswith("New") else cscale.get("junior", C.SCALE)
            elif meta is not None:
                sws = meta.groupby("swatch_id").gsm.first().sort_values()
                sid = st.selectbox("Fabric", list(sws.index), format_func=lambda s: f"{s}  (weighed: {sws[s]} GSM)")
                true_gsm = int(sws[sid])
                imgs = [Image.open(C.ROOT / p).convert("RGB") for p in meta[meta.swatch_id == sid].image]
                if "collection" in meta:
                    img_scale = cscale.get(meta[meta.swatch_id == sid].collection.iloc[0], C.SCALE)
            show_cam = st.checkbox("Show heatmap for the first photo", value=True)
        with right:
            if not imgs:
                st.markdown("<div class='note'>Pick an example fabric or upload photos to get an estimate.</div>",
                            unsafe_allow_html=True)
            else:
                model, ck, dev = get_model(str(ckpt))
                r_ = img_scale / ck["scale"]          # bring this microscope to the model's pixels-per-mm
                imgs_in = imgs if abs(r_ - 1) < 1e-6 else [
                    im.resize((round(im.width * r_), round(im.height * r_)), Image.BILINEAR) for im in imgs]
                with st.spinner("Estimating..."):
                    preds = [predict_image(model, ck, im, dev) for im in imgs_in]
                est = float(np.mean(preds))
                conf = load_interval(ckpt)
                rng_txt = ""
                if conf:
                    lo, hi = interval(est, conf)
                    rng_txt = f"{conf['level_pct']}% range: <b>{lo:.0f} – {hi:.0f} GSM</b>"
                spread = f"{len(preds)} photos, spread ±{np.std(preds):.1f} GSM" if len(preds) > 1 else "1 photo"
                truth = f"<br>Weighed: <b>{true_gsm} GSM</b>" if true_gsm else ""
                st.markdown(f"<div class='result'><div class='k' style='color:#5b4a8f;font-size:.8rem;letter-spacing:.08em'>ESTIMATED GSM</div>"
                            f"<div class='big'>{est:.1f}<small>GSM</small></div><div style='margin-top:10px;font-size:1rem'>{rng_txt}</div>"
                            f"<div style='color:#555;margin-top:6px;font-size:.9rem'>{spread}{truth}</div></div>",
                            unsafe_allow_html=True)
                if sid is not None:
                    oof = csv(f"oof_cnn_{tag}_gsm.csv")
                    held = oof[oof.swatch_id == sid] if oof is not None else None
                    msg = "This fabric was used to train the model, so this estimate demonstrates the system, not its accuracy."
                    if held is not None and len(held):
                        msg += (f" When this fabric was <b>kept unseen</b> during testing, the same setup estimated "
                                f"<b>{held.pred.iloc[0]:.1f} GSM</b> (off by {held.pred.iloc[0] - true_gsm:+.1f}).")
                    st.write("")
                    st.markdown(f"<div class='warn'>{msg}</div>", unsafe_allow_html=True)
                if conf:
                    pts = pd.DataFrame({"x": [lo, hi], "y": ["range"] * 2})
                    base = alt.Chart(pts).mark_line(strokeWidth=14, color=LIGHT, strokeCap="round").encode(
                        x=alt.X("x:Q", title="GSM (g/m²)", scale=alt.Scale(domain=[0, max(400, hi + 20)])),
                        y=alt.Y("y:N", axis=None))
                    mk = [{"x": est, "what": "estimate"}] + ([{"x": true_gsm, "what": "weighed"}] if true_gsm else [])
                    marks = alt.Chart(pd.DataFrame(mk)).mark_point(size=260, filled=True).encode(
                        x="x:Q", y=alt.value(14),
                        color=alt.Color("what:N", scale=alt.Scale(domain=["estimate", "weighed"], range=[DARK, AMBER]), title=None),
                        shape=alt.Shape("what:N", scale=alt.Scale(domain=["estimate", "weighed"], range=["circle", "diamond"]), title=None))
                    chart(base + marks, 110)
                if show_cam:
                    from gradcam import cam_for
                    arr, cam, _ = cam_for(model, ck, imgs_in[0], dev)
                    c1, c2 = st.columns(2)
                    c1.image(arr, caption="First photo")
                    c2.image(cam_overlay(arr, cam), caption="Red pushes the estimate up, blue pushes it down")
                st.caption("Estimate per photo")
                cols = st.columns(5)
                for i, (im, p) in enumerate(zip(imgs, preds)):
                    cols[i % len(cols)].image(im, caption=f"{p:.1f} GSM")

st.markdown(f"<div class='foot'><span>{ORG}</span><span>All accuracy figures are measured on fabrics held out from training</span></div>",
            unsafe_allow_html=True)
