"""Project site + live GSM estimator.

Every number on this site is computed from the files in outputs/ (the out-of-fold predictions the
scripts produced), so the site always matches the actual runs. Pages whose files are missing say which
script to run.

Run:  streamlit run app.py
"""
import json
import math
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as C
from common import COVERED_MAX, metrics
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
html {{font-size: 16px;}}
.stMarkdown p, .stMarkdown li {{font-size: 1rem; line-height: 1.6;}}
.hero h1 {{font-size: 1.9rem !important; font-weight: 800 !important;}}
.stMarkdown h2, .stMarkdown h2 * {{font-size: 1.45rem !important; color: {DARK} !important; font-weight: 750 !important;}}
.stMarkdown h3, .stMarkdown h3 * {{font-size: 1.15rem !important; color: {DARK} !important; font-weight: 700 !important;}}
.block-container {{padding-top: 2.2rem; max-width: 1200px;}}
[data-testid="stToolbar"], [data-testid="stDeployButton"], #MainMenu {{visibility: hidden;}}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="collapsedControl"] * {{
        visibility: visible !important;}}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button, [data-testid="collapsedControl"] button {{
        background:{MID} !important; color:#fff !important; border-radius:10px !important;
        box-shadow:0 4px 12px rgba(61,44,119,.3);}}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *, [data-testid="collapsedControl"] button * {{
        color:#fff !important;}}
.hero {{background: radial-gradient(circle at 85% 20%, #8a6fd1 0%, {MID} 35%, {DARK} 100%); color:#fff;
        border-radius: 18px; padding: 24px 30px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(61,44,119,.25);}}
.hero h1 {{color:#fff; font-size: 1.9rem; margin: 0 0 8px 0; line-height: 1.15;}}
.hero p {{color:#ece6fb; margin: 0; font-size: 1.02rem;}}
.hero .org {{color:#cfc4ef; font-size: .88rem; margin-top: 10px;}}
.card {{background:{PALE}; border:1px solid #ddd3ee; border-radius:16px; padding:14px 16px; height:100%;
        border-top: 4px solid {MID};}}
.card .k {{color:#5b4a8f; font-size:.75rem; text-transform:uppercase; letter-spacing:.05em; font-weight:600;}}
.card .v {{color:{DARK}; font-size:1.7rem; font-weight:800; line-height:1.15; margin:4px 0;}}
.card .s {{color:#4a4560; font-size:.88rem; line-height:1.45;}}
.grade {{border-radius:14px; padding:16px 18px; color:#fff; height:100%;}}
.grade .t {{font-size:.75rem; opacity:.9; text-transform:uppercase; letter-spacing:.05em;}}
.grade .g {{font-size:1.35rem; font-weight:800; margin:6px 0 8px 0;}}
.grade .d {{font-size:.9rem; line-height:1.5;}}
.big-sentence {{font-size:1.18rem; line-height:1.5; color:#1f1a33; background:{PALE}; border-radius:18px;
        padding:18px 22px; border-left:6px solid {MID};}}
.big-sentence b {{color:{DARK};}}
.note {{background:#fbf8ff; border-left:5px solid {MID}; padding:12px 16px; border-radius:8px; font-size:.93rem; line-height:1.55;}}
.warn {{background:#fff7ec; border-left:5px solid {AMBER}; padding:12px 16px; border-radius:8px; font-size:.93rem; line-height:1.55;}}
.result {{background:#fff; border:3px solid {MID}; border-radius:20px; padding:24px 28px;}}
.result .big {{font-size:2.7rem; font-weight:800; color:{DARK}; line-height:1;}}
.dots {{display:flex; flex-wrap:wrap; gap:9px; margin:8px 0 6px 0;}}
.dot {{width:22px; height:22px; border-radius:50%;}}
.legend span {{display:inline-flex; align-items:center; margin-right:20px; font-size:.88rem;}}
.legend i {{width:12px; height:12px; border-radius:50%; display:inline-block; margin-right:7px;}}
.step {{background:#fff; border:2px solid #ddd3ee; border-radius:16px; padding:16px 18px; height:100%;}}
.step .n {{display:inline-block; background:{MID}; color:#fff; border-radius:50%; width:28px; height:28px;
          text-align:center; line-height:28px; font-size:.85rem; font-weight:700; margin-bottom:8px;}}
.step .h {{font-weight:700; color:{DARK}; font-size:1rem; margin-bottom:4px;}}
.step .old {{color:#8a3b3b; font-size:.88rem;}}
.step .new {{color:#22613f; font-size:.88rem; margin-top:4px;}}
.flow {{display:flex; align-items:stretch; gap:0; flex-wrap:wrap; margin: 6px 0 14px 0;}}
.flow .box {{flex:1; min-width:150px; background:{PALE}; border:2px solid {MID}; border-radius:14px; padding:12px 14px;}}
.flow .box b {{color:{DARK}; display:block; margin-bottom:4px;}}
.flow .arr {{align-self:center; color:{MID}; font-size:2rem; padding:0 6px;}}
table.nice {{border-collapse:collapse; width:100%; font-size:.9rem;}}
table.nice th {{background:{DARK}; color:#fff; padding:9px 11px; font-weight:600; text-align:left;}}
table.nice td {{padding:8px 11px; border-bottom:1px solid #e6e0f2;}}
table.nice tr:nth-child(even) td {{background:#faf8fd;}}
table.nice tr.hl td {{background:#e9e2f7; font-weight:700;}}
.foot {{color:#777; font-size:.82rem; border-top:1px solid #e5def2; margin-top:32px; padding-top:14px;}}
[data-testid="stCaptionContainer"] p {{font-size:.85rem !important;}}
/* ---- page header */
.phead {{display:flex; align-items:center; gap:16px; padding:18px 22px; margin:0 0 18px 0; border-radius:16px;
        background:linear-gradient(100deg, {PALE} 0%, #ffffff 85%); border:1px solid #e3daf3;}}
.phead .ic {{flex:0 0 52px; height:52px; border-radius:14px; background:linear-gradient(135deg,{MID},{DARK});
        color:#fff; display:flex; align-items:center; justify-content:center; font-size:1.5rem;
        box-shadow:0 6px 16px rgba(61,44,119,.25);}}
.phead .ey {{font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:{MID}; font-weight:700;}}
.phead .ti {{font-size:1.65rem; font-weight:800; color:{DARK}; line-height:1.2; margin:2px 0;}}
.phead .de {{font-size:.95rem; color:#555069;}}
/* ---- sidebar */
[data-testid="stSidebar"] {{background:linear-gradient(180deg, {DARK} 0%, #2a1f55 100%);}}
[data-testid="stSidebar"] * {{color:#ece6fb;}}
[data-testid="stSidebar"] .sb-title {{font-size:1.15rem; font-weight:800; color:#fff; line-height:1.3;}}
[data-testid="stSidebar"] .sb-org {{font-size:.78rem; color:#bfb2e6; margin:4px 0 14px 0;}}
[data-testid="stSidebar"] .sb-h {{font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:#a99bd8;
        font-weight:700; margin:16px 0 6px 0;}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:2px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; box-sizing:border-box; border-left:3px solid transparent; padding:9px 12px; border-radius:10px; margin:0;
        cursor:pointer; transition:background .15s;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid]) {{display:none !important;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:.95rem; font-weight:500;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:rgba(255,255,255,.08);}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:#fff; border-left-color:#b9acdf; box-shadow:0 4px 12px rgba(0,0,0,.18);}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{color:{DARK} !important; font-weight:700;}}
[data-testid="stSidebar"] .kv {{display:flex; justify-content:space-between; align-items:baseline; padding:7px 0;
        border-bottom:1px solid rgba(255,255,255,.1); font-size:.85rem;}}
[data-testid="stSidebar"] .kv b {{color:#fff; font-size:1rem;}}
[data-testid="stSidebar"] .sb-note {{font-size:.78rem; color:#bfb2e6; line-height:1.5; margin-top:10px;}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def full(fn, *a, **k):
    try:
        return fn(*a, width="stretch", **k)
    except TypeError:
        return fn(*a, use_container_width=True, **k)


def chart(c, height):
    full(st.altair_chart, c.properties(height=height).configure_axis(labelFontSize=12, titleFontSize=13, titleFontWeight=600)
         .configure_legend(labelFontSize=12, titleFontSize=12).configure_view(strokeWidth=0))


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
FIN = pd.read_csv(OUT / f"oof_cnn_{FINAL}_gsm.csv") if FINAL else None
meta = pd.read_csv(C.META_CSV) if C.META_CSV.exists() else None
if meta is not None:
    meta = meta[meta.keep]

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
    st.markdown(f"<div class='sb-title'>Fabric GSM Estimation</div><div class='sb-org'>{ORG}</div>"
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
    st.markdown(f'<div class="hero"><h1>{TITLE}</h1><p>{SUBTITLE}</p><div class="org">{ORG}</div></div>', unsafe_allow_html=True)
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
        fin = EX[EX.tag == f"cnn_{FINAL}"].iloc[0]
        st.markdown("## Final model on unseen fabrics")
        st.markdown(f"<div class='note'><b>{describe(FINAL)}</b>, chosen by a rule fixed before the experiments: "
                    "the lowest typical error on held-out fabrics. Every number here comes from fabrics the model "
                    "never saw during training (5-fold cross-validation, fabrics with the same GSM kept together)."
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
            extra.append({"Method": f"{describe(FINAL)}, kept inside the correct weight band", "tag": "ours_band",
                          **row_metrics(with_band(FIN))})
        tab = pd.concat([tab, pd.DataFrame(extra)], ignore_index=True).sort_values("MAE (GSM)")
        html_table(tab,
                   {k: "{:.1f}" for k in ["MAE (GSM)", "MRE %", "Light MAE", "Medium MAE", "Heavy MAE"]}
                   | {"R²": "{:.2f}", "Within ±10 GSM %": "{:.0f}"},
                   highlight=lambda r: r["tag"] == f"cnn_{FINAL}", hide=("tag",))
        st.caption("Highlighted row = final model (photo only). Rows mentioning the weight band use the correct band "
                   "as extra input, so compare them with each other, not with photo-only methods.")

        cl, cr = st.columns(2, gap="large")
        with cl:
            st.markdown("### Error by fabric weight")
            pick = [t for t in ["pred_rf", "cnn_resnet18", f"cnn_{FINAL}"] if t in set(EX.tag)]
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
            line = alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]})).mark_line(color="#999", strokeDash=[5, 4]).encode(x="x", y="y")
            band = alt.Chart(pd.DataFrame({"x": [0, hi], "lo": [-10, hi - 10], "hi": [10, hi + 10]})).mark_area(
                opacity=.15, color=MID).encode(x="x", y="lo", y2="hi")
            pts = alt.Chart(sw).mark_circle(size=120).encode(
                x=alt.X("gsm:Q", title="Weighed GSM", scale=alt.Scale(domain=[60, hi])),
                y=alt.Y("pred:Q", title="Estimated GSM (unseen)", scale=alt.Scale(domain=[60, hi])),
                color=alt.Color("band:N", scale=alt.Scale(domain=["Light", "Medium", "Heavy"], range=[MID, "#2f8f83", AMBER]),
                                title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["swatch_id", "gsm", alt.Tooltip("pred:Q", format=".1f")])
            chart(band + line + pts, 360)
            st.caption("Shaded band = within ±10 GSM; dashed line = perfect estimate.")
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
            st.caption("With 37 test fabrics, small differences rarely reach statistical significance.")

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
            line = alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]})).mark_line(color="#999", strokeDash=[5, 4]).encode(x="x", y="y")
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
        cols = st.columns(max(1, min(2, len(imgs_))), gap="large")
        for i, p in enumerate(imgs_):
            cols[i % len(cols)].image(str(p), caption=describe(p.stem.replace("gradcam_signed_", "")))
        st.markdown("<div class='note'>The model judges the texture of the whole frame. With thread-density "
                    "learning, its evidence in heavy fabric follows the yarn bundles more closely. Three examples "
                    "suggest, but do not prove, this.</div>", unsafe_allow_html=True)

    else:
        st.markdown("## Is the model reading the frame edges instead of the weave?")
        st.markdown("Microscope photos are slightly darker at the edges. We hide the border, then an equally large "
                    "central area, and see which changes the estimate more.")
        avail = sorted(OUT.glob("shortcut_check_*.csv"))
        pref = OUT / f"shortcut_check_{FINAL}.csv"
        f_sc = pref if pref.exists() else (avail[0] if avail else None)
        sc = csv(f_sc.name) if f_sc else None
        if sc is None:
            todo(f"python src/shortcut_check.py --model models/gsmnet_{FINAL}.pt")
        else:
            from scipy.stats import spearmanr, wilcoxon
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
         f"{'log(GSM)' if args.get('target') == 'log' else 'GSM'}, {args.get('epochs', C.EPOCHS)} epochs; random "
         "crops, flips, rotations and brightness changes; every fabric weighted equally."),
        ("Estimate", "10 views per photo averaged over all photos of a fabric; 90% conformal range; signed Grad-CAM."),
        ("Evaluation", "5-fold cross-validation by fabric; baselines; paired significance tests; leakage study; "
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
        dist = pd.DataFrame({"GSM": fab.values})
        ch = alt.Chart(dist).mark_bar(color=MID, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("GSM:Q", bin=alt.Bin(step=20), title="Fabric weight (GSM)"),
            y=alt.Y("count():Q", title="Number of fabrics"))
        chart(ch, 320)
        st.caption("Most fabrics are light to medium; heavy fabrics are rare, which is why they are the hardest to estimate.")
        st.markdown("### Example microscope photos")
        sw = meta.groupby("swatch_id").gsm.first().sort_values()
        picks = [sw.index[0], sw.index[len(sw) // 2], sw.index[-1]]
        cols = st.columns(3, gap="medium")
        for col_, s in zip(cols, picks):
            col_.image(str(C.ROOT / meta[meta.swatch_id == s].image.iloc[0]), caption=f"{sw[s]} GSM ({band_name(sw[s]).lower()})")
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
            src = st.radio("Photos", ["Example fabric from the dataset", "Upload microscope photos"])
            imgs, true_gsm, sid = [], None, None
            if src.startswith("Upload"):
                files = st.file_uploader("Photos of ONE fabric (jpg/png)", type=["jpg", "jpeg", "png", "bmp"],
                                         accept_multiple_files=True)
                imgs = [Image.open(f).convert("RGB") for f in files or []]
            elif meta is not None:
                sws = meta.groupby("swatch_id").gsm.first().sort_values()
                sid = st.selectbox("Fabric", list(sws.index), format_func=lambda s: f"{s}  (weighed: {sws[s]} GSM)")
                true_gsm = int(sws[sid])
                imgs = [Image.open(C.ROOT / p).convert("RGB") for p in meta[meta.swatch_id == sid].image]
            show_cam = st.checkbox("Show heatmap for the first photo", value=True)
        with right:
            if not imgs:
                st.markdown("<div class='note'>Pick an example fabric or upload photos to get an estimate.</div>",
                            unsafe_allow_html=True)
            else:
                model, ck, dev = get_model(str(ckpt))
                with st.spinner("Estimating..."):
                    preds = [predict_image(model, ck, im, dev) for im in imgs]
                est = float(np.mean(preds))
                conf = load_interval(ckpt)
                rng_txt = ""
                if conf:
                    lo, hi = interval(est, conf)
                    rng_txt = f"{conf['level_pct']}% range: <b>{lo:.0f} – {hi:.0f} GSM</b>"
                spread = f"{len(preds)} photos, spread ±{np.std(preds):.1f} GSM" if len(preds) > 1 else "1 photo"
                truth = f"<br>Weighed: <b>{true_gsm} GSM</b>" if true_gsm else ""
                st.markdown(f"<div class='result'><div class='k' style='color:#5b4a8f;font-size:.8rem;letter-spacing:.08em'>ESTIMATED GSM</div>"
                            f"<div class='big'>{est:.1f}</div><div style='margin-top:10px;font-size:1rem'>{rng_txt}</div>"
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
                    arr, cam, _ = cam_for(model, ck, imgs[0], dev)
                    c1, c2 = st.columns(2)
                    c1.image(arr, caption="First photo")
                    c2.image(cam_overlay(arr, cam), caption="Red pushes the estimate up, blue pushes it down")
                st.caption("Estimate per photo")
                cols = st.columns(min(5, len(imgs)))
                for i, (im, p) in enumerate(zip(imgs, preds)):
                    cols[i % len(cols)].image(im, caption=f"{p:.1f} GSM")

st.markdown(f"<div class='foot'>{ORG}</div>", unsafe_allow_html=True)
