"""Optional demo UI. No fabric-type dropdown: one unified model handles every fabric.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as C
from predict import interval, load_interval, load_model, predict_image
from train_cv import device

st.set_page_config(page_title="Fabric GSM Estimator", layout="centered")
st.title("Non-destructive fabric GSM estimation")
st.caption("Upload 1 or more microscope frames of the SAME swatch. Frames are averaged.")

ckpts = sorted((C.ROOT / "models").glob("gsmnet_*.pt"))
if not ckpts:
    st.error("No model in models/. Run `python src/train_final.py` first.")
    st.stop()
ckpt = st.selectbox("Model", ckpts, format_func=lambda p: p.stem.replace("gsmnet_", ""))


@st.cache_resource
def get_model(path):
    dev = device()
    model, ck = load_model(path, dev)
    return model, ck, dev


files = st.file_uploader("Microscope frames", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
if files:
    model, ck, dev = get_model(ckpt)
    imgs = [Image.open(f) for f in files]
    preds = [predict_image(model, ck, im, dev) for im in imgs]
    est = float(np.mean(preds))
    conf = load_interval(ckpt)
    rng = f"{conf['level_pct']}% range: {interval(est, conf)[0]:.0f}-{interval(est, conf)[1]:.0f} GSM" if conf else None
    st.metric("Estimated GSM", f"{est:.1f}", delta=rng, delta_color="off",
              help="Mean over frames. Range from conformal prediction on cross-validation errors.")
    if len(preds) > 1:
        st.write(f"Frame spread: ±{np.std(preds):.1f} GSM over {len(preds)} frames")
    st.image(imgs, caption=[f"{p:.1f} GSM" for p in preds], width=200)
