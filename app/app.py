"""
PadiScan AI — Rice Leaf Disease Diagnosis (competition edition)
FYP: Rice Leaf Disease Classification Using CNN (RiceLeafDisease-BD5, 5 classes)
Universiti Sains Malaysia

Run from the repo root:  streamlit run app/app.py
"""

import os
# Must be set BEFORE numpy/tensorflow are imported (fixes OpenBLAS memory crash on Windows)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import base64
import gc
import hashlib
import io
import json
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from PIL import Image, ImageOps

# =====================================================================
# CONFIG
# =====================================================================
APP_NAME = "PadiScan AI"
ROOT = Path(__file__).resolve().parent.parent   # repo root, so paths work from any terminal folder
MODEL_PATH = str(ROOT / "models" / "bd5_effb0_300_best.keras")
CLASS_NAMES_PATH = "model/class_names.json"      # optional
IMG_SIZE = 300
LOW_CONF_THRESHOLD = 0.60
CLOSE_CALL_MARGIN = 0.35

# Your final leakage-safe results (None = shows "—")
TEST_ACCURACY = 0.9379    # held-out test, 483 images
MACRO_F1 = 0.9347
CV_MEAN_ACC = 0.9294      # 5-fold group CV
N_TRAIN_IMAGES = 2167
CONFUSION_MATRIX_IMG = str(ROOT / "results" / "models" / "confusion_matrix.png")

DEFAULT_CLASS_NAMES = ["Blast", "Narrow Brown Spot", "Normal Leaf", "Sheath Blight", "Tungro"]

# --- "Not a rice leaf" guard -------------------------------------------
# Built once by tools/build_ood_reference.py (class centroids of the model's own features).
OOD_REFERENCE = str(ROOT / "models" / "ood_reference.npz")
MIN_PLANT_RATIO = 0.008      # leaf-coloured pixel share below this -> not a leaf (all but 1 of 3,150 BD5 images pass)

# --- Ask PadiScan (LLM assistant via Groq) -------------------------------
# Key comes from .streamlit/secrets.toml (GROQ_API_KEY = "...") or the GROQ_API_KEY env var.
# Models are tried in order; change them if Groq retires one (console.groq.com/docs/models).
GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# --- Sample gallery & lesion scan ---------------------------------------
SAMPLES_DIR = ROOT / "app" / "samples"          # one held-out test image per class
SCAN_MIN_SIDE = 500           # photos smaller than this are already "close-ups" -> no tile scan
SCAN_MAX_TILES = 16
MAX_SIDE = 1600               # uploads are downsized to this (lesion scan still sees fine detail)

DISEASE_INFO = {
    "Blast": {"icon": "🔥", "color": "#ff5d6c", "type": "Fungal", "severity": 3,
              "pathogen": "Magnaporthe oryzae",
              "symptoms": "Spindle/diamond lesions with grey centres and brown borders that can merge and kill the leaf.",
              "action": ["Apply recommended fungicide (e.g. tricyclazole) early",
                         "Cut back excess nitrogen fertiliser",
                         "Switch to resistant varieties next season"]},
    "Narrow Brown Spot": {"icon": "🟫", "color": "#d6a26a", "type": "Fungal", "severity": 1,
              "pathogen": "Cercospora janseana",
              "symptoms": "Short, narrow, linear brown lesions running parallel to the leaf veins.",
              "action": ["Balance fertiliser, especially potassium",
                         "Use fungicide only if severe near heading",
                         "Plant resistant varieties"]},
    "Normal Leaf": {"icon": "🌿", "color": "#3ef08a", "type": "Healthy", "severity": 0,
              "pathogen": "None detected",
              "symptoms": "Uniform green colour with no visible lesions or discolouration.",
              "action": ["No treatment needed",
                         "Keep monitoring the field weekly",
                         "Maintain good water & nutrient management"]},
    "Sheath Blight": {"icon": "🍂", "color": "#ffd23f", "type": "Fungal", "severity": 2,
              "pathogen": "Rhizoctonia solani",
              "symptoms": "Oval greenish-grey water-soaked lesions on sheath and leaf, spreading upward in dense canopies.",
              "action": ["Reduce plant density and excess nitrogen",
                         "Drain the field periodically",
                         "Apply validamycin / hexaconazole as recommended"]},
    "Tungro": {"icon": "🦠", "color": "#ff9f43", "type": "Viral", "severity": 3,
              "pathogen": "Rice tungro viruses · vector: green leafhopper",
              "symptoms": "Yellow-orange discolouration from the leaf tip, stunted plants, fewer tillers.",
              "action": ["Remove and destroy infected plants",
                         "Control green leafhopper population",
                         "Synchronous planting & resistant varieties"]},
}
SEVERITY = {0: ("NONE", "#3ef08a"), 1: ("LOW", "#a3e635"), 2: ("MODERATE", "#ffd23f"), 3: ("HIGH", "#ff5d6c")}

# =====================================================================
# Page + global theme
# =====================================================================
st.set_page_config(page_title=f"{APP_NAME}", page_icon="🌾", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}
.stApp {
  background: #050807;
  background-image:
    radial-gradient(800px 500px at 0% 0%, rgba(62,240,138,.13), transparent 60%),
    radial-gradient(700px 500px at 100% 10%, rgba(0,212,255,.10), transparent 60%),
    radial-gradient(900px 600px at 50% 120%, rgba(62,240,138,.08), transparent 60%);
  color: #e6f2ea;
}
.stApp:before {
  content:""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
  background-size: 44px 44px;
  mask-image: radial-gradient(ellipse at center, black 30%, transparent 80%);
}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1rem; max-width: 1320px;}
[data-testid="stSidebar"] {background: rgba(8,14,11,.92); border-right: 1px solid rgba(62,240,138,.12);}
[data-testid="stSidebar"] [role="radiogroup"] label {
  background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.06);
  border-radius: 12px; padding: .55rem .8rem; margin: .25rem 0; width: 100%;
  transition: all .2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {border-color: rgba(62,240,138,.5); transform: translateX(3px);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(62,240,138,.18), rgba(0,212,255,.08));
  border-color: rgba(62,240,138,.55); box-shadow: 0 0 20px -6px rgba(62,240,138,.6);
}
[data-testid="stFileUploaderDropzone"] {
  background: linear-gradient(135deg, rgba(62,240,138,.06), rgba(0,212,255,.04));
  border: 1.5px dashed rgba(62,240,138,.45); border-radius: 20px; padding: 1.6rem;
  transition: all .25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {border-color: #3ef08a; box-shadow: 0 0 40px -12px rgba(62,240,138,.7);}
.stTabs [data-baseweb="tab-list"] {gap: .5rem; border-bottom: none;}
.stTabs [data-baseweb="tab"] {background: rgba(255,255,255,.04); border-radius: 12px;
  padding: .5rem 1.1rem; border: 1px solid rgba(255,255,255,.07);}
.stTabs [aria-selected="true"] {background: linear-gradient(90deg, rgba(62,240,138,.22), rgba(0,212,255,.12)) !important;
  border-color: rgba(62,240,138,.5) !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
.stDownloadButton button, .stButton button {
  border-radius: 14px; border: 1px solid rgba(62,240,138,.5); font-weight: 600;
  background: linear-gradient(135deg, rgba(62,240,138,.18), rgba(0,212,255,.10)); color: #e6f2ea;
  transition: all .2s ease;
}
.stDownloadButton button:hover, .stButton button:hover {box-shadow: 0 0 24px -6px rgba(62,240,138,.8); transform: translateY(-1px); color:#fff;}
.sec {font-family: 'Space Grotesk',Inter,system-ui,sans-serif; font-size: .78rem; letter-spacing: .18em; text-transform: uppercase;
      color: #3ef08a; margin: .4rem 0 .6rem 0;}
.feat {display:grid; grid-template-columns: repeat(3,1fr); gap: 1rem; margin: 1rem 0 1.2rem 0;}
.fc {position: relative; padding: 1.3rem; border-radius: 20px; overflow: hidden;
     background: linear-gradient(160deg, rgba(255,255,255,.05), rgba(255,255,255,.01));
     border: 1px solid rgba(255,255,255,.08); transition: all .3s ease; animation: rise .7s ease both;}
.fc:nth-child(2){animation-delay:.12s} .fc:nth-child(3){animation-delay:.24s}
.fc:hover {transform: translateY(-6px); border-color: rgba(62,240,138,.5); box-shadow: 0 20px 50px -20px rgba(62,240,138,.5);}
.fc .ic {font-size: 1.8rem; width: 52px; height: 52px; display:grid; place-items:center; border-radius: 14px;
         background: rgba(62,240,138,.12); border: 1px solid rgba(62,240,138,.3); margin-bottom: .8rem;}
.fc h4 {font-family:'Space Grotesk',Inter,system-ui,sans-serif; margin: 0 0 .3rem 0; color: #fff; font-size: 1.1rem;}
.fc p {margin: 0; color: #9fb3a8; font-size: .9rem; line-height: 1.5;}
.stats {display:grid; grid-template-columns: repeat(4,1fr); gap: .9rem; margin-bottom: 1rem;}
.stat {padding: 1.1rem 1.2rem; border-radius: 18px; background: rgba(255,255,255,.03);
       border: 1px solid rgba(255,255,255,.07); animation: rise .7s ease both;}
.stat .v {font-family:'Space Grotesk',Inter,system-ui,sans-serif; font-size: 1.9rem; font-weight: 700;
          background: linear-gradient(90deg,#fff,#3ef08a); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.stat .l {font-size: .78rem; color: #8aa096;}
.pill {display:flex; align-items:center; gap:.6rem; padding:.45rem .7rem; margin:.28rem 0; border-radius:12px;
       background: rgba(255,255,255,.025); border: 1px solid rgba(255,255,255,.05); font-size:.88rem; color:#cfe0d6;}
.dot {width:9px; height:9px; border-radius:50%; box-shadow: 0 0 10px currentColor;}
.glass {background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.08); border-radius: 20px; padding: 1.3rem 1.4rem;}
.step {display:flex; gap:.8rem; margin:.6rem 0;} .step .n {flex:0 0 28px; height:28px; border-radius:9px; display:grid; place-items:center;
       background: rgba(62,240,138,.15); color:#3ef08a; font-weight:700; font-family:'Space Grotesk',Inter,system-ui,sans-serif;}
.step .t {color:#cfe0d6; font-size:.93rem; padding-top:3px;}
.kv {color:#8aa096; font-size:.86rem; margin:.2rem 0;} .kv b {color:#e6f2ea;}
.note {border-radius:14px; padding:.8rem 1rem; border:1px solid rgba(0,212,255,.35); background: rgba(0,212,255,.07); color:#a5f3fc;}
.footer {text-align:center; color:#4b5d55; font-size:.8rem; margin-top: 2.4rem;}
@keyframes rise {from {opacity:0; transform: translateY(18px);} to {opacity:1; transform:none;}}
.reject {display:flex; gap:1rem; align-items:flex-start; padding:1.3rem 1.4rem; border-radius:20px; margin:.6rem 0 1rem;
  background: linear-gradient(135deg, rgba(255,93,108,.16), rgba(255,255,255,.02)); border:1px solid rgba(255,93,108,.45);
  animation: rise .5s ease both;}
.reject .rj-ic {font-size:2rem;} .reject .rj-t {font-family:'Space Grotesk',Inter,sans-serif; font-size:1.35rem; font-weight:700; color:#fff;}
.reject .rj-s {color:#f3c2c7; font-size:.93rem; margin-top:.2rem; line-height:1.5;}
.ask-head {display:flex; gap:.9rem; align-items:center; margin:1.6rem 0 .8rem; padding:1rem 1.2rem; border-radius:20px;
  background: linear-gradient(90deg, rgba(62,240,138,.14), rgba(0,212,255,.08)); border:1px solid rgba(62,240,138,.35);}
.ask-ic {width:46px; height:46px; border-radius:14px; display:grid; place-items:center; font-size:1.4rem;
  background: linear-gradient(135deg,#3ef08a,#00d4ff); box-shadow: 0 0 24px -4px #3ef08a;}
.ask-t {font-family:'Space Grotesk',Inter,sans-serif; font-weight:700; font-size:1.2rem; color:#fff;}
.ask-s {font-size:.82rem; color:#9fb3a8;}
[data-testid="stChatMessage"] {background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); border-radius:16px;}
[data-testid="stMetric"] {background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); border-radius:18px; padding: 1rem 1.2rem;}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Model
# =====================================================================
@st.cache_resource(show_spinner="Booting neural network…")
def load_model(path):
    return tf.keras.models.load_model(path, compile=False)


@st.cache_data
def load_class_names(path):
    p = Path(path)
    return json.load(open(p, encoding="utf-8")) if p.exists() else DEFAULT_CLASS_NAMES


def prepare_image(img):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(np.asarray(img, dtype=np.float32), 0)   # EfficientNet expects 0–255


def predict(model, x):
    p = model(x, training=False).numpy()[0]
    if p.min() < 0 or abs(p.sum() - 1) > 1e-3:
        p = tf.nn.softmax(p).numpy()
    return p


# =====================================================================
# "Not a rice leaf" guard
#   1) colour check  — is there enough leaf-coloured (green/yellow/brown) tissue?
#   2) feature check — is the photo close to what the model saw in training?
#      (cosine distance of the model's penultimate features to the nearest class centroid)
# =====================================================================
def plant_ratio(img):
    hsv = np.asarray(ImageOps.exif_transpose(img).convert("RGB").resize((128, 128)).convert("HSV"),
                     dtype=np.float32)
    h, s, v = hsv[..., 0] * (360 / 255), hsv[..., 1] / 255, hsv[..., 2] / 255
    leafy = (h >= 15) & (h <= 170) & (s >= 0.18) & (v >= 0.15)
    return float(leafy.mean())


def extract_features(model, x):
    """Output of the layer just before the classifier (pooled to a vector)."""
    h = tf.convert_to_tensor(x)
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    for l in layers[:-1]:
        h = l(h, training=False)
    if len(h.shape) == 4:
        h = tf.reduce_mean(h, axis=(1, 2))
    f = h.numpy()[0].astype(np.float32)
    return f / (np.linalg.norm(f) + 1e-8)


@st.cache_resource
def load_ood_reference(path):
    p = Path(path)
    if not p.exists():
        return None
    d = np.load(p)
    return {"centroids": d["centroids"], "threshold": float(d["threshold"])}


def leaf_check(model, img, x):
    """Returns (ok, reason, details)."""
    ratio = plant_ratio(img)
    ref = load_ood_reference(OOD_REFERENCE)
    dist = thr = None
    if ref is not None:
        f = extract_features(model, x)
        dist = float(np.min(1 - ref["centroids"] @ f))
        thr = ref["threshold"]
    details = {"plant_ratio": ratio, "distance": dist, "threshold": thr}
    if ratio < MIN_PLANT_RATIO:
        return False, "Hardly any leaf-coloured tissue was found in this photo.", details
    if dist is not None and dist > thr:
        return False, "This image looks very different from the rice leaves the model was trained on.", details
    return True, "", details


# =====================================================================
# Crop tool + high-resolution lesion scan
# =====================================================================
def crop_box(W, H, size_pct, x_pct, y_pct):
    side = max(32, int(min(W, H) * size_pct / 100))
    left = int((W - side) * x_pct / 100)
    top = int((H - side) * y_pct / 100)
    return left, top, side


def box_to_sliders(W, H, left, top, side):
    size = max(15, min(100, round(side / min(W, H) * 100)))
    side = int(min(W, H) * size / 100)
    x = round(left / (W - side) * 100) if W > side else 50
    y = round(top / (H - side) * 100) if H > side else 50
    return size, max(0, min(100, x)), max(0, min(100, y))


def crop_preview(img, box):
    left, top, side = box
    prev = img.copy()
    prev.thumbnail((700, 700))
    k = prev.width / img.width
    from PIL import ImageDraw, ImageEnhance
    hole = Image.new("L", prev.size, 255)
    ImageDraw.Draw(hole).rectangle([left * k, top * k, (left + side) * k, (top + side) * k], fill=0)
    prev = Image.composite(ImageEnhance.Brightness(prev).enhance(0.35), prev, hole)
    ImageDraw.Draw(prev).rectangle([left * k, top * k, (left + side) * k, (top + side) * k],
                                   outline=(62, 240, 138), width=4)
    return prev


def tile_grid(w, h):
    s = int(min(w, h) / 2)
    stride = max(1, s // 2)
    xs = sorted(set(list(range(0, w - s + 1, stride)) + [w - s]))     # last tile touches the edge
    ys = sorted(set(list(range(0, h - s + 1, stride)) + [h - s]))
    tiles = [(x, y, s) for y in ys for x in xs]
    if len(tiles) > SCAN_MAX_TILES:                      # very tall/wide photo -> coarser grid
        step = len(tiles) / SCAN_MAX_TILES
        tiles = [tiles[int(i * step)] for i in range(SCAN_MAX_TILES)]
    return tiles


def lesion_scan(model, img, normal_idx):
    """Classify overlapping high-res tiles. Small lesions stay visible because each tile
    is resized to the model input on its own instead of shrinking the whole photo."""
    w, h = img.size
    if min(w, h) < SCAN_MIN_SIDE:
        return None
    tiles = tile_grid(w, h)
    outs = []
    for i in range(0, len(tiles), 4):                  # 4 tiles at a time -> small memory peak
        batch = np.stack([prepare_image(img.crop((x, y, x + s, y + s)))[0] for x, y, s in tiles[i:i + 4]])
        outs.append(model(batch, training=False).numpy())
    out = np.concatenate(outs)
    if out.min() < 0 or abs(out[0].sum() - 1) > 1e-3:
        out = tf.nn.softmax(out).numpy()
    res = []
    for (x, y, s), p in zip(tiles, out):
        dis = 1 - float(p[normal_idx]) if normal_idx is not None else float(p.max())
        res.append({"box": (x, y, s), "probs": p, "disease": dis, "cls": int(np.argmax(p))})
    return res


def scan_overlay(img, res, best):
    from PIL import ImageDraw
    prev = img.copy()
    prev.thumbnail((900, 900))
    k = prev.width / img.width
    heat = np.zeros((prev.height, prev.width), np.float32)
    for r in res:
        x, y, s = (int(v * k) for v in r["box"])
        heat[y:y + s, x:x + s] = np.maximum(heat[y:y + s, x:x + s], r["disease"])
    rgb = np.uint8(cm.RdYlGn_r(heat)[..., :3] * 255)
    blend = Image.fromarray(np.uint8(0.6 * np.asarray(prev, np.float32) + 0.4 * rgb))
    d = ImageDraw.Draw(blend)
    x, y, s = (int(v * k) for v in best["box"])
    d.rectangle([x, y, x + s, y + s], outline=(255, 255, 255), width=5)
    return blend


# =====================================================================
# Ask PadiScan — LLM assistant (Groq, OpenAI-compatible API)
# =====================================================================
def groq_key():
    try:
        k = st.secrets.get("GROQ_API_KEY")
    except Exception:
        k = None
    return k or os.environ.get("GROQ_API_KEY")


def assistant_system_prompt(name, conf, probs, order, class_names):
    info = DISEASE_INFO.get(name, {})
    ranking = ", ".join(f"{class_names[i]} {probs[i]*100:.1f}%" for i in order)
    return f"""You are PadiScan Assistant, a friendly rice-crop advisor inside the {APP_NAME} app,
helping Malaysian rice farmers and students.

Current scan result from the CNN model (EfficientNetB0, ~94% test accuracy):
- Diagnosis: {name} ({conf*100:.1f}% confidence)
- All classes: {ranking}
- Disease type: {info.get('type', '-')}; pathogen: {info.get('pathogen', '-')}
- Symptoms: {info.get('symptoms', '-')}
- App's recommended actions: {'; '.join(info.get('action', []))}

Rules:
- Reply in the same language the user writes in (Bahasa Melayu or English).
- Be practical and concise: short paragraphs or up to 5 bullet points.
- The diagnosis comes from an AI model and can be wrong. If confidence is below 70% or the top two
  classes are close, say so and suggest checking more leaves.
- For pesticides/fungicides, name active ingredients rather than brands, tell the user to follow the
  product label and local guidance, and suggest contacting the Department of Agriculture (DOA/Jabatan
  Pertanian) or MARDI extension officers for confirmation.
- Only answer questions about rice farming, plant diseases and this app. Politely decline other topics.
- Never invent statistics or claim certainty you do not have."""


def groq_stream(messages):
    """Yields text chunks from Groq; tries each model in GROQ_MODELS until one works."""
    key = groq_key()
    last_err = None
    for m in GROQ_MODELS:
        try:
            r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"},
                              json={"model": m, "messages": messages, "temperature": 0.4,
                                    "max_tokens": 600, "stream": True},
                              stream=True, timeout=60)
            if r.status_code != 200:
                last_err = f"{m}: HTTP {r.status_code} {r.text[:200]}"
                continue
            r.encoding = "utf-8"            # Groq streams UTF-8; requests would guess Latin-1
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta
            return
        except requests.RequestException as e:
            last_err = f"{m}: {e}"
    yield f"⚠️ The assistant is unavailable right now ({last_err})."


def _nested_base(model):
    return next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)


def _last_conv(model):
    for l in reversed(model.layers):
        try:
            if len(l.output.shape) == 4:
                return l
        except Exception:
            pass
    return None


def make_gradcam(model, x, idx):
    x = tf.convert_to_tensor(x)
    base = _nested_base(model)
    with tf.GradientTape() as tape:
        if base is not None:
            h, conv = x, None
            for l in model.layers:
                if isinstance(l, tf.keras.layers.InputLayer):
                    continue
                h = l(h, training=False)
                if l is base:
                    conv = h
                    tape.watch(conv)
            preds = h
        else:
            cl = _last_conv(model)
            if cl is None:
                return None
            conv, preds = tf.keras.Model(model.inputs, [cl.output, model.output])(x, training=False)
        score = preds[:, idx]
    if conv is None or len(conv.shape) != 4:
        return None
    g = tape.gradient(score, conv)
    if g is None:
        return None
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * tf.reduce_mean(g, axis=(0, 1, 2)), axis=-1)).numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def heat_layers(img, cam, size=520, alpha=0.5):
    base = ImageOps.exif_transpose(img).convert("RGB").resize((size, size))
    heat = Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BICUBIC)
    rgb = np.uint8(cm.turbo(np.asarray(heat) / 255.0)[..., :3] * 255)
    over = Image.fromarray(np.uint8((1 - alpha) * np.asarray(base, np.float32) + alpha * rgb))
    return base, over, Image.fromarray(rgb)


def to_uri(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# =====================================================================
# Custom HTML components
# =====================================================================
HERO = """
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:transparent;font-family:Inter,sans-serif;overflow:hidden}
.hero{position:relative;height:300px;border-radius:28px;overflow:hidden;
  background:linear-gradient(120deg,#06150e 0%,#0a2a1b 45%,#062330 100%);
  border:1px solid rgba(62,240,138,.25);box-shadow:inset 0 0 120px rgba(62,240,138,.08)}
canvas{position:absolute;inset:0;width:100%;height:100%}
.orb{position:absolute;width:420px;height:420px;border-radius:50%;right:-80px;top:-120px;
  background:radial-gradient(circle,rgba(62,240,138,.35),transparent 65%);filter:blur(10px);animation:float 8s ease-in-out infinite}
.orb2{left:-120px;top:120px;right:auto;width:360px;height:360px;background:radial-gradient(circle,rgba(0,212,255,.25),transparent 65%);animation-delay:-4s}
@keyframes float{50%{transform:translate(-30px,30px) scale(1.08)}}
.content{position:relative;z-index:2;padding:38px 44px}
.tag{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;font-size:12px;font-weight:600;
  letter-spacing:.08em;color:#3ef08a;background:rgba(62,240,138,.1);border:1px solid rgba(62,240,138,.35)}
.live{width:8px;height:8px;border-radius:50%;background:#3ef08a;box-shadow:0 0 12px #3ef08a;animation:blink 1.4s infinite}
@keyframes blink{50%{opacity:.25}}
h1{font-family:'Space Grotesk',Inter,system-ui,sans-serif;font-size:64px;line-height:1;margin:16px 0 10px;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff 0%,#3ef08a 35%,#00d4ff 60%,#fff 100%);background-size:250% auto;
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:shine 6s linear infinite}
@keyframes shine{to{background-position:250% center}}
p{color:#b6cbbf;font-size:17px;max-width:620px;line-height:1.55}
.badges{display:flex;gap:10px;margin-top:20px}
.b{padding:7px 13px;border-radius:12px;font-size:12.5px;color:#d9ebe1;background:rgba(255,255,255,.06);
  border:1px solid rgba(255,255,255,.1);backdrop-filter:blur(6px)}
.leaf{position:absolute;right:56px;top:50%;transform:translateY(-50%);z-index:2;width:200px;height:200px}
.ring{position:absolute;inset:0;border-radius:50%;border:1px dashed rgba(62,240,138,.45);animation:spin 18s linear infinite}
.ring.r2{inset:22px;border-style:solid;border-color:rgba(0,212,255,.25) transparent;animation-duration:7s;animation-direction:reverse}
.core{position:absolute;inset:48px;border-radius:50%;display:grid;place-items:center;font-size:58px;
  background:radial-gradient(circle,rgba(62,240,138,.25),rgba(62,240,138,.02));box-shadow:0 0 60px rgba(62,240,138,.35)}
@keyframes spin{to{transform:rotate(360deg)}}
@media (max-width:760px){
  .hero{height:auto;min-height:300px}.content{padding:26px 22px}
  h1{font-size:40px}p{font-size:15px}.leaf{display:none}.badges{flex-wrap:wrap}
}
</style>
<div class="hero">
  <canvas id="c"></canvas><div class="orb"></div><div class="orb orb2"></div>
  <div class="content">
    <span class="tag"><span class="live"></span>AI MODEL ONLINE · __N__ CLASSES</span>
    <h1>__APP__</h1>
    <p>Point your phone at a rice leaf. Our deep-learning model diagnoses the disease in under a second,
       shows <b style="color:#fff">exactly where it looked</b>, and tells farmers what to do next.</p>
    <div class="badges"><span class="b">⚡ EfficientNetB0</span><span class="b">🔬 Explainable AI</span>
      <span class="b">🌾 Real field images</span><span class="b">💬 LLM assistant</span><span class="b">🛡️ Leakage-safe evaluation</span></div>
  </div>
  <div class="leaf"><div class="ring"></div><div class="ring r2"></div><div class="core">🌾</div></div>
</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d');
function rs(){c.width=c.offsetWidth;c.height=c.offsetHeight}rs();addEventListener('resize',rs);
const P=[...Array(70)].map(()=>({x:Math.random()*c.width,y:Math.random()*c.height,
  vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:Math.random()*1.8+.4}));
(function f(){x.clearRect(0,0,c.width,c.height);
 for(const p of P){p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>c.width)p.vx*=-1;if(p.y<0||p.y>c.height)p.vy*=-1;
  x.beginPath();x.arc(p.x,p.y,p.r,0,7);x.fillStyle='rgba(62,240,138,.7)';x.fill()}
 for(let i=0;i<P.length;i++)for(let j=i+1;j<P.length;j++){const a=P[i],b=P[j],d=Math.hypot(a.x-b.x,a.y-b.y);
  if(d<110){x.strokeStyle='rgba(62,240,138,'+(.18*(1-d/110))+')';x.lineWidth=.6;x.beginPath();x.moveTo(a.x,a.y);x.lineTo(b.x,b.y);x.stroke()}}
 requestAnimationFrame(f)})();
</script>
"""

RESULT = """
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:transparent;font-family:Inter,sans-serif;color:#e6f2ea}
:root{--c:__COLOR__}
.wrap{display:grid;grid-template-columns:1fr 1.05fr;gap:22px}
.card{background:linear-gradient(160deg,rgba(255,255,255,.05),rgba(255,255,255,.015));border:1px solid rgba(255,255,255,.09);
  border-radius:26px;padding:20px;position:relative;overflow:hidden;animation:rise .7s ease both}
@keyframes rise{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}
.frame{position:relative;border-radius:18px;overflow:hidden;aspect-ratio:1/1;background:#000}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0;transition:opacity .6s ease}
.frame img.show{opacity:1}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgba(62,240,138,.12) 1px,transparent 1px),
  linear-gradient(90deg,rgba(62,240,138,.12) 1px,transparent 1px);background-size:32px 32px;animation:fade 2.6s ease forwards}
.scan{position:absolute;left:0;right:0;height:90px;top:-90px;
  background:linear-gradient(180deg,transparent,rgba(62,240,138,.35) 80%,#3ef08a);box-shadow:0 6px 24px #3ef08a;
  animation:scan 1.3s ease-in-out 2 forwards}
@keyframes scan{to{top:100%}}
@keyframes fade{0%,70%{opacity:1}100%{opacity:0}}
.corner{position:absolute;width:30px;height:30px;border:3px solid var(--c);filter:drop-shadow(0 0 6px var(--c))}
.tl{top:12px;left:12px;border-right:0;border-bottom:0;border-radius:10px 0 0 0}
.tr{top:12px;right:12px;border-left:0;border-bottom:0;border-radius:0 10px 0 0}
.bl{bottom:12px;left:12px;border-right:0;border-top:0;border-radius:0 0 0 10px}
.br{bottom:12px;right:12px;border-left:0;border-top:0;border-radius:0 0 10px 0}
.hud{position:absolute;left:16px;bottom:16px;padding:6px 11px;border-radius:9px;font:600 11px 'Space Grotesk',Inter,system-ui,sans-serif;letter-spacing:.12em;
  color:#fff;background:rgba(0,0,0,.55);border:1px solid rgba(255,255,255,.15);backdrop-filter:blur(6px)}
.seg{display:flex;gap:6px;margin-top:14px;padding:5px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07)}
.seg button{flex:1;padding:10px;border-radius:10px;border:0;background:transparent;color:#9fb3a8;font:600 13px Inter;cursor:pointer;transition:.25s}
.seg button.on{background:linear-gradient(90deg,rgba(62,240,138,.25),rgba(0,212,255,.12));color:#fff;box-shadow:0 0 18px -6px #3ef08a}
.legend{display:flex;align-items:center;gap:10px;margin-top:10px;font-size:11.5px;color:#8aa096}
.legend .bar{flex:1;height:7px;border-radius:9px;background:linear-gradient(90deg,#30123b,#4686fb,#1be5b5,#a4fc3c,#fb8022,#7a0403)}
.eyebrow{font:700 11.5px 'Space Grotesk',Inter,system-ui,sans-serif;letter-spacing:.2em;color:var(--c);display:flex;align-items:center;gap:8px}
.eyebrow .d{width:8px;height:8px;border-radius:50%;background:var(--c);box-shadow:0 0 12px var(--c);animation:blink 1.2s infinite}
@keyframes blink{50%{opacity:.3}}
h1{font-family:'Space Grotesk',Inter,system-ui,sans-serif;font-size:44px;line-height:1.05;margin:10px 0 12px;color:#fff;min-height:48px;
  text-shadow:0 0 34px color-mix(in srgb,var(--c) 55%,transparent)}
.caret{display:inline-block;width:3px;height:38px;background:var(--c);margin-left:4px;vertical-align:-4px;animation:blink .8s infinite}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{padding:6px 12px;border-radius:999px;font-size:12.5px;font-weight:600;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12)}
.mid{display:grid;grid-template-columns:170px 1fr;gap:20px;align-items:center;margin:20px 0 6px}
.ring{position:relative;width:170px;height:170px}
.ring svg{transform:rotate(-90deg)}
.ring .val{position:absolute;inset:0;display:grid;place-items:center;text-align:center}
.ring .num{font:700 34px 'Space Grotesk',Inter,system-ui,sans-serif;color:#fff}
.ring .lab{font-size:11px;color:#8aa096;letter-spacing:.14em;margin-top:-26px}
.trk{stroke:rgba(255,255,255,.07)}
.arc{stroke:var(--c);stroke-linecap:round;filter:drop-shadow(0 0 8px var(--c));transition:stroke-dashoffset 1.6s cubic-bezier(.2,.8,.2,1)}
.bars .row{margin:9px 0}
.bars .top{display:flex;justify-content:space-between;font-size:13px;margin-bottom:5px;color:#cfe0d6}
.bars .top b{font-family:'Space Grotesk',Inter,system-ui,sans-serif}
.bars .tr{height:9px;border-radius:9px;background:rgba(255,255,255,.06);overflow:hidden}
.bars .fill{height:100%;width:0;border-radius:9px;transition:width 1.2s cubic-bezier(.2,.8,.2,1)}
.alert{margin-top:14px;padding:12px 14px;border-radius:14px;font-size:13.5px;line-height:1.45;
  border:1px solid rgba(255,210,63,.4);background:rgba(255,210,63,.08);color:#ffe8a3}
.sev{margin-top:16px}
.sev .lbl{font-size:11.5px;letter-spacing:.16em;color:#8aa096;font-weight:700;margin-bottom:7px}
.sev .segs{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
.sev .s{height:8px;border-radius:5px;background:rgba(255,255,255,.07)}
.lower{display:grid;grid-template-columns:1.25fr 1fr;gap:22px;margin-top:22px}
.h3{font:700 12px 'Space Grotesk',Inter,system-ui,sans-serif;letter-spacing:.18em;color:#3ef08a;margin-bottom:12px}
.act{display:flex;gap:12px;align-items:flex-start;padding:12px;border-radius:14px;margin:8px 0;
  background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);opacity:0;animation:rise .6s ease forwards}
.act .n{flex:0 0 30px;height:30px;border-radius:10px;display:grid;place-items:center;font:700 14px 'Space Grotesk',Inter,system-ui,sans-serif;
  color:#04110a;background:var(--c);box-shadow:0 0 16px -2px var(--c)}
.act .t{font-size:14px;color:#dbe9e1;padding-top:5px}
.kv{font-size:13.5px;color:#8aa096;margin:10px 0;line-height:1.5}
@media (max-width:760px){
  .wrap,.lower{grid-template-columns:1fr;gap:14px}.lower{margin-top:14px}
  .card{padding:16px;border-radius:20px}
  h1{font-size:32px;min-height:38px}.caret{height:28px}
  .mid{grid-template-columns:1fr;justify-items:center}.bars{width:100%}
}.kv b{display:block;color:#fff;font-size:12px;letter-spacing:.14em;margin-bottom:3px}
</style>

<div class="wrap">
  <div class="card">
    <div class="frame">
      <img class="show" src="__IMG0__"><img src="__IMG1__"><img src="__IMG2__">
      <div class="grid"></div><div class="scan"></div>
      <span class="corner tl"></span><span class="corner tr"></span><span class="corner bl"></span><span class="corner br"></span>
      <div class="hud" id="hud">SCANNING…</div>
    </div>
    __SEG__
  </div>

  <div class="card">
    <div class="eyebrow"><span class="d"></span>DIAGNOSIS COMPLETE · __MS__ MS</div>
    <h1><span id="name"></span><span class="caret"></span></h1>
    <div class="chips">
      <span class="chip">🧬 __TYPE__</span>
      <span class="chip" style="color:__SEVC__;border-color:__SEVC__55">⚠ __SEV__ RISK</span>
      <span class="chip">🦠 __PATH__</span>
    </div>
    <div class="mid">
      <div class="ring">
        <svg width="170" height="170"><circle class="trk" cx="85" cy="85" r="72" fill="none" stroke-width="13"/>
          <circle id="arc" class="arc" cx="85" cy="85" r="72" fill="none" stroke-width="13"
            stroke-dasharray="452.4" stroke-dashoffset="452.4"/></svg>
        <div class="val"><div><div class="num" id="num">0%</div></div></div>
        <div class="val" style="padding-top:62px"><div class="lab">CONFIDENCE</div></div>
      </div>
      <div class="bars" id="bars"></div>
    </div>
    __ALERT__
    <div class="sev"><div class="lbl">SEVERITY LEVEL</div><div class="segs" id="sev">
      <div class="s"></div><div class="s"></div><div class="s"></div><div class="s"></div></div></div>
  </div>
</div>

<div class="lower">
  <div class="card" style="animation-delay:.2s"><div class="h3">RECOMMENDED ACTIONS</div><div id="acts"></div></div>
  <div class="card" style="animation-delay:.3s"><div class="h3">ABOUT THIS CONDITION</div>
    <div class="kv"><b>SYMPTOMS</b>__SYMP__</div>
    <div class="kv"><b>PATHOGEN</b><i>__PATH__</i></div>
    <div class="kv" style="font-size:12px;margin-top:16px">⚕️ Decision-support only — confirm with an agricultural extension officer.</div>
  </div>
</div>

<script>
const D=__DATA__;
// typewriter
const nm=document.getElementById('name');let k=0;
setTimeout(function t(){if(k<=D.name.length){nm.textContent=D.icon+' '+D.name.slice(0,k++);setTimeout(t,55)}},700);
// ring + counter
setTimeout(()=>{document.getElementById('arc').style.strokeDashoffset=452.4*(1-D.conf);
 const n=document.getElementById('num'),t0=performance.now();
 (function u(t){const p=Math.min((t-t0)/1600,1),e=1-Math.pow(1-p,3);n.textContent=(D.conf*100*e).toFixed(1)+'%';if(p<1)requestAnimationFrame(u)})(t0)},500);
// bars
const B=document.getElementById('bars');
D.bars.forEach((b,i)=>{B.insertAdjacentHTML('beforeend',`<div class="row"><div class="top"><span>${b.icon} ${b.name}</span><b>${(b.p*100).toFixed(1)}%</b></div>
 <div class="tr"><div class="fill" style="background:${i==0?D.color:'rgba(160,180,170,.45)'};${i==0?'box-shadow:0 0 14px '+D.color:''}"></div></div></div>`);
 setTimeout(()=>B.querySelectorAll('.fill')[i].style.width=(b.p*100)+'%',800+i*140)});
// severity
const S=document.querySelectorAll('#sev .s');for(let i=0;i<=D.sev&&i<4;i++)setTimeout(()=>{S[i].style.background=D.sevc;S[i].style.boxShadow='0 0 10px '+D.sevc},900+i*180);
if(D.sev==0){setTimeout(()=>{S[0].style.background=D.sevc},900)}
// actions
const A=document.getElementById('acts');
D.acts.forEach((a,i)=>A.insertAdjacentHTML('beforeend',`<div class="act" style="animation-delay:${1+i*.18}s"><div class="n">${i+1}</div><div class="t">${a}</div></div>`));
// HUD + viewer
setTimeout(()=>document.getElementById('hud').textContent='AI VISION · '+D.size+'PX',2600);
const imgs=document.querySelectorAll('.frame img'),btns=document.querySelectorAll('.seg button');
function show(i){imgs.forEach((m,j)=>m.classList.toggle('show',j==i));btns.forEach((b,j)=>b.classList.toggle('on',j==i))}
btns.forEach((b,i)=>b.onclick=()=>show(i));
if(D.cam){setTimeout(()=>show(1),2800)}
</script>
"""

SEG_HTML = """<div class="seg"><button class="on">Original</button><button>AI attention</button><button>Heatmap</button></div>
<div class="legend"><span>low</span><div class="bar"></div><span>high focus</span></div>"""


def is_mobile():
    try:
        ua = st.context.headers.get("User-Agent", "")
    except Exception:
        ua = ""
    return any(k in ua for k in ("Mobi", "Android", "iPhone"))


def render_result(name, conf, probs, order, class_names, imgs, latency, alert_html, has_cam):
    info = DISEASE_INFO.get(name, {"icon": "", "color": "#3ef08a", "type": "—", "severity": 0,
                                   "pathogen": "—", "symptoms": "—", "action": []})
    sev_txt, sev_col = SEVERITY[info["severity"]]
    data = {
        "name": name, "icon": info["icon"], "conf": conf, "color": info["color"],
        "sev": info["severity"], "sevc": sev_col, "acts": info["action"], "cam": has_cam, "size": IMG_SIZE,
        "bars": [{"name": class_names[i], "p": float(probs[i]),
                  "icon": DISEASE_INFO.get(class_names[i], {}).get("icon", "")} for i in order],
    }
    html = (RESULT.replace("__COLOR__", info["color"])
            .replace("__IMG0__", imgs[0]).replace("__IMG1__", imgs[1]).replace("__IMG2__", imgs[2])
            .replace("__SEG__", SEG_HTML if has_cam else "")
            .replace("__MS__", f"{latency:.0f}").replace("__TYPE__", info["type"])
            .replace("__SEVC__", sev_col).replace("__SEV__", sev_txt)
            .replace("__PATH__", info["pathogen"]).replace("__SYMP__", info["symptoms"])
            .replace("__ALERT__", alert_html).replace("__DATA__", json.dumps(data)))
    components.html(html, height=1880 if is_mobile() else 1000, scrolling=False)


# =====================================================================
# Load
# =====================================================================
if not Path(MODEL_PATH).exists():
    st.error(f"Model file not found: `{MODEL_PATH}`. Update MODEL_PATH at the top of app.py.")
    st.stop()
model = load_model(MODEL_PATH)
class_names = load_class_names(CLASS_NAMES_PATH)
if model.output_shape[-1] != len(class_names):
    st.error(f"Model outputs {model.output_shape[-1]} classes but {len(class_names)} names are set.")
    st.stop()
st.session_state.setdefault("history", [])

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown(f"""<div style="display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1rem">
      <div style="width:44px;height:44px;border-radius:13px;display:grid;place-items:center;font-size:1.5rem;
        background:linear-gradient(135deg,#3ef08a,#00d4ff);box-shadow:0 0 24px -4px #3ef08a">🌾</div>
      <div><div style="font-family:'Space Grotesk',Inter,system-ui,sans-serif;font-weight:700;font-size:1.25rem;color:#fff">{APP_NAME}</div>
      <div style="font-size:.75rem;color:#8aa096">Rice leaf diagnosis</div></div></div>""",
                unsafe_allow_html=True)
    page = st.radio("Navigate", ["🔍  Diagnose", "📦  Field scan", "📊  Model insights"],
                    label_visibility="collapsed")
    st.markdown('<div class="sec" style="margin-top:1.2rem">Detects</div>', unsafe_allow_html=True)
    for n in class_names:
        c = DISEASE_INFO.get(n, {}).get("color", "#3ef08a")
        st.markdown(f'<div class="pill"><span class="dot" style="background:{c};color:{c}"></span>'
                    f'{DISEASE_INFO.get(n, {}).get("icon", "")} {n}</div>', unsafe_allow_html=True)
    with st.expander("⚙️  Settings"):
        show_cam = st.toggle("Explainable AI (Grad-CAM)", value=True)
        scan_on = st.toggle("Lesion scan (high-res tiles)", value=True,
                            help="Checks small regions of big photos so tiny lesions are not lost.")
        threshold = st.slider("Low-confidence threshold", 0.30, 0.95, LOW_CONF_THRESHOLD, 0.05)
    st.caption("📸 Best: pick one leaf, lay it on white paper, fill the frame, natural light")

components.html(HERO.replace("__APP__", APP_NAME).replace("__N__", str(len(class_names))), height=410 if is_mobile() else 310)


def stat_tiles():
    t = [(f"{TEST_ACCURACY*100:.1f}%" if TEST_ACCURACY else "—", "Test accuracy"),
         (f"{MACRO_F1:.3f}" if MACRO_F1 else "—", "Macro F1-score"),
         (f"{CV_MEAN_ACC*100:.1f}%" if CV_MEAN_ACC else "—", "5-fold CV accuracy"),
         (f"{N_TRAIN_IMAGES:,}" if N_TRAIN_IMAGES else "<1s", "Training images" if N_TRAIN_IMAGES else "Diagnosis time")]
    st.markdown('<div class="stats">' + "".join(
        f'<div class="stat" style="animation-delay:{i*.08}s"><div class="v">{v}</div><div class="l">{l}</div></div>'
        for i, (v, l) in enumerate(t)) + "</div>", unsafe_allow_html=True)


# =====================================================================
# Diagnose
# =====================================================================
if page.endswith("Diagnose"):
    tab_up, tab_cam = st.tabs(["📁  Upload photo", "📷  Live camera"])
    image, fname, raw = None, None, None
    with tab_up:
        f = st.file_uploader("Drop a rice leaf image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if f:
            image, fname, raw = Image.open(f), f.name, f.getvalue()
    with tab_cam:
        shot = st.camera_input("Capture", label_visibility="collapsed")
        if shot:
            image, fname, raw = Image.open(shot), "camera.jpg", shot.getvalue()

    # ---------- sample gallery (used when nothing is uploaded) ----------
    samples = sorted(SAMPLES_DIR.glob("*.jpg")) if SAMPLES_DIR.exists() else []
    if image is None and st.session_state.get("sample"):
        sp = Path(st.session_state.sample)
        if sp.exists():
            raw = sp.read_bytes()
            image, fname = Image.open(io.BytesIO(raw)), sp.name
    if samples and image is None:
        st.markdown('<div class="sec" style="margin-top:.8rem">No photo? Try a sample leaf</div>',
                    unsafe_allow_html=True)
        cols = st.columns(len(samples))
        for c, sp in zip(cols, samples):
            c.image(str(sp), use_container_width=True)
            if c.button(sp.stem.replace("_", " "), key=f"s_{sp.stem}", use_container_width=True):
                st.session_state.sample = str(sp)
                st.rerun()
        st.caption("Samples are held-out test images from the RiceLeafBD dataset (CC BY 4.0).")
    elif st.session_state.get("sample") and fname == Path(st.session_state.sample).name:
        if st.button("✕  Clear sample"):
            st.session_state.sample = None
            st.rerun()

    if image is None:
        st.markdown("""<div class="feat">
          <div class="fc"><div class="ic">⚡</div><h4>Instant diagnosis</h4>
            <p>EfficientNetB0 classifies 5 rice leaf conditions in under a second, right in the field.</p></div>
          <div class="fc"><div class="ic">🔬</div><h4>See what the AI sees</h4>
            <p>Grad-CAM heatmaps reveal which lesions drove the decision — no black box.</p></div>
          <div class="fc"><div class="ic">💬</div><h4>Ask the AI assistant</h4>
            <p>Chat with an LLM advisor that knows your scan — in English or Bahasa Melayu.</p></div>
        </div>""", unsafe_allow_html=True)
        stat_tiles()
        st.stop()

    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))          # keeps memory low on the free cloud server
    full_image = image

    # ---------- crop tool ----------
    file_id = hashlib.md5(raw).hexdigest()
    if st.session_state.get("crop_file") != file_id:          # new photo -> reset crop
        st.session_state.update(crop_file=file_id, crop_on=False, crop_size=60, crop_x=50, crop_y=50)
    W, H = full_image.size
    with st.expander("✂️  Crop to one leaf  —  improves accuracy on field photos",
                     expanded=st.session_state.crop_on):
        st.toggle("Analyse only the selected area", key="crop_on")
        c1, c2 = st.columns([1, 1.3])
        with c2:
            st.slider("Zoom (box size %)", 15, 100, key="crop_size")
            st.slider("Left ↔ right", 0, 100, key="crop_x")
            st.slider("Top ↕ bottom", 0, 100, key="crop_y")
            st.caption("Tip: put the box on the leaf with the lesion. The model was trained on single "
                       "leaves on a plain background.")
        box = crop_box(W, H, st.session_state.crop_size, st.session_state.crop_x, st.session_state.crop_y)
        c1.image(crop_preview(full_image, box), use_container_width=True)
    if st.session_state.crop_on:
        l_, t_, s_ = box
        image = full_image.crop((l_, t_, l_ + s_, t_ + s_))
        fname = f"{fname} (cropped)"

    key = hashlib.md5(raw + repr((st.session_state.crop_on, box)).encode()).hexdigest()
    x = prepare_image(image)

    # ---------- guard: is this actually a rice leaf? ----------
    checks = st.session_state.setdefault("leafchk", {})
    if key not in checks:
        checks.clear()
        checks[key] = leaf_check(model, image, x)
    ok, why, chk = checks[key]
    if not ok and st.session_state.get("force_key") != key:
        st.markdown(f"""<div class="reject">
          <div class="rj-ic">🚫</div>
          <div><div class="rj-t">This doesn't look like a rice leaf</div>
          <div class="rj-s">{why} PadiScan only recognises rice leaves, so a diagnosis here would be
          meaningless. Try a close-up of a single rice leaf in natural light.</div></div></div>""",
                    unsafe_allow_html=True)
        l, r = st.columns([1, 2])
        l.image(ImageOps.exif_transpose(image).convert("RGB"), use_container_width=True)
        with r:
            st.caption(f"Leaf-coloured pixels: {chk['plant_ratio']*100:.0f}%"
                       + (f" · Feature distance: {chk['distance']:.3f} (limit {chk['threshold']:.3f})"
                          if chk["distance"] is not None else ""))
            if st.button("It is a rice leaf — analyse anyway"):
                st.session_state.force_key = key
                st.rerun()
        st.stop()

    # ---------- run the model once per image (chat reruns reuse this) ----------
    sc_prev = st.session_state.get("scan", {})
    if sc_prev.get("key") != key or sc_prev.get("cam_on") != show_cam or sc_prev.get("scan_on") != scan_on:
        with st.status("Running AI diagnosis…", expanded=True) as status:
            st.write("🧼 Pre-processing image…")
            st.write("🌾 Verifying it is a rice leaf…")
            st.write("🧠 Extracting deep features (EfficientNetB0)…")
            t0 = time.perf_counter()
            probs = predict(model, x)
            latency = (time.perf_counter() - t0) * 1000
            order = np.argsort(probs)[::-1]
            i1 = int(order[0])
            cam = None
            if show_cam:
                st.write("🔥 Generating Grad-CAM explanation…")
                cam = make_gradcam(model, x, i1)
            tiles = None
            if scan_on and min(image.size) >= SCAN_MIN_SIDE:
                st.write("🔍 Lesion scan: checking high-resolution regions…")
                normal_idx = class_names.index("Normal Leaf") if "Normal Leaf" in class_names else None
                tiles = lesion_scan(model, image, normal_idx)
            status.update(label=f"Diagnosis complete — {class_names[i1]}", state="complete", expanded=False)
        if cam is not None:
            base, over, heat = heat_layers(image, cam)
        else:
            base = ImageOps.exif_transpose(image).convert("RGB").resize((520, 520))
            over = heat = base
        st.session_state.scan = {"key": key, "cam_on": show_cam, "scan_on": scan_on, "tiles": tiles,
                                 "probs": probs, "order": order,
                                 "latency": latency, "has_cam": cam is not None,
                                 "imgs": (base, over, heat), "uris": [to_uri(base), to_uri(over), to_uri(heat)]}
        st.session_state.chat = []          # new leaf -> fresh conversation
        gc.collect()
        st.session_state.history.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "File": fname,
                                            "Diagnosis": class_names[i1],
                                            "Confidence": f"{probs[i1]*100:.1f}%"})
        st.session_state.history = st.session_state.history[:10]

    sc = st.session_state.scan
    probs, order, latency = sc["probs"], sc["order"], sc["latency"]
    base, over, heat = sc["imgs"]
    i1, i2 = int(order[0]), int(order[1])
    name, conf = class_names[i1], float(probs[i1])

    if conf < threshold:
        alert = ('<div class="alert">⚠️ <b>Low confidence.</b> The photo may be blurry, show several '
                 'diseases, or not be a rice leaf. Try a sharper close-up.</div>')
    elif probs[i1] - probs[i2] < CLOSE_CALL_MARGIN:
        alert = (f'<div class="alert">🤔 <b>Close call</b> — could also be <b>{class_names[i2]}</b> '
                 f'({probs[i2]*100:.1f}%). Check another leaf from the same plant.</div>')
    else:
        alert = ""

    render_result(name, conf, probs, order, class_names, sc["uris"], latency, alert, sc["has_cam"])

    c1, c2, c3 = st.columns(3)
    report = (f"{APP_NAME} — Diagnosis Report\nDate: {datetime.now():%Y-%m-%d %H:%M}\nFile: {fname}\n\n"
              f"Diagnosis: {name} ({conf*100:.1f}%)\n"
              + "\n".join(f"  {class_names[i]}: {probs[i]*100:.2f}%" for i in order)
              + "\n\nRecommended actions:\n"
              + "\n".join(f"  - {a}" for a in DISEASE_INFO.get(name, {}).get("action", []))
              + "\n\nDecision-support only — confirm with an agricultural expert.\n")
    c1.download_button("📄  Download report", report, "padiscan_report.txt", use_container_width=True)
    if sc["has_cam"]:
        pair = Image.new("RGB", (base.width * 2 + 16, base.height), (5, 8, 7))
        pair.paste(base, (0, 0)); pair.paste(over, (base.width + 16, 0))
        c2.download_button("🖼️  Download Grad-CAM", png_bytes(pair), "padiscan_gradcam.png",
                           "image/png", use_container_width=True)
    if len(st.session_state.history) > 1:
        with c3.popover("🕘  Recent scans", use_container_width=True):
            st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)

    # ---------- Lesion scan result ----------
    tiles = sc.get("tiles")
    if tiles:
        best = max(tiles, key=lambda r: r["disease"])
        bname, bconf = class_names[best["cls"]], float(best["probs"][best["cls"]])
        n_hot = sum(r["disease"] >= 0.6 for r in tiles)
        st.markdown('<div class="sec" style="margin-top:1.4rem">🔍 Lesion scan · high-resolution regions</div>',
                    unsafe_allow_html=True)
        l, r = st.columns([1.2, 1], gap="large")
        l.image(scan_overlay(image, tiles, best), use_container_width=True,
                caption=f"{len(tiles)} regions checked · red = likely diseased · white box = most suspicious")
        with r:
            if best["disease"] < 0.5:
                st.markdown('<div class="note">🌿 No region looks clearly diseased. The leaves in this photo '
                            'appear mostly healthy.</div>', unsafe_allow_html=True)
            else:
                agree = "matches" if bname == name else "differs from"
                st.markdown(f"""<div class="glass"><div class="sec">Most suspicious region</div>
                  <div style="font-family:'Space Grotesk',Inter,sans-serif;font-size:1.7rem;font-weight:700;color:#fff">
                  {DISEASE_INFO.get(bname, {}).get('icon', '')} {bname}</div>
                  <div class="kv">{bconf*100:.1f}% in this region · {n_hot} of {len(tiles)} regions look diseased</div>
                  <div class="kv">This {agree} the whole-photo result (<b>{name}</b>).</div></div>""",
                            unsafe_allow_html=True)
                if bname != name:
                    st.markdown('<div class="alert">🔎 The close-up view disagrees with the whole photo. '
                                'Zoom into that region for a more reliable diagnosis.</div>',
                                unsafe_allow_html=True)

                def zoom_to_best(b=best["box"], off=(box[0], box[1]) if st.session_state.crop_on else (0, 0)):
                    bx, by, bs = b
                    sz, xx, yy = box_to_sliders(W, H, off[0] + bx, off[1] + by, bs)
                    st.session_state.update(crop_on=True, crop_size=sz, crop_x=xx, crop_y=yy)

                st.button("🎯  Zoom into this region", on_click=zoom_to_best, use_container_width=True)

    # ---------- Ask PadiScan (LLM assistant) ----------
    @st.fragment
    def assistant():
        st.markdown("""<div class="ask-head"><div class="ask-ic">💬</div><div>
            <div class="ask-t">Ask PadiScan</div>
            <div class="ask-s">AI assistant powered by a large language model · knows this scan result ·
            English or Bahasa Melayu</div></div></div>""", unsafe_allow_html=True)
        if not groq_key():
            st.markdown('<div class="note">🔑 Add your Groq API key to <code>.streamlit/secrets.toml</code> '
                        'as <code>GROQ_API_KEY = "gsk_..."</code> to switch on the assistant.</div>',
                        unsafe_allow_html=True)
            return
        chat = st.session_state.setdefault("chat", [])
        quick = [f"What should I do first about {name}?", "Will this spread to other plants?",
                 "Boleh saya terangkan dalam Bahasa Melayu?", "How can I prevent it next season?"]
        q = None
        if not chat:
            cols = st.columns(len(quick))
            for c, txt in zip(cols, quick):
                if c.button(txt, use_container_width=True, key=f"q_{txt}"):
                    q = txt
        for msg in chat:
            with st.chat_message(msg["role"], avatar="🧑‍🌾" if msg["role"] == "user" else "🌾"):
                st.markdown(msg["content"])
        with st.form("ask", clear_on_submit=True, border=False):
            a, b = st.columns([6, 1])
            typed = a.text_input("Ask", placeholder="Ask anything about this leaf… / Tanya apa-apa…",
                                 label_visibility="collapsed")
            sent = b.form_submit_button("Send ➤", use_container_width=True)
        if sent and typed.strip():
            q = typed.strip()
        if q:
            chat.append({"role": "user", "content": q})
            with st.chat_message("user", avatar="🧑‍🌾"):
                st.markdown(q)
            msgs = [{"role": "system", "content": assistant_system_prompt(name, conf, probs, order, class_names)}]
            msgs += chat[-10:]
            with st.chat_message("assistant", avatar="🌾"):
                answer = st.write_stream(groq_stream(msgs))
            chat.append({"role": "assistant", "content": answer})
            st.rerun(scope="fragment")
        if chat and st.button("🗑️  New conversation"):
            st.session_state.chat = []
            st.rerun(scope="fragment")

    assistant()

# =====================================================================
# Field scan (batch)
# =====================================================================
elif page.endswith("Field scan"):
    st.markdown('<div class="sec">Field scan · analyse a whole plot</div>', unsafe_allow_html=True)
    files = st.file_uploader("Upload many leaf photos", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, label_visibility="collapsed")
    if not files:
        st.markdown('<div class="note">📦 Upload photos of several leaves from the same field to get '
                    'an infection map of the plot.</div>', unsafe_allow_html=True)
        st.stop()

    rows, bar = [], st.progress(0.0, text="Scanning field…")
    for k, f in enumerate(files):
        im = Image.open(f)
        xb = prepare_image(im)
        leaf_ok, _, _ = leaf_check(model, im, xb)
        if not leaf_ok:
            rows.append({"File": f.name, "Diagnosis": "Not a rice leaf", "Confidence": 0.0,
                         "Status": "🚫 Skipped"})
        else:
            p = predict(model, xb)
            j = int(np.argmax(p))
            rows.append({"File": f.name, "Diagnosis": class_names[j], "Confidence": float(p[j]),
                         "Status": "⚠️ Review" if p[j] < threshold else "✅ OK"})
        bar.progress((k + 1) / len(files), text=f"Scanning leaf {k+1}/{len(files)}")
    bar.empty()
    df_all = pd.DataFrame(rows)
    n_skip = int((df_all["Diagnosis"] == "Not a rice leaf").sum())
    df = df_all[df_all["Diagnosis"] != "Not a rice leaf"]
    if n_skip:
        st.markdown(f'<div class="note">🚫 {n_skip} image(s) skipped — they do not look like rice leaves.</div>',
                    unsafe_allow_html=True)
    if df.empty:
        st.stop()
    sick = int((df["Diagnosis"] != "Normal Leaf").sum())
    rate = sick / len(df)
    health = "🟢 Healthy" if rate < .1 else "🟡 Watch" if rate < .3 else "🔴 Action needed"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Leaves scanned", len(df))
    m2.metric("Infected", sick, f"{rate*100:.0f}%", delta_color="inverse")
    m3.metric("Top threat", df.loc[df["Diagnosis"] != "Normal Leaf", "Diagnosis"].mode()[0] if sick else "None")
    m4.metric("Field status", health)

    cnt = df["Diagnosis"].value_counts().reset_index()
    cnt.columns = ["Class", "Count"]
    cnt["Color"] = cnt["Class"].map(lambda c: DISEASE_INFO.get(c, {}).get("color", "#3ef08a"))
    donut = alt.Chart(cnt).mark_arc(innerRadius=85, outerRadius=130, cornerRadius=8, padAngle=.02).encode(
        theta="Count:Q", color=alt.Color("Color:N", scale=None), tooltip=["Class", "Count"])
    centre = alt.Chart(pd.DataFrame({"t": [f"{(1-rate)*100:.0f}%"]})).mark_text(
        fontSize=34, fontWeight=700, color="#fff").encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["healthy"]})).mark_text(fontSize=12, dy=26, color="#8aa096").encode(text="t:N")
    bars = alt.Chart(cnt).mark_bar(cornerRadiusEnd=8, height=24).encode(
        y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelColor="#cfe0d6", labelFontSize=13, domain=False, ticks=False)),
        x=alt.X("Count:Q", title=None, axis=None), color=alt.Color("Color:N", scale=None), tooltip=["Class", "Count"])
    lbl = bars.mark_text(align="left", dx=6, color="#fff", fontWeight=700).encode(text="Count:Q")
    l, r = st.columns(2)
    l.altair_chart((donut + centre + sub).properties(height=300).configure(background="transparent")
                   .configure_view(stroke=None), use_container_width=True)
    r.altair_chart((bars + lbl).properties(height=300).configure(background="transparent")
                   .configure_view(stroke=None), use_container_width=True)

    st.dataframe(df_all, hide_index=True, use_container_width=True,
                 column_config={"Confidence": st.column_config.ProgressColumn(
                     "Confidence", min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇️  Download field report (.csv)", df_all.to_csv(index=False), "padiscan_field.csv")

# =====================================================================
# Model insights
# =====================================================================
else:
    stat_tiles()
    l, r = st.columns([1.1, 1], gap="large")
    with l:
        st.markdown("""<div class="glass"><div class="sec">Pipeline</div>
          <div class="step"><div class="n">1</div><div class="t"><b>Field images</b> — RiceLeafDisease-BD5, smartphone photos from real paddy fields, expert-verified.</div></div>
          <div class="step"><div class="n">2</div><div class="t"><b>Leakage-safe split</b> — near-duplicates grouped so the same leaf never appears in both train and test.</div></div>
          <div class="step"><div class="n">3</div><div class="t"><b>Transfer learning</b> — EfficientNetB0 (ImageNet), frozen then fine-tuned, with augmentation & class weights.</div></div>
          <div class="step"><div class="n">4</div><div class="t"><b>Robust evaluation</b> — 5-fold Stratified Group K-Fold + untouched hold-out test set.</div></div>
          <div class="step"><div class="n">5</div><div class="t"><b>Explainable AI</b> — Grad-CAM shows which regions drive each decision.</div></div>
        </div>""", unsafe_allow_html=True)
    with r:
        if Path(CONFUSION_MATRIX_IMG).exists():
            st.markdown('<div class="sec">Confusion matrix · test set</div>', unsafe_allow_html=True)
            st.image(CONFUSION_MATRIX_IMG, use_container_width=True)
        else:
            st.markdown(f'<div class="note">Save your test-set confusion matrix as <code>{CONFUSION_MATRIX_IMG}</code> to show it here.</div>',
                        unsafe_allow_html=True)
        st.markdown(f"""<div class="glass" style="margin-top:1rem"><div class="sec">Model card</div>
          <div class="kv"><b>Architecture:</b> EfficientNetB0 (≈4M params)</div>
          <div class="kv"><b>Input:</b> {IMG_SIZE}×{IMG_SIZE} RGB</div>
          <div class="kv"><b>Classes:</b> {", ".join(class_names)}</div>
          <div class="kv"><b>Framework:</b> TensorFlow {tf.__version__}</div>
          <div class="kv"><b>Limitations:</b> trained on Bangladesh field images; one disease per leaf; may drop on other varieties, lighting or mixed infections.</div>
        </div>""", unsafe_allow_html=True)

st.markdown(f'<div class="footer">{APP_NAME} · Final Year Project · Universiti Sains Malaysia · '
            'Decision support only — confirm with an agricultural expert.</div>', unsafe_allow_html=True)