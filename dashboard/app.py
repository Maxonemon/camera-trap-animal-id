"""
Who is in the photo? — dashboard (CS-4212 DL capstone, Mouhamadou Maguette Sall)

What it does:
  1. You upload one or many camera-trap photos.
  2. The trained model (model.onnx) says: empty, or one of 10 animals, with how sure it is.
  3. If the model is sure enough (confidence >= threshold), the label is saved automatically.
     If not, the photo is sent to a human.

How to run it (on any laptop, no GPU, no internet needed after install):
  pip install streamlit onnxruntime pillow numpy pandas
  streamlit run app.py
model.onnx and config.json are written to this folder by code.py (python code.py).
"""
import json, os, io
import numpy as np
import pandas as pd
import onnxruntime as ort
import streamlit as st
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"buffalo": "Buffalo", "elephant": "Elephant", "empty": "Empty (no animal)",
         "gazellegrants": "Grant's gazelle", "gazellethomsons": "Thomson's gazelle", "giraffe": "Giraffe",
         "hartebeest": "Hartebeest", "impala": "Impala", "warthog": "Warthog", "wildebeest": "Wildebeest", "zebra": "Zebra"}


@st.cache_resource
def load_model():
    cfg = json.load(open(os.path.join(HERE, "config.json")))
    sess = ort.InferenceSession(os.path.join(HERE, "model.onnx"), providers=["CPUExecutionProvider"])
    return cfg, sess


def prepare(img, cfg):
    # the SAME steps as in training: short side 256 -> cut the banner -> centre 224 x 224 -> normalize
    img = img.convert("RGB")
    w, h = img.size
    scale = 256 / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)))
    w, h = img.size
    img = img.crop((0, 0, w, h - cfg["banner"]))
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(cfg["mean"], dtype=np.float32)) / np.array(cfg["std"], dtype=np.float32)
    return x.transpose(2, 0, 1)[None]          # shape (1, 3, 224, 224)


def predict(img, cfg, sess):
    scores = sess.run(None, {"photo": prepare(img, cfg)})[0][0]
    prob = np.exp(scores - scores.max()); prob = prob / prob.sum()     # softmax: scores -> probabilities
    top = np.argsort(-prob)[:3]
    return [(cfg["classes"][i], float(prob[i])) for i in top]


st.set_page_config(page_title="Who is in the photo?", page_icon="🦓", layout="wide")
st.title("Who is in the photo?")
st.caption("Camera-trap photo identification · Snapshot Serengeti · CS-4212 Deep Learning capstone")

try:
    cfg, sess = load_model()
except Exception as e:
    st.error(f"Put model.onnx and config.json next to app.py. ({e})")
    st.stop()

with st.sidebar:
    st.header("Settings")
    th = st.slider("Confidence needed to save a label automatically", 0.50, 1.00, float(cfg["threshold"]), 0.01,
                   help="Chosen on the validation photos so that saved labels are 96.6% correct (volunteer level).")
    st.markdown(f"**Model:** {cfg['model']}")
    st.markdown(f"**Classes:** empty + 10 animals")
    st.markdown("Photos below the threshold are **sent to a human**.")

files = st.file_uploader("Upload camera-trap photos (JPG or PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
if not files:
    st.info("Upload one or more photos to start.")
    st.stop()

rows = []
for f in files:
    img = Image.open(io.BytesIO(f.read()))
    top = predict(img, cfg, sess)
    label, conf = top[0]
    auto = conf >= th
    rows.append({"photo": f.name, "answer": NAMES.get(label, label), "confidence": round(conf, 3),
                 "decision": "saved automatically" if auto else "send to a human"})
    with st.container(border=True):
        c1, c2 = st.columns([1, 1])
        c1.image(img, use_container_width=True, caption=f.name)
        with c2:
            if auto:
                st.success(f"**{NAMES.get(label, label)}** — saved automatically ({conf:.0%} sure)")
            else:
                st.warning(f"Not sure ({conf:.0%}) — **send to a human**. Best guess: {NAMES.get(label, label)}")
            st.markdown("**3 most likely answers**")
            for name, p in top:
                st.progress(p, text=f"{NAMES.get(name, name)}: {p:.0%}")

df = pd.DataFrame(rows)
st.subheader("Summary")
n_auto = (df["decision"] == "saved automatically").sum()
m1, m2, m3 = st.columns(3)
m1.metric("Photos", len(df))
m2.metric("Saved automatically (work saved)", f"{n_auto} ({n_auto / len(df):.0%})")
m3.metric("Sent to a human", len(df) - n_auto)
st.dataframe(df, use_container_width=True, hide_index=True)
st.download_button("Download the results (CSV)", df.to_csv(index=False), "results.csv", "text/csv")
