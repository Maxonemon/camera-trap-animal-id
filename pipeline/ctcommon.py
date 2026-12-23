"""
Shared helpers for the 4-stage camera-trap pipeline (Serengeti capstone -> Niokolo-Koba tool).
Mouhamadou Maguette Sall, CS-4212

Used by stage1_megadetector_crops.py, stage2_split_balance.py, stage3_train_classifier.py, stage4_inference.py.
Named "ctcommon" (not "common"/"code") so it never hides a Python standard module.
"""
import os, sys, json, subprocess

import numpy as np
from PIL import Image

# The 11 answers of the Serengeti subset (data/subset.csv made by code.py). "empty" = no animal.
CLASSES = ["buffalo", "elephant", "empty", "gazellegrants", "gazellethomsons", "giraffe",
           "hartebeest", "impala", "warthog", "wildebeest", "zebra"]
ANIMALS = [c for c in CLASSES if c != "empty"]

# Crop settings (same as experiments/exp2_two_stage.py, which got test macro-F1 0.905 with the crop + full mix)
PAD = 0.15                 # box + 15% on each side, then made square -> legs, horns, tails are not cut off
CROP_SIZE = 256            # saved crops are 256 x 256 RGB
SERENGETI_BANNER = 22 / 256  # Serengeti photos have a black info banner at the bottom (22 px of 256)


class Logger:
    """print() that also appends to a log file (so a Colab disconnect does not lose the history)."""
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def cut_crop(img, bbox, banner_frac=0.0, pad=PAD, size=CROP_SIZE):
    """bbox = [x, y, w, h] as fractions of the photo (MegaDetector format).
    Returns a square size x size crop: the box plus `pad` on each side. Parts outside the photo are black.
    banner_frac > 0: the bottom part of the photo (camera info banner) is blacked out so the model can't read it."""
    W, H = img.size
    x, y, w, h = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    y_max = H * (1 - banner_frac)
    h = max(1.0, min(y + h, y_max) - y)
    side = max(w, h) * (1 + 2 * pad)
    cx, cy = x + w / 2, y + h / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    crop = img.crop(box)
    if banner_frac > 0:
        bottom = round(y_max) - box[1]
        if bottom < crop.size[1]:
            crop.paste((0, 0, 0), (0, max(0, bottom), crop.size[0], crop.size[1]))
    return crop.resize((size, size), Image.BILINEAR)


def run_megadetector(folder, out_json, log=print, model=None):
    """MegaDetector v5a on every photo in `folder`, through Google's `speciesnet` package (pip install speciesnet).
    Detector only: no species answer, just boxes labelled animal / human / vehicle with a confidence.
    This is the same call that ran on all 59,973 photos in exp2 (Kaggle T4: ~0.4 s per full-size photo).
    model: a local copy of the SpeciesNet model folder (needed offline, or on Kaggle where /kaggle/input is read-only).
           Default: env SN_MODEL, else the package downloads it from Kaggle the first time (needs internet once)."""
    cmd = [sys.executable, "-m", "speciesnet.scripts.run_model", "--folders", folder,
           "--predictions_json", out_json, "--detector_only", "--noprogress_bars"]
    model = model or os.environ.get("SN_MODEL")
    if model:
        cmd += ["--model", model]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd="/tmp" if os.path.isdir("/tmp") else None)
    if r.returncode != 0 or not os.path.exists(out_json):
        log("MegaDetector FAILED:\n" + r.stdout[-3000:] + "\n" + r.stderr[-3000:])
        raise RuntimeError("MegaDetector failed (see log)")
    return {os.path.basename(p["filepath"]): p for p in json.load(open(out_json))["predictions"]}


def detections(pred, min_conf):
    """Boxes of one photo from the MegaDetector output, best first. Each: dict(label, conf, bbox)."""
    out = [{"label": d.get("label", "animal"), "conf": float(d["conf"]), "bbox": [float(v) for v in d["bbox"]]}
           for d in pred.get("detections", []) if float(d["conf"]) >= min_conf]
    return sorted(out, key=lambda d: -d["conf"])


def macro_f1(y, p, n=len(CLASSES)):
    """Macro-F1 and per-class F1 / precision / recall. y, p = integer class ids (p = -1 means 'no valid answer')."""
    y, p = np.asarray(y), np.asarray(p)
    cm = np.zeros((n, n), dtype=int)
    ok = p >= 0
    np.add.at(cm, (y[ok], p[ok]), 1)
    rec = np.diag(cm) / np.maximum(np.bincount(y, minlength=n), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    present = np.bincount(y, minlength=n) > 0          # classes missing from y are not averaged
    return float(f1[present].mean()), f1, prec, rec, cm
