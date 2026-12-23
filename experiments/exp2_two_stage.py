"""
Two-stage pipeline for the Serengeti capstone (CS-4212) - Mouhamadou Maguette Sall

IDEA
    Stage 1: MegaDetector (MDv5a) looks at the FULL-SIZE photo (2048 x 1536) and draws boxes around animals.
             No box above a threshold  ->  the photo is "empty".
    Stage 2: a ResNet-50 looks only at the animal (the crop inside the box) and says which of the 10 animals it is.

    Why: in the old pipeline the photo is shrunk to 341 x 256 and the centre 224 x 224 is kept, so far / small
    animals become a few pixels and animals at the side are cut away. These were the main mistakes.

WHAT IS COMPARED (all on the same test cameras, never seen in training, same 11 answers, macro-F1 = main score)
    A   full photo         : the old M2 ResNet-50 (report: macro-F1 0.780). Its scores are recomputed here.
    B   crop only          : MegaDetector decides empty, the crop classifier decides the animal.
    C1  MD + full photo    : MegaDetector decides empty, the old full-photo model decides the animal.
    C2  MD + crop + full   : MegaDetector decides empty, the animal = weighted mix of crop and full-photo scores.
    D1  SpeciesNet         : Google's ready-made model (MegaDetector + species classifier), no training on our data.
    D2  SpeciesNet closed  : the same, but forced to choose only among our 10 animals.
    The MegaDetector threshold and the mixing weight are chosen on VALIDATION, then used once on TEST.

HOW TO RUN (Google Colab with a T4 GPU; this file sits in capstone/experiments/)
    pip install speciesnet onnxruntime
    python experiments/exp2_two_stage.py --quick                       # small test run (66 photos), about 10 minutes
    python experiments/exp2_two_stage.py                               # everything, about 4 to 5 hours on a T4
    python experiments/exp2_two_stage.py --work /content/drive/MyDrive/dl-capstone/two_stage   # keep results on Google Drive
    If it stops (Colab disconnects), run the same command again: it continues where it stopped.

NEEDS (made by code.py, steps 1-2):  data/subset.csv, data/failed.csv
    and, for A / C1 / C2, the old full-photo model: outputs/models/M2_resnet50.pt  (or dashboard/model.onnx)
"""
import os, io, sys, json, time, zipfile, shutil, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
CAPSTONE = BASE if os.path.exists(os.path.join(BASE, "code.py")) else os.path.dirname(BASE)   # folder of code.py
SEED = 42
CHUNK = 1000              # photos downloaded + detected at a time (then the big originals are deleted)
N_THREADS = 32
CROP_MIN = 0.10           # boxes below this confidence are ignored completely
MAX_CROPS = 3             # at most 3 animals (boxes) per photo are used
PAD = 0.15                # crop = box + 15% on each side, made square (black outside the photo)
CROP_SIZE = 256           # crops are saved as 256 x 256
BANNER_FRAC = 22 / 256    # the camera banner at the bottom (22 px on the small photo) is never part of a crop
BATCH = 64
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BASELINE_F1 = 0.780       # M2 ResNet-50, full photo, report
CLASSES = ["buffalo", "elephant", "empty", "gazellegrants", "gazellethomsons", "giraffe",
           "hartebeest", "impala", "warthog", "wildebeest", "zebra"]
ANIMALS = [c for c in CLASSES if c != "empty"]
E = CLASSES.index("empty")

# SpeciesNet answers with a full name like "...;bovidae;connochaetes;taurinus;blue wildebeest".
# We look for these words (genus or genus;species) to turn it into one of our 10 animals.
SPECIESNET_MAP = {"syncerus;caffer": "buffalo", "loxodonta": "elephant", "nanger;granti": "gazellegrants",
                  "gazella;granti": "gazellegrants", "eudorcas;thomsonii": "gazellethomsons",
                  "gazella;thomsonii": "gazellethomsons", "giraffa": "giraffe", "alcelaphus": "hartebeest",
                  "aepyceros": "impala", "phacochoerus": "warthog", "connochaetes": "wildebeest",
                  "equus;quagga": "zebra", "equus;burchellii": "zebra"}


def speciesnet_to_class(label):
    """SpeciesNet label -> one of our 11 answers, or None if it is something else (another animal, 'animal', 'mammal'...)."""
    s = str(label).lower()
    if s.endswith(";blank") or s.split(";")[-1] in ("blank", "empty"):
        return "empty"
    for key, cls in SPECIESNET_MAP.items():
        if ";" + key + ";" in s + ";":
            return cls
    return None


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
class Logger:
    def __init__(self, path):
        self.path = path
    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def scores(y, p, night=None):
    """accuracy, macro-F1 (main score), animals found, empty precision/recall, recall per class."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    ok = p >= 0                                          # -1 = an answer outside our 11 (always wrong)
    np.add.at(cm, (y[ok], p[ok]), 1)
    recall = np.diag(cm) / np.maximum(np.bincount(y, minlength=n), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    animal = y != E
    out = {"acc": float((y == p).mean()), "macro_f1": float(f1.mean()),
           "animals_found": float((p[animal] != E).mean()) if animal.any() else float("nan"),
           "empty_precision": float(precision[E]), "empty_recall": float(recall[E]),
           "recall": dict(zip(CLASSES, recall.round(3).tolist())), "cm": cm}
    if night is not None:
        night = np.asarray(night, dtype=bool)
        out["day_acc"] = float((y[~night] == p[~night]).mean()) if (~night).any() else float("nan")
        out["night_acc"] = float((y[night] == p[night]).mean()) if night.any() else float("nan")
    return out


def download_original(url, path):
    """Download one FULL-SIZE photo (about 650 KB). Try 3 times."""
    if os.path.exists(path):
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 1000:
                with open(path + ".tmp", "wb") as f:
                    f.write(r.content)
                os.replace(path + ".tmp", path)
                return True
        except Exception:
            pass
    return False


def cut_crop(img, bbox):
    """bbox = [x, y, w, h] as fractions of the photo (MegaDetector format). Returns a square 256 x 256 crop."""
    W, H = img.size
    x, y, w, h = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    y_max = H * (1 - BANNER_FRAC)                       # never include the banner
    h = max(1.0, min(y + h, y_max) - y)
    side = max(w, h) * (1 + 2 * PAD)
    cx, cy = x + w / 2, y + h / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    crop = img.crop(box)                                # parts outside the photo become black
    bottom = round(y_max) - box[1]                      # also black-out any banner pixels inside the square
    if bottom < crop.size[1]:
        crop.paste((0, 0, 0), (0, max(0, bottom), crop.size[0], crop.size[1]))
    return crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)


def run_speciesnet(folder, out_json, detector_only, log):
    """Run SpeciesNet on a folder. Detector only = only MegaDetector (fast). Otherwise detector + classifier."""
    cmd = [sys.executable, "-m", "speciesnet.scripts.run_model", "--folders", folder,
           "--predictions_json", out_json, "--country", "TZA", "--noprogress_bars"]
    cmd.append("--detector_only" if detector_only else "--nodetector_only")
    if not detector_only:
        cmd += ["--max_classifications_per_detection", "5"]     # keep the top-5 animals of each box
    if os.environ.get("SN_MODEL"):                              # local (writable) copy of the model folder, e.g. on Kaggle
        cmd += ["--model", os.environ["SN_MODEL"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_json):
        log("SpeciesNet FAILED:\n" + r.stdout[-3000:] + "\n" + r.stderr[-3000:])
        raise RuntimeError("SpeciesNet failed (see log)")


# ---------------------------------------------------------------------
# STEP 1: download originals in chunks, run MegaDetector (+ SpeciesNet on test), save crops
# ---------------------------------------------------------------------
def detect_all(sub, work, scratch, log):
    chunks_dir = os.path.join(work, "chunks"); os.makedirs(chunks_dir, exist_ok=True)
    # test photos get the full SpeciesNet run, the others only the detector -> make chunks per split
    sub = sub.sort_values(["split", "file"]).reset_index(drop=True)
    jobs = []
    for split, g in sub.groupby("split", sort=False):
        for i in range(0, len(g), CHUNK):
            jobs.append((f"{split}_{i // CHUNK:03d}", split, g.iloc[i:i + CHUNK]))
    log(f"\n===== Step 1: MegaDetector on full-size photos | {len(sub):,} photos | {len(jobs)} chunks of {CHUNK} =====")
    for name, split, g in jobs:
        done = os.path.join(chunks_dir, name + ".done")
        if os.path.exists(done):
            continue
        t0 = time.time()
        tmp = os.path.join(scratch, "originals", name); os.makedirs(tmp, exist_ok=True)
        paths = [os.path.join(tmp, f) for f in g["file"]]
        with ThreadPoolExecutor(N_THREADS) as pool:
            ok = list(pool.map(download_original, g["url"], paths))
        t1 = time.time()
        pred_json = os.path.join(scratch, name + "_speciesnet.json")
        run_speciesnet(tmp, pred_json, detector_only=(split != "test"), log=log)
        preds = {os.path.basename(p["filepath"]): p for p in json.load(open(pred_json))["predictions"]}
        rows, crop_zip = [], os.path.join(chunks_dir, name + "_crops.zip")
        with zipfile.ZipFile(crop_zip + ".tmp", "w", zipfile.ZIP_STORED) as z:
            for (_, r), path, good in zip(g.iterrows(), paths, ok):
                p = preds.get(r["file"], {})
                dets = [d for d in p.get("detections", []) if d.get("label") == "animal"]
                dets = sorted(dets, key=lambda d: -d["conf"])
                # SpeciesNet 5 gives one answer per box. Boxes below 0.1 are not classified.
                # Photo answer = the answer of the most sure classified box; no classified box = blank.
                sn = [d for d in dets if "processed_classification" in d]
                row = {"file": r["file"], "downloaded": bool(good), "md_failed": bool(good and (p.get("failures") or not p)),
                       "n_boxes": len(dets), "max_conf": dets[0]["conf"] if dets else 0.0,
                       "boxes": json.dumps([[round(v, 4) for v in d["bbox"]] + [round(d["conf"], 4)] for d in dets[:10]]),
                       "sn_label": (sn[0]["processed_classification"]["class"] if sn else ";blank") if split == "test" else "",
                       "sn_score": sn[0]["processed_classification"]["score"] if sn else np.nan,
                       "sn_top5": json.dumps([[d["conf"], d["raw_classifications"]["classes"], d["raw_classifications"]["scores"]]
                                              for d in sn[:MAX_CROPS] if "raw_classifications" in d]), "crops": ""}
                use = [d for d in dets if d["conf"] >= CROP_MIN][:MAX_CROPS]
                if good and use:
                    img = Image.open(path).convert("RGB")
                    names = []
                    for k, d in enumerate(use):
                        buf = io.BytesIO()
                        cut_crop(img, d["bbox"]).save(buf, "JPEG", quality=90)
                        cname = r["file"].replace(".jpg", f"_c{k}.jpg")
                        z.writestr(cname, buf.getvalue()); names.append(f"{cname}:{d['conf']:.4f}")
                    row["crops"] = ";".join(names)
                rows.append(row)
        os.replace(crop_zip + ".tmp", crop_zip)
        pd.DataFrame(rows).to_csv(os.path.join(chunks_dir, name + "_dets.csv"), index=False)
        shutil.rmtree(tmp, ignore_errors=True)
        open(done, "w").write("ok")
        log(f"chunk {name}: {sum(ok)}/{len(g)} downloaded ({t1 - t0:.0f} s) | detection {time.time() - t1:.0f} s | "
            f"with a box >= 0.2: {np.mean([x['max_conf'] >= 0.2 for x in rows]):.1%}")
    dets = pd.concat([pd.read_csv(os.path.join(chunks_dir, n + "_dets.csv")) for n, _, _ in jobs], ignore_index=True)
    # unzip all crops to the fast local disk for training
    crop_dir = os.path.join(scratch, "crops"); os.makedirs(crop_dir, exist_ok=True)
    for n, _, _ in jobs:
        marker = os.path.join(crop_dir, "." + n)
        if not os.path.exists(marker):
            with zipfile.ZipFile(os.path.join(chunks_dir, n + "_crops.zip")) as z:
                z.extractall(crop_dir)
            open(marker, "w").write("ok")
    return dets, crop_dir


# ---------------------------------------------------------------------
# STEP 3: the crop classifier (ResNet-50, same recipe as M2, but on crops)
# ---------------------------------------------------------------------
crop_train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
                                    transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2),
                                    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
crop_eval_tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Files(Dataset):
    def __init__(self, paths, ys, tf):
        self.paths, self.ys, self.tf = list(paths), list(ys), tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.ys[i]


def crop_table(data, crop_dir):
    """One row per crop: photo file, crop path, box confidence, label."""
    rows = []
    for _, r in data.iterrows():
        if isinstance(r["crops"], str) and r["crops"]:
            for item in r["crops"].split(";"):
                name, conf = item.rsplit(":", 1)
                rows.append({"file": r["file"], "crop": os.path.join(crop_dir, name), "conf": float(conf),
                             "label": r["label"], "split": r["split"]})
    return pd.DataFrame(rows, columns=["file", "crop", "conf", "label", "split"])


def predict_probs(model, paths, tf, device, workers, n_out):
    if len(paths) == 0:
        return np.zeros((0, n_out), dtype=np.float32)
    dl = DataLoader(Files(paths, [0] * len(paths), tf), batch_size=BATCH, num_workers=workers, pin_memory=device == "cuda")
    model.to(device).eval(); out = []
    with torch.no_grad():
        for x, _ in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out.append(model(x.to(device)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def photo_crop_probs(crops, probs, files):
    """Mix the crops of each photo into one score per animal (weighted by box confidence)."""
    c = crops.assign(i=range(len(crops)))
    out = np.full((len(files), len(ANIMALS)), np.nan, dtype=np.float32)
    pos = {f: k for k, f in enumerate(files)}
    for f, g in c.groupby("file"):
        if f in pos:
            w = g["conf"].values[:, None]
            out[pos[f]] = (probs[g["i"].values] * w).sum(0) / w.sum()
    return out


def train_crop_model(crops, device, workers, epochs, work, log, val_eval):
    path, resume, done = [os.path.join(work, "crop_resnet50" + e) for e in [".pt", "_resume.pt", ".done"]]
    torch.manual_seed(SEED)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(ANIMALS))
    model.to(device)
    if os.path.exists(done):
        model.load_state_dict(torch.load(path, map_location=device)); log("crop model: already trained, loaded")
        return model
    tr = crops[(crops["split"] == "train") & (crops["label"] != "empty") & (crops["conf"] >= 0.2)]
    a2i = {a: i for i, a in enumerate(ANIMALS)}
    counts = tr["label"].value_counts().reindex(ANIMALS).fillna(1).values
    w = torch.tensor(counts.sum() / (len(ANIMALS) * counts), dtype=torch.float32, device=device)
    dl = DataLoader(Files(tr["crop"], [a2i[l] for l in tr["label"]], crop_train_tf), batch_size=BATCH, shuffle=True,
                    num_workers=workers, pin_memory=device == "cuda", drop_last=len(tr) > BATCH)
    log(f"\n===== Step 3: crop classifier ResNet-50 | {len(tr):,} training crops (boxes >= 0.2, animal photos only) =====")
    log("training crops per animal:", tr["label"].value_counts().to_dict())
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best, bad, start = -1.0, 0, 1
    if os.path.exists(resume):
        r = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); best, bad, start = r["best"], r["bad"], r["ep"] + 1
    for ep in range(start, epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        f1 = val_eval(model)                         # photo-level val macro-F1 (MD threshold 0.2)
        log(f"crop model epoch {ep}: train loss {tot / max(n, 1):.3f} | val macro-F1 (photo level, 11 answers) {f1:.3f} | {time.time() - t0:.0f} s")
        if f1 > best:
            best, bad = f1, 0; torch.save(model.state_dict(), path)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best, "bad": bad}, resume)
        if bad >= 3:
            log("crop model: early stopping"); break
    model.load_state_dict(torch.load(path, map_location=device))
    if os.path.exists(resume):
        os.remove(resume)
    open(done, "w").write(f"best val macro-F1 {best:.3f}")
    return model


# ---------------------------------------------------------------------
# The old full-photo model (A): recompute its 11 scores per photo
# ---------------------------------------------------------------------
def full_photo_probs(data, photos_dir, device, workers, log, full_model=None, full_size=None):
    """Returns 11 scores per photo from a full-photo ResNet-50.
    Default: the old M2 (224 centre crop, as in code.py). With --full_model: another ResNet-50, e.g. the
    full-frame model B of the input experiment (photo resized to --full_size, e.g. 234,341)."""
    banner = 22
    cut = transforms.Lambda(lambda im: im.crop((0, 0, im.size[0], im.size[1] - banner)))
    shape = transforms.Resize(full_size) if full_size else transforms.CenterCrop(224)
    tf = transforms.Compose([cut, shape, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    paths = [os.path.join(photos_dir, f) for f in data["file"]]
    pt = full_model or os.path.join(CAPSTONE, "outputs", "models", "M2_resnet50.pt")
    onnx_path = os.path.join(CAPSTONE, "dashboard", "model.onnx")
    if os.path.exists(pt):
        m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        m.load_state_dict(torch.load(pt, map_location="cpu"))
        log(f"full-photo model: {pt}")
        return predict_probs(m, paths, tf, device, workers, len(CLASSES))
    if os.path.exists(onnx_path):
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_path, providers=prov)
        name = sess.get_inputs()[0].name
        log(f"full-photo model: {onnx_path} (ONNX)")
        dl = DataLoader(Files(paths, [0] * len(paths), tf), batch_size=32, num_workers=workers)
        out = []
        for x, _ in dl:
            s = sess.run(None, {name: x.numpy()})[0]
            s = np.exp(s - s.max(1, keepdims=True)); out.append(s / s.sum(1, keepdims=True))
        return np.concatenate(out)
    log("full-photo model NOT FOUND (outputs/models/M2_resnet50.pt or dashboard/model.onnx): A, C1, C2 skipped")
    return None


# ---------------------------------------------------------------------
# Decisions for each method -> 11 answers per photo
# ---------------------------------------------------------------------
def decide(max_conf, animal_probs, t):
    """MegaDetector says empty if no box >= t; otherwise the animal with the highest score."""
    pred = np.full(len(max_conf), E)
    has = (max_conf >= t) & ~np.isnan(animal_probs).any(1)
    idx = np.nan_to_num(animal_probs).argmax(1)
    pred[has] = [CLASSES.index(ANIMALS[i]) for i in idx[has]]
    return pred


def full_animals(full):
    """Full-photo scores of the 10 animals only (empty removed, sums to 1)."""
    a = full[:, [CLASSES.index(c) for c in ANIMALS]]
    return a / np.maximum(a.sum(1, keepdims=True), 1e-9)


def speciesnet_closed(row):
    """Choose among our 10 animals using SpeciesNet's top-5 list of each box (weighted by box confidence).
    blank -> empty; nothing matching -> its own answer."""
    if speciesnet_to_class(row["sn_label"]) == "empty":
        return E
    try:
        boxes = json.loads(row["sn_top5"]) if isinstance(row["sn_top5"], str) else []
    except Exception:
        boxes = []
    total = {}
    for conf, labels, scs in boxes:
        for lab, sc in zip(labels, scs):
            c = speciesnet_to_class(lab)
            if c is not None and c != "empty":
                total[c] = total.get(c, 0.0) + conf * sc
    if total:
        return CLASSES.index(max(total, key=total.get))
    c = speciesnet_to_class(row["sn_label"])
    return CLASSES.index(c) if c else -1


# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small test run: 2 photos per class and split, 1 epoch")
    ap.add_argument("--work", default=os.path.join(CAPSTONE, "outputs", "two_stage"), help="results folder (can be on Google Drive)")
    ap.add_argument("--scratch", default="/tmp/two_stage", help="fast local disk for originals and crops")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--full_model", default=None, help="other full-photo ResNet-50 weights (.pt) for A / C1 / C2")
    ap.add_argument("--full_size", default=None, help="with --full_model: resize the photo (banner cut) to H,W, e.g. 234,341")
    args = ap.parse_args()
    tag = "_quick" if args.quick else ""
    work, scratch = args.work + tag, args.scratch + tag
    os.makedirs(work, exist_ok=True); os.makedirs(scratch, exist_ok=True)
    log = Logger(os.path.join(work, "log.txt"))
    np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = min(4, os.cpu_count() or 1)
    log(f"\n######## two_stage.py started {time.strftime('%Y-%m-%d %H:%M')} | quick={args.quick} | device={device} ########")

    # ===== STEP 0: the same photos as code.py =====
    data_dir = os.path.join(CAPSTONE, "data")
    sub = pd.read_csv(os.path.join(data_dir, "subset.csv"))
    failed_path = os.path.join(data_dir, "failed.csv")
    if os.path.exists(failed_path):
        sub = sub[~sub["file"].isin(pd.read_csv(failed_path)["file"])]
    if args.quick:
        sub = sub.groupby(["split", "label"]).head(2)
    sub = sub.reset_index(drop=True)
    log("photos per split:", sub["split"].value_counts().to_dict())

    # ===== STEP 1: MegaDetector (+ SpeciesNet on test) =====
    dets, crop_dir = detect_all(sub, work, scratch, log)
    data = sub.merge(dets, on="file", how="left")
    data = data[data["downloaded"] == True].reset_index(drop=True)
    data["y"] = data["label"].map(CLASSES.index)
    ann = os.path.join(data_dir, "SnapshotSerengeti_v2_1_annotations.csv")
    if os.path.exists(ann):                       # night = 19:00 to 06:59 (same rule as code.py)
        t = pd.read_csv(ann, usecols=["capture_id", "capture_time_local"]).drop_duplicates("capture_id")
        data = data.merge(t, on="capture_id", how="left")
        hour = pd.to_datetime(data["capture_time_local"], format="%H:%M:%S", errors="coerce").dt.hour
        data["night"] = (hour >= 19) | (hour < 7)
    else:
        data["night"] = False
    data.to_csv(os.path.join(work, "photos_with_boxes.csv"), index=False)

    # ===== STEP 2: how good is MegaDetector alone at "empty or not"? =====
    log("\n===== Step 2: MegaDetector alone, empty vs animal =====")
    md_rows = []
    for s in ["val", "test"]:
        d = data[data["split"] == s]
        for t in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
            animal_true, animal_pred = d["label"] != "empty", d["max_conf"] >= t
            md_rows.append({"split": s, "threshold": t, "animals_found": animal_pred[animal_true].mean(),
                            "empties_kept_empty": (~animal_pred[~animal_true]).mean(),
                            "accuracy_empty_vs_animal": (animal_true == animal_pred).mean()})
    md = pd.DataFrame(md_rows).round(3); md.to_csv(os.path.join(work, "md_empty_vs_animal.csv"), index=False)
    log(md.to_string(index=False))

    # ===== STEP 3: crop classifier =====
    crops = crop_table(data, crop_dir)
    val, test = data[data["split"] == "val"].reset_index(drop=True), data[data["split"] == "test"].reset_index(drop=True)
    cv, ct = crops[crops["file"].isin(val["file"])].reset_index(drop=True), crops[crops["file"].isin(test["file"])].reset_index(drop=True)

    def val_eval(model):
        pr = photo_crop_probs(cv, predict_probs(model, cv["crop"], crop_eval_tf, device, workers, len(ANIMALS)), val["file"].tolist())
        return scores(val["y"], decide(val["max_conf"].values, pr, 0.2))["macro_f1"]

    cmodel = train_crop_model(crops, device, workers, 1 if args.quick else args.epochs, work, log, val_eval)
    crop_val = photo_crop_probs(cv, predict_probs(cmodel, cv["crop"], crop_eval_tf, device, workers, len(ANIMALS)), val["file"].tolist())
    crop_test = photo_crop_probs(ct, predict_probs(cmodel, ct["crop"], crop_eval_tf, device, workers, len(ANIMALS)), test["file"].tolist())

    # ===== STEP 4: full-photo model scores (A) =====
    photos_dir = os.path.join(data_dir, "photos_quick" if args.quick else "photos")
    if args.quick and not os.path.isdir(photos_dir):
        photos_dir = os.path.join(data_dir, "photos")
    full_val = full_test = None
    have = np.array([os.path.exists(os.path.join(photos_dir, f)) for f in data["file"]])
    if have.mean() > 0.99:
        if not have.all():                      # e.g. the 26 photos that failed to download in code.py
            log(f"{(~have).sum()} photos have no small copy in {photos_dir}: removed from val/test for every method")
            data = data[have].reset_index(drop=True)
            val, test = data[data["split"] == "val"].reset_index(drop=True), data[data["split"] == "test"].reset_index(drop=True)
            crop_val = photo_crop_probs(cv, predict_probs(cmodel, cv["crop"], crop_eval_tf, device, workers, len(ANIMALS)), val["file"].tolist())
            crop_test = photo_crop_probs(ct, predict_probs(cmodel, ct["crop"], crop_eval_tf, device, workers, len(ANIMALS)), test["file"].tolist())
        size = tuple(int(x) for x in args.full_size.split(",")) if args.full_size else None
        full_val = full_photo_probs(val, photos_dir, device, workers, log, args.full_model, size)
        full_test = full_photo_probs(test, photos_dir, device, workers, log, args.full_model, size) if full_val is not None else None
    else:
        log(f"small photos from code.py not found in {photos_dir}: A, C1, C2 skipped")

    # ===== STEP 5: choose thresholds on VALIDATION, then test once =====
    grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
    def best_t(animal_probs):
        f = [scores(val["y"], decide(val["max_conf"].values, animal_probs, t))["macro_f1"] for t in grid]
        return grid[int(np.argmax(f))], max(f)
    results, preds = [], {}
    def add(key, name, p_test, info=""):
        r = scores(test["y"], p_test, test["night"].values)
        results.append({"method": key, "name": name, "acc": r["acc"], "macro_f1": r["macro_f1"],
                        "vs_baseline": r["macro_f1"] - BASELINE_F1, "animals_found": r["animals_found"],
                        "empty_precision": r["empty_precision"], "empty_recall": r["empty_recall"],
                        "day_acc": r["day_acc"], "night_acc": r["night_acc"], "chosen_on_val": info})
        preds[key] = (p_test, r)
        log(f"{key:<4}{name:<34} macro-F1 {r['macro_f1']:.3f} ({r['macro_f1'] - BASELINE_F1:+.3f} vs 0.780) | acc {r['acc']:.3f} | "
            f"animals found {r['animals_found']:.3f} | {info}")
        log("     recall per class:", r["recall"])

    log("\n===== Step 5: results on TEST (46 cameras never seen) =====")
    if full_test is not None:
        add("A", "full photo (" + (os.path.basename(args.full_model) if args.full_model else "old M2 ResNet-50") + ")", full_test.argmax(1), "no threshold")
    t_b, _ = best_t(crop_val)
    add("B", "crop only (MD empty + crop model)", decide(test["max_conf"].values, crop_test, t_b), f"MD threshold {t_b}")
    if full_test is not None:
        fa_val, fa_test = full_animals(full_val), full_animals(full_test)
        t_c1, _ = best_t(fa_val)
        add("C1", "MD empty + full-photo animal", decide(test["max_conf"].values, fa_test, t_c1), f"MD threshold {t_c1}")
        best = (-1, None, None)
        for w in np.linspace(0, 1, 11):
            mv = np.where(np.isnan(crop_val), fa_val, w * crop_val + (1 - w) * fa_val)
            t, f = best_t(mv)
            if f > best[0]:
                best = (f, w, t)
        _, w, t = best
        mt = np.where(np.isnan(crop_test), fa_test, w * crop_test + (1 - w) * fa_test)
        add("C2", "MD empty + mix of crop and full", decide(test["max_conf"].values, mt, t), f"crop weight {w:.1f}, MD threshold {t}")
    if test["sn_label"].notna().any():
        d1 = np.array([CLASSES.index(c) if c else -1 for c in (speciesnet_to_class(l) for l in test["sn_label"])])
        log(f"SpeciesNet answers outside our 11 (counted as wrong): {np.mean(d1 < 0):.1%} | most common: "
            f"{test.loc[d1 < 0, 'sn_label'].astype(str).str.split(';').str[-1].value_counts().head(5).to_dict()}")
        add("D1", "SpeciesNet as it is (no training)", d1, "answers outside our 11 = wrong")
        d2 = test.apply(speciesnet_closed, axis=1).values
        add("D2", "SpeciesNet, only our 10 animals", d2, "top-5 list limited to our animals")

    res = pd.DataFrame(results).round(3)
    res.to_csv(os.path.join(work, "results_two_stage.csv"), index=False)
    pd.DataFrame({"file": test["file"], "true": test["label"], **{k: [CLASSES[i] if i >= 0 else "other" for i in p] for k, (p, _) in preds.items()}}
                 ).to_csv(os.path.join(work, "test_predictions.csv"), index=False)
    best_key = res.sort_values("macro_f1").iloc[-1]["method"]
    cm = preds[best_key][1]["cm"]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Greens")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=90)
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("model's answer"); ax.set_ylabel("true animal"); ax.set_title(f"{best_key}: confusion table (test)")
    plt.tight_layout(); plt.savefig(os.path.join(work, f"confusion_{best_key}.png"), dpi=80); plt.close()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(res["method"] + "  " + res["name"], res["macro_f1"], color="#7D8C82")
    ax.axvline(BASELINE_F1, color="#D9982B", linestyle="--", label="baseline 0.780 (report)")
    ax.set_xlim(0, 1); ax.set_xlabel("macro-F1 on test (new cameras)"); ax.legend(); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(os.path.join(work, "compare_methods.png"), dpi=90); plt.close()
    log("\n================ SUMMARY (test, macro-F1) ================")
    log(res[["method", "name", "macro_f1", "vs_baseline", "acc", "animals_found", "empty_recall", "night_acc"]].to_string(index=False))
    if args.quick:
        log("QUICK RUN: numbers mean nothing (few photos, 1 epoch). It only checks that every step works.")
    log(f"Outputs in {work}")


if __name__ == "__main__":
    main()
