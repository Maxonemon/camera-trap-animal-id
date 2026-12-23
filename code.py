"""
DL Capstone (CS-4212) - Who is in the photo?
Identify wild animals in African camera-trap photos (Snapshot Serengeti, Tanzania).
Mouhamadou Maguette Sall

HOW TO RUN
    pip install -r requirements.txt
    python code.py            # the full project (this is what the report shows)
    python code.py --quick    # a small test run (a few photos, 1 epoch) to check that everything works

WHAT IT DOES (everything, in this order)
    1. Downloads the label file and the camera split (links in dataset.csv)
    2. Cleans the labels and chooses 59,999 photos (seed 42, same choice every time)
    3. Downloads the photos and makes them small (short side 256 pixels)
    4. Looks at the data: counts, night photos, the camera banner (charts in outputs/)
    5. Prepares the photos for PyTorch (banner cut, crops, class weights)
    6. Trains and tests M1 small CNN, M2 ResNet-50, M3 Vision Transformer
    7. RQ2 known vs new cameras, RQ3 work saved + speed on CPU (ONNX)
    8. Looks at the mistakes, writes the dashboard files and outputs/results_summary.json

TIME: with one NVIDIA GPU (T4), about 3 to 5 hours (photo download about 1 to 2 hours, training about 2 hours).
      Without a GPU, training is VERY slow (many days). If it stops, run it again: it continues
      (photos already downloaded and models already trained are kept).

All outputs go to the folders next to this file:  data/ (downloads), outputs/ (log, charts, results, models),
dashboard/ (model.onnx + config.json for the Streamlit app).
"""
import os, io, gc, json, time, zipfile, argparse, traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image
import matplotlib
matplotlib.use("Agg")                     # save charts to files, no window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")             # downloads (labels, photos)
PHOTOS = os.path.join(DATA, "photos")
OUT = os.path.join(BASE, "outputs")           # log, charts, results, models
MODELS = os.path.join(OUT, "models")
RESULTS = os.path.join(OUT, "results")
DASH = os.path.join(BASE, "dashboard")
for d in [DATA, PHOTOS, OUT, MODELS, RESULTS, DASH]:
    os.makedirs(d, exist_ok=True)
LOG = os.path.join(OUT, "log.txt")

N_ANIMALS, MAX_PER_ANIMAL, N_EMPTY = 10, 5000, 10000
SEED = 42
SHORT_SIDE = 256          # photos are made small: short side = 256 pixels
N_THREADS = 32            # photos downloaded at the same time
BANNER = 22               # pixels cut at the bottom (camera banner)
BATCH = 64
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet values
TARGET = 0.966            # volunteers' accuracy (Norouzzadeh et al. 2018)
KNOWN_PER_CLASS = 300     # RQ2: extra photos from training cameras

# numbers written in the report, to compare at the end
REPORT = {"M1_small_cnn": {"acc": 0.509, "macro_f1": 0.482, "animals_found": 0.862},
          "M2_resnet50": {"acc": 0.778, "macro_f1": 0.780, "animals_found": 0.915},
          "M3_vit_b16": {"acc": 0.770, "macro_f1": 0.771, "animals_found": 0.901}}


def log(*args):
    """Print the text AND add it to outputs/log.txt."""
    text = " ".join(str(a) for a in args)
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def read_links():
    """dataset.csv holds the links to the data (the dataset is too big to submit)."""
    links = {"labels": "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-v-2-0/SnapshotSerengeti_S1-11_v2_1.csv.zip",
             "split": "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-v-2-0/SnapshotSerengetiSplits_v0.json",
             "photos": "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"}
    path = os.path.join(BASE, "dataset.csv")
    if os.path.exists(path):
        for _, r in pd.read_csv(path).iterrows():
            links[r["name"]] = r["url"]
    return links


def download_file(url, path):
    """Download a big file once (skip if it is already there)."""
    if os.path.exists(path):
        return
    log(f"Downloading {url} ...")
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, path)


def download_photo(url, out_path):
    """Download one photo, make it small, save it. Try 3 times. Skip if already there."""
    if os.path.exists(out_path):
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                continue
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            w, h = img.size
            scale = SHORT_SIDE / min(w, h)
            img = img.resize((round(w * scale), round(h * scale)))
            img.save(out_path + ".tmp.jpg", "JPEG", quality=90)
            os.replace(out_path + ".tmp.jpg", out_path)
            return True
        except Exception:
            pass
    return False


def clean_labels(ann_path):
    """Read the label file and clean it (same rules as the report, section 3.1)."""
    ann = pd.read_csv(ann_path, low_memory=False, usecols=["capture_id", "season", "site", "question__species"])
    ann = ann.rename(columns={"question__species": "label"})
    ann["label"] = ann["label"].astype(str).str.lower().str.strip()      # gazelleThomsons = gazellethomsons
    ann["label"] = ann["label"].replace({"blank": "empty"})
    ann = ann[(ann["label"] != "human") & (ann["label"] != "nan")]         # human photos were deleted
    n_labels = ann.groupby("capture_id")["label"].transform("nunique")
    return ann, ann[n_labels == 1].drop_duplicates("capture_id")          # keep events with one species


def middle_photo(img_df, ids):
    """For each event, the path of its middle photo."""
    img = img_df[img_df["capture_id"].isin(ids)]
    n = img.groupby("capture_id")["image_rank_in_capture"].transform("max")
    mid = img[img["image_rank_in_capture"] == (n + 1) // 2].drop_duplicates("capture_id")
    return mid[["capture_id", "image_path_rel"]]


# ---------------------------------------------------------------------
# Dataset, scores, training (used by all three models)
# ---------------------------------------------------------------------
class CutBanner:
    """Cut the bottom strip (brand, date, time) so the model cannot learn the camera from it."""
    def __call__(self, img):
        w, h = img.size
        return img.crop((0, 0, w, h - BANNER))


train_tf = transforms.Compose([CutBanner(), transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                               transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.2, contrast=0.2),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([CutBanner(), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class CameraTrapDataset(Dataset):
    def __init__(self, df, tf, c2i, folder):
        self.folder = folder
        self.files = df["file"].tolist()
        self.y = [c2i[l] for l in df["label"]]
        self.tf = tf
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        img = Image.open(os.path.join(self.folder, self.files[i])).convert("RGB")
        return self.tf(img), self.y[i]


def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """M1: 4 blocks of convolution + batch norm + ReLU + max-pool, trained from zero."""
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))
    def forward(self, x):
        return self.head(self.features(x))


class Trainer:
    def __init__(self, classes, loaders, class_w, device):
        self.classes, self.loaders, self.class_w, self.device = classes, loaders, class_w, device
        self.E = classes.index("empty")
        self.amp = device == "cuda"          # mixed precision only on an NVIDIA GPU

    def scores(self, y, p):
        y, p = np.asarray(y), np.asarray(p)
        n = len(self.classes)
        cm = np.zeros((n, n), dtype=int)
        for t, q in zip(y, p):
            cm[t, q] += 1
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
        animal = y != self.E
        return {"acc": float((y == p).mean()), "macro_f1": float(f1.mean()),
                "animals_found": float((p[animal] != self.E).mean()) if animal.any() else float("nan"),
                "recall": dict(zip(self.classes, recall.round(3).tolist())), "cm": cm}

    def predict(self, model, split):
        model.to(self.device).eval()
        ys, ps, confs = [], [], []
        with torch.no_grad():
            for x, y in self.loaders[split]:
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    out = model(x.to(self.device, non_blocking=True))
                conf, pred = out.float().softmax(dim=1).max(dim=1)
                ys += y.tolist(); ps += pred.cpu().tolist(); confs += conf.cpu().tolist()
        return np.array(ys), np.array(ps), np.array(confs)

    def train(self, name, model, epochs, lr, patience=3):
        """Train with early stopping on validation macro-F1. Saves after every epoch, so a stopped run continues."""
        path, resume, done = [os.path.join(MODELS, name + ext) for ext in [".pt", "_resume.pt", ".done"]]
        model = model.to(self.device)
        if os.path.exists(done) and os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=self.device))
            log(f"\n{name}: already trained, loaded from {path}")
            return model
        loss_fn = nn.CrossEntropyLoss(weight=self.class_w)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        best, bad, start = -1.0, 0, 1
        if os.path.exists(resume):
            r = torch.load(resume, map_location=self.device, weights_only=False)
            model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); scaler.load_state_dict(r["scaler"])
            best, bad, start = r["best"], r["bad"], r["ep"] + 1
            log(f"\n{name}: resuming after epoch {r['ep']}")
        log(f"\n===== Training {name} | epochs {start} to {epochs} | learning rate {lr} | device {self.device} =====")
        for ep in range(start, epochs + 1):
            model.train(); t0 = time.time(); total, n = 0.0, 0
            for x, y in self.loaders["train"]:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                opt.zero_grad()
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                total += loss.item() * len(y); n += len(y)
            y, p, _ = self.predict(model, "val")
            v = self.scores(y, p)
            log(f"{name} epoch {ep}: train loss {total / n:.3f} | val accuracy {v['acc']:.3f} | val macro-F1 {v['macro_f1']:.3f} | {time.time() - t0:.0f} s")
            stop = False
            if v["macro_f1"] > best:
                best, bad = v["macro_f1"], 0
                torch.save(model.state_dict(), path)
            else:
                bad += 1
                if bad >= patience:
                    log(f"{name}: early stopping (no progress for {patience} epochs)"); stop = True
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "ep": ep, "best": best, "bad": bad}, resume)
            if stop:
                break
        if os.path.exists(resume):
            os.remove(resume)
        with open(done, "w") as f:
            f.write(f"best val macro-F1 {best:.3f}")
        model.load_state_dict(torch.load(path, map_location=self.device))
        log(f"{name}: best val macro-F1 {best:.3f} | saved to {path}")
        return model

    def test_report(self, name, model, test_df):
        y, p, conf = self.predict(model, "test")
        t = self.scores(y, p)
        night = test_df["night"].values.astype(bool)
        t["day_acc"] = float((y[~night] == p[~night]).mean()) if (~night).any() else float("nan")
        t["night_acc"] = float((y[night] == p[night]).mean()) if night.any() else float("nan")
        log(f"\n----- {name} on TEST (cameras never seen) -----")
        log(f"accuracy {t['acc']:.3f} | macro-F1 {t['macro_f1']:.3f} | animals found {t['animals_found']:.3f}")
        log(f"accuracy day {t['day_acc']:.3f} | night {t['night_acc']:.3f}")
        log("recall per class:", t["recall"])
        pd.DataFrame({"file": test_df["file"], "true": [self.classes[i] for i in y], "pred": [self.classes[i] for i in p],
                      "conf": conf.round(4), "night": night}).to_csv(os.path.join(RESULTS, f"{name}_test_preds.csv"), index=False)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(t["cm"] / np.maximum(t["cm"].sum(axis=1, keepdims=True), 1), cmap="Greens")
        ax.set_xticks(range(len(self.classes))); ax.set_xticklabels(self.classes, rotation=90)
        ax.set_yticks(range(len(self.classes))); ax.set_yticklabels(self.classes)
        ax.set_xlabel("model's answer"); ax.set_ylabel("true animal"); ax.set_title(f"{name}: confusion table (test)")
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS, f"{name}_confusion.png"), dpi=80); plt.close()
        return t


def threshold_for(y, p, conf, target=TARGET):
    """Lowest confidence that keeps the target accuracy on the photos above it (sorted from most sure)."""
    order = np.argsort(-conf)
    acc = np.cumsum(y[order] == p[order]) / np.arange(1, len(y) + 1)
    ok = np.where(acc >= target)[0]
    return float(conf[order][ok.max()]) if len(ok) else 1.0


# ---------------------------------------------------------------------
# The whole project
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small test run: 10 photos per class and split, 1 epoch")
    args = ap.parse_args()
    quick = args.quick
    global PHOTOS
    if quick:                                   # keep the quick run apart from the real one
        PHOTOS = os.path.join(DATA, "photos_quick")
        os.makedirs(PHOTOS, exist_ok=True)

    np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    workers = min(4, os.cpu_count() or 1)
    log(f"\n######## Run started {time.strftime('%Y-%m-%d %H:%M')} | quick={quick} | device={device} | torch {torch.__version__} ########")
    if device == "cpu" and not quick:
        log("WARNING: no GPU found. The full training will be very slow on a CPU.")

    # ===== STEP 1. Download the label file and the camera split =====
    links = read_links()
    zip_path = os.path.join(DATA, "SnapshotSerengeti_S1-11_v2_1.csv.zip")
    download_file(links["labels"], zip_path)
    ann_path = os.path.join(DATA, "SnapshotSerengeti_v2_1_annotations.csv")
    img_path = os.path.join(DATA, "SnapshotSerengeti_v2_1_images.csv")
    if not (os.path.exists(ann_path) and os.path.exists(img_path)):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA)
    split_path = os.path.join(DATA, "SnapshotSerengetiSplits_v0.json")
    download_file(links["split"], split_path)

    # ===== STEP 2. Clean the labels and choose 59,999 photos =====
    raw = pd.read_csv(ann_path, low_memory=False, usecols=["question__species"])["question__species"]
    log(f"\n===== Step 1: labels =====\nLabel rows: {len(raw):,} | 'blank' rows: {(raw == 'blank').sum():,} "
        f"| 'human' rows: {(raw == 'human').sum():,} | gazelleThomsons {(raw == 'gazelleThomsons').sum():,} + gazellethomsons {(raw == 'gazellethomsons').sum():,}")
    _, ann = clean_labels(ann_path)
    log(f"Events with one label after cleaning: {len(ann):,}")
    animals = ann[(ann["label"] != "empty") & ~ann["label"].str.startswith("other")]
    keep = list(animals["label"].value_counts().head(N_ANIMALS).index) + ["empty"]
    ann = ann[ann["label"].isin(keep)]
    parts = []
    for lab in keep:
        rows = ann[ann["label"] == lab]
        n = N_EMPTY if lab == "empty" else MAX_PER_ANIMAL
        parts.append(rows.sample(n=min(n, len(rows)), random_state=SEED))
    sub = pd.concat(parts)
    img_df = pd.read_csv(img_path, low_memory=False)
    sub = sub.merge(middle_photo(img_df, sub["capture_id"]).rename(columns={"image_path_rel": "path"}), on="capture_id")
    split = json.load(open(split_path))["splits"]
    test_sites = set(split["val"])                                   # LILA 'val' cameras = our TEST
    sub["split"] = sub["site"].apply(lambda s: "test" if s in test_sites else "train")
    train_sites = pd.Series(sorted(sub.loc[sub["split"] == "train", "site"].unique()))
    val_sites = set(train_sites.sample(frac=1, random_state=SEED).tolist()[: len(train_sites) // 10])
    sub.loc[sub["site"].isin(val_sites), "split"] = "val"           # 10% of the other cameras = VALIDATION
    sub["url"] = links["photos"] + sub["path"]
    sub["file"] = sub["capture_id"].str.replace("#", "_") + ".jpg"
    sub = sub[["capture_id", "season", "site", "split", "label", "path", "url", "file"]].reset_index(drop=True)
    sub.to_csv(os.path.join(DATA, "subset.csv"), index=False)
    log(f"Photos chosen: {len(sub):,}")
    log(pd.crosstab(sub["label"], sub["split"], margins=True).to_string())
    log("Cameras per split:", sub.groupby("split")["site"].nunique().to_dict())
    # RQ2 photos: extra photos from TRAINING cameras that are not in the 59,999 (chosen now, used in step 7a)
    one = ann[ann["site"].isin(set(sub.loc[sub["split"] == "train", "site"])) & ~ann["capture_id"].isin(sub["capture_id"])]
    known = one.groupby("label").sample(n=(5 if quick else KNOWN_PER_CLASS), random_state=SEED)
    known = known.merge(middle_photo(img_df, known["capture_id"]), on="capture_id")
    known["file"] = "known_" + known["capture_id"].str.replace("#", "_") + ".jpg"
    known["url"] = links["photos"] + known["image_path_rel"]
    times = pd.read_csv(ann_path, usecols=["capture_id", "capture_time_local"]).drop_duplicates("capture_id")
    times = times[times["capture_id"].isin(sub["capture_id"])]
    del raw, ann, one, img_df                    # free memory: the label tables are big (several GB)
    gc.collect()
    if quick:
        sub = sub.groupby(["split", "label"]).head(10).reset_index(drop=True)
        log(f"QUICK RUN: only {len(sub)} photos")

    # ===== STEP 3. Download the photos and make them small =====
    t0 = time.time()
    with ThreadPoolExecutor(N_THREADS) as pool:
        ok = list(pool.map(download_photo, sub["url"], [os.path.join(PHOTOS, f) for f in sub["file"]]))
    failed = sub.loc[~np.array(ok), "file"].tolist()
    pd.DataFrame({"file": failed}).to_csv(os.path.join(DATA, "failed.csv"), index=False)
    data = sub[np.array(ok)].reset_index(drop=True)
    log(f"\n===== Step 2: photos =====\nPhotos ready: {len(data):,} | failed (removed): {len(failed)} | time {(time.time() - t0) / 60:.1f} min")

    # ===== STEP 4. Look at the data: night photos and the banner =====
    def is_night_colour(path):          # first idea: black-and-white photo = night (it was WRONG)
        a = np.asarray(Image.open(path).convert("RGB").resize((64, 48)), dtype=np.int16)
        return np.abs(a[:, :, 0] - a[:, :, 1]).mean() < 3
    data["night_colour"] = [is_night_colour(os.path.join(PHOTOS, f)) for f in data["file"]]
    data = data.merge(times, on="capture_id", how="left")
    data["hour"] = pd.to_datetime(data["capture_time_local"], format="%H:%M:%S", errors="coerce").dt.hour
    data["night"] = (data["hour"] >= 19) | (data["hour"] < 7)       # fix: night = 19:00 to 06:59
    sizes = pd.Series([Image.open(os.path.join(PHOTOS, f)).size for f in data["file"].head(500)]).value_counts()
    log("\n===== Step 3: look at the data =====")
    log(f"Night photos: colour test {100 * data['night_colour'].mean():.1f}% (wrong) | real time {100 * data['night'].mean():.1f}% (used)")
    log("Night photos per label (%):", (100 * data.groupby("label")["night"].mean()).round(1).sort_values().to_dict())
    log("Night photos per split (%):", (100 * data.groupby("split")["night"].mean()).round(1).to_dict())
    log("Most common photo sizes:", sizes.head(3).to_dict(), "| after banner cut:", CutBanner()(Image.open(os.path.join(PHOTOS, data["file"][0]))).size)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    pd.crosstab(data["label"], data["split"]).reindex(columns=["train", "val", "test"]).plot.bar(ax=axes[0])
    axes[0].set_title("Photos per label and split"); axes[0].set_ylabel("photos")
    (100 * data.groupby("label")["night"].mean()).sort_values().plot.barh(ax=axes[1], color="gray")
    axes[1].set_title("% of night photos per label (real time)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "eda_counts.png"), dpi=80); plt.close()
    rows = data.sample(min(4, len(data)), random_state=3)
    fig, axes = plt.subplots(2, len(rows), figsize=(4 * len(rows), 6), squeeze=False)
    for j, (_, row) in enumerate(rows.iterrows()):
        im = Image.open(os.path.join(PHOTOS, row["file"])).convert("RGB")
        axes[0, j].imshow(im); axes[0, j].set_title(f"before: {row['label']}"); axes[0, j].axis("off")
        axes[1, j].imshow(CutBanner()(im)); axes[1, j].set_title("after: banner cut"); axes[1, j].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fix_banner.png"), dpi=70); plt.close()

    # ===== STEP 5. Photos -> numbers for PyTorch =====
    classes = sorted(data["label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    pin = device == "cuda"
    batch = 16 if quick else BATCH
    loaders = {}
    for s in ["train", "val", "test"]:
        ds = CameraTrapDataset(data[data["split"] == s], train_tf if s == "train" else eval_tf, c2i, PHOTOS)
        loaders[s] = DataLoader(ds, batch_size=batch, shuffle=(s == "train"), num_workers=workers, pin_memory=pin)
    counts = data[data["split"] == "train"]["label"].value_counts().reindex(classes).values
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(device)
    log("\n===== Step 4: PyTorch data =====")
    log("Classes:", classes)
    log("Class weights:", dict(zip(classes, class_w.cpu().numpy().round(2).tolist())))
    log("Photos per split:", {s: len(loaders[s].dataset) for s in loaders})
    T = Trainer(classes, loaders, class_w, device)
    test_df = data[data["split"] == "test"].reset_index(drop=True)
    ep = (lambda e: 1) if quick else (lambda e: e)
    tag = "_quick" if quick else ""

    # ===== STEP 6. The three models =====
    torch.manual_seed(SEED)
    m1 = SmallCNN(len(classes))
    log("\nM1 small CNN weights:", sum(p.numel() for p in m1.parameters()))
    m1 = T.train("M1_small_cnn" + tag, m1, epochs=ep(15), lr=1e-3)
    r1 = T.test_report("M1_small_cnn" + tag, m1, test_df)

    m1 = m1.cpu(); gc.collect()
    torch.manual_seed(SEED)
    m2 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m2.fc = nn.Linear(m2.fc.in_features, len(classes))             # new last layer: 11 answers
    log("\nM2 ResNet-50 weights:", sum(p.numel() for p in m2.parameters()))
    m2 = T.train("M2_resnet50" + tag, m2, epochs=ep(8), lr=1e-4)
    r2 = T.test_report("M2_resnet50" + tag, m2, test_df)

    m2 = m2.cpu(); gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    m3 = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    m3.heads.head = nn.Linear(m3.heads.head.in_features, len(classes))
    log("\nM3 ViT-B/16 weights:", sum(p.numel() for p in m3.parameters()))
    m3 = T.train("M3_vit_b16" + tag, m3, epochs=ep(4), lr=3e-5)
    r3 = T.test_report("M3_vit_b16" + tag, m3, test_df)

    all_models = [("M1_small_cnn", "M1 small CNN", m1, r1), ("M2_resnet50", "M2 ResNet-50", m2, r2), ("M3_vit_b16", "M3 ViT-B/16", m3, r3)]
    summary = {"quick_run": quick, "device": device, "photos": len(data), "failed_photos": len(failed),
               "night_percent": round(100 * float(data["night"].mean()), 1),
               "models": {k: {m: round(r[m], 3) for m in ["acc", "macro_f1", "animals_found", "day_acc", "night_acc"]} for k, _, _, r in all_models}}

    # ===== STEP 7a. RQ2: known cameras vs new cameras =====
    try:
        with ThreadPoolExecutor(N_THREADS) as pool:
            okk = list(pool.map(download_photo, known["url"], [os.path.join(PHOTOS, f) for f in known["file"]]))
        known = known[np.array(okk)].reset_index(drop=True)
        loaders["known"] = DataLoader(CameraTrapDataset(known, eval_tf, c2i, PHOTOS), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=pin)
        log(f"\n===== RQ2: known cameras vs new cameras =====\nKnown-camera photos: {len(known)} (from {known['site'].nunique()} training cameras)")
        rq2 = []
        for key, name, model, r in all_models:
            yk, pk, _ = T.predict(model, "known"); k = T.scores(yk, pk)
            rq2.append({"model": name, "known_f1": k["macro_f1"], "new_f1": r["macro_f1"], "drop": k["macro_f1"] - r["macro_f1"]})
            log(f"{name}: known cameras macro-F1 {k['macro_f1']:.3f} | new cameras macro-F1 {r['macro_f1']:.3f} | drop {k['macro_f1'] - r['macro_f1']:.3f}")
        rq2 = pd.DataFrame(rq2); rq2.to_csv(os.path.join(RESULTS, "rq2_known_vs_new.csv"), index=False)
        summary["rq2"] = rq2.round(3).to_dict("records")
        fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(len(rq2))
        ax.bar(x - 0.2, rq2["known_f1"], 0.4, label="known cameras", color="#7D8C82")
        ax.bar(x + 0.2, rq2["new_f1"], 0.4, label="new cameras (test)", color="#D9982B")
        ax.set_xticks(x); ax.set_xticklabels(rq2["model"]); ax.set_ylabel("score per animal (macro-F1)"); ax.set_ylim(0, 1)
        ax.set_title("RQ2: known cameras vs new cameras"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "rq2_known_vs_new.png"), dpi=90); plt.close()
    except Exception:
        log("\nERROR in RQ2:\n" + traceback.format_exc())

    # ===== STEP 7b. RQ3: work saved at volunteer accuracy =====
    rq3, curves = [], {}
    for key, name, model, r in all_models:
        yv, pv, cv = T.predict(model, "val")
        th = threshold_for(yv, pv, cv)                               # chosen on VALIDATION
        yt, pt, ct = T.predict(model, "test")                        # checked on TEST
        keep_ = ct >= th
        acc_kept = float((yt[keep_] == pt[keep_]).mean()) if keep_.any() else float("nan")
        rq3.append({"model": name, "key": key, "threshold": th, "work_saved": float(keep_.mean()), "acc_kept": acc_kept})
        log(f"RQ3 {name}: threshold {th:.3f} | test photos labelled with no human {100 * keep_.mean():.1f}% | accuracy of those {100 * acc_kept:.1f}%")
        order = np.argsort(-ct)
        curves[name] = (np.arange(1, len(yt) + 1) / len(yt), np.cumsum(yt[order] == pt[order]) / np.arange(1, len(yt) + 1))
    rq3 = pd.DataFrame(rq3); rq3.to_csv(os.path.join(RESULTS, "rq3_work_saved.csv"), index=False)
    summary["rq3"] = rq3.drop(columns="key").round(3).to_dict("records")
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (cov, acc) in curves.items():
        ax.plot(100 * cov, 100 * acc, label=name)
    ax.axhline(96.6, color="gray", linestyle="--", label="volunteers (96.6%)")
    ax.set_xlabel("% of test photos labelled by the model (most sure first)"); ax.set_ylabel("accuracy of those photos (%)")
    ax.set_ylim(40, 101); ax.set_title("RQ3: work saved vs accuracy (test, new cameras)"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "rq3_work_saved.png"), dpi=90); plt.close()

    # ===== STEP 7c. Speed on a normal computer (ONNX on CPU) + dashboard files =====
    best_key, best_name, best_model, best_r = max(all_models, key=lambda t: t[3]["macro_f1"])
    summary["best_model"] = best_key
    try:
        import onnxruntime as ort
        cpu_model = best_model.float().cpu().eval()
        onnx_path = os.path.join(DASH, "model.onnx")
        dummy = torch.randn(1, 3, 224, 224)
        kw = dict(input_names=["photo"], output_names=["scores"], dynamic_axes={"photo": {0: "batch"}, "scores": {0: "batch"}})
        try:
            torch.onnx.export(cpu_model, dummy, onnx_path, opset_version=17, dynamo=False, **kw)
        except Exception:
            torch.onnx.export(cpu_model, dummy, onnx_path, **kw)      # newer PyTorch exporter
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        sample = test_df.sample(min(100, len(test_df)), random_state=SEED)
        xs = [eval_tf(Image.open(os.path.join(PHOTOS, f)).convert("RGB")).unsqueeze(0).numpy() for f in sample["file"]]
        t0 = time.time()
        for x in xs:
            sess.run(None, {in_name: x})
        per_photo = (time.time() - t0) / len(xs)
        th = float(rq3.loc[rq3["key"] == best_key, "threshold"].iloc[0])
        with open(os.path.join(DASH, "config.json"), "w") as f:
            json.dump({"model": best_key, "classes": classes, "threshold": th, "banner": BANNER, "mean": MEAN, "std": STD}, f, indent=1)
        log(f"\n===== Speed on CPU =====\nBest model: {best_key} | ONNX {os.path.getsize(onnx_path) / 1e6:.0f} MB | "
            f"{1000 * per_photo:.0f} ms per photo | {1 / per_photo:.1f} photos per second")
        summary["cpu_ms_per_photo"] = round(1000 * per_photo)
        best_model.to(device)
    except Exception:
        log("\nERROR in ONNX / speed step:\n" + traceback.format_exc())

    # ===== STEP 8. Mistakes of the best model + demo photos for the dashboard =====
    try:
        preds = pd.read_csv(os.path.join(RESULTS, f"{best_key}{tag}_test_preds.csv"))
        wrong = preds[preds["true"] != preds["pred"]]
        top = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False).head(6)
        log(f"\nMost common mistakes of {best_key} (true -> model):\n{top.to_string()}")
        pick = wrong.sample(min(12, len(wrong)), random_state=2)
        fig, axes = plt.subplots(3, 4, figsize=(16, 9))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, row) in zip(axes.flat, pick.iterrows()):
            ax.imshow(CutBanner()(Image.open(os.path.join(PHOTOS, row["file"])).convert("RGB")))
            ax.set_title(f"true: {row['true']}\nmodel: {row['pred']} ({row['conf']:.2f})", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "mistakes.png"), dpi=70); plt.close()
        demo = os.path.join(DASH, "demo_photos"); os.makedirs(demo, exist_ok=True)
        sure = preds[(preds["true"] == preds["pred"]) & (preds["conf"] > 0.98)].groupby("true").head(1).head(6)
        unsure = preds[preds["conf"] < 0.6].head(3)
        for _, row in pd.concat([sure, unsure]).iterrows():
            Image.open(os.path.join(PHOTOS, row["file"])).save(os.path.join(demo, f"{row['true']}_{row['file']}"))
    except Exception:
        log("\nERROR in mistakes step:\n" + traceback.format_exc())

    # ===== Summary: compare with the numbers in the report =====
    with open(os.path.join(OUT, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log("\n================ SUMMARY (test = cameras never seen) ================")
    log(f"{'model':<14}{'accuracy':>10}{'macro-F1':>10}{'animals':>10}   report (acc / macro-F1)")
    for key, name, _, r in all_models:
        rep = REPORT[key]
        log(f"{key:<14}{r['acc']:>10.3f}{r['macro_f1']:>10.3f}{r['animals_found']:>10.3f}   {rep['acc']:.3f} / {rep['macro_f1']:.3f}")
    if quick:
        log("QUICK RUN: numbers are NOT comparable with the report (few photos, 1 epoch).")
    else:
        log("Small differences (about 0.01) are normal: GPU training is not exactly the same on every computer.")
    log(f"All outputs are in {OUT} and {DASH}")


if __name__ == "__main__":
    main()
