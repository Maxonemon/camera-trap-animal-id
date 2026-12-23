"""
Experiment: input resolution, framing and multi-frame (Serengeti capstone, CS-4212)
Mouhamadou Maguette Sall

Compares ResNet-50 runs that differ ONLY in what goes into the network:
    A   224 center crop of the middle photo          (= the report's M2, re-run as a fair control)
    B   full frame of the middle photo, 234 x 341     (nothing cut on the sides)
    C   full frame at higher resolution, 448 x 653    (photos re-downloaded with short side 512)
    TTA model B (full frame), but at test time it looks at ALL photos of the event and averages (no new training)
    D   full frame like B, trained on all photos of each event (one random photo per event each epoch),
        tested by averaging over all photos of the event

Everything else is the same as code.py: same 59,999 events, same camera split, same seed, AdamW lr 1e-4,
weighted loss, early stopping on validation macro-F1, max 8 epochs.

HOW TO RUN from the capstone folder (after `python code.py` has run at least once, so data/subset.csv and data/photos exist)
    python experiments/exp_input.py --exp A        # one experiment
    python experiments/exp_input.py --exp all      # A, B, TTA, D, C in that order (cheapest first)
    python experiments/exp_input.py --exp table    # only rebuild the comparison table from the saved results
    python experiments/exp_input.py --exp all --quick   # tiny test run (uses code.py --quick photos), 1 epoch

Downloads it needs (only when that experiment runs, restart-safe):
    TTA  ~27,000 extra photos (other photos of val + test events, short side 256)   ~20-30 min on Colab
    D    ~100,000 extra photos (other photos of all events, short side 256)        ~1.5-2 h on Colab
    C    ~60,000 photos again at short side 512                                     ~1.5-2 h on Colab

Results: outputs/results/exp_input_<EXP>.json and outputs/results/exp_input_table.md (+ .csv)
"""
import os, sys, json, time, argparse, importlib.util
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests, io
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# Re-use everything from code.py (Trainer, scores, threshold, settings). The file is loaded under the
# name "capstone" because "code" is also the name of a Python standard module.
BASE = os.path.dirname(os.path.abspath(__file__))
CODE = next(p for p in [os.path.join(BASE, "code.py"), os.path.join(BASE, "..", "code.py")] if os.path.exists(p))
spec = importlib.util.spec_from_file_location("capstone", CODE)
cs = importlib.util.module_from_spec(spec); spec.loader.exec_module(cs)
log = cs.log
MEAN, STD, SEED = cs.MEAN, cs.STD, cs.SEED

EXPS = ["A", "B", "TTA", "D", "C"]
NAMES = {"A": "224 center crop (control = report M2)", "B": "full frame 234x341", "C": "full frame 448x653",
         "TTA": "B + average all photos at test", "D": "B framing, all photos in training + average"}


# ---------------------------------------------------------------------
# Photos: other frames of each event, and a bigger copy for C
# ---------------------------------------------------------------------
def download_photo(url, out_path, short_side):
    """Like code.py, but any size, and faster: draft() lets PIL decode the JPEG directly at a smaller size."""
    if os.path.exists(out_path):
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                continue
            img = Image.open(io.BytesIO(r.content))
            w, h = img.size
            img.draft("RGB", (w * short_side // min(w, h), h * short_side // min(w, h)))
            img = img.convert("RGB")
            w, h = img.size
            scale = short_side / min(w, h)
            img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
            img.save(out_path + ".tmp.jpg", "JPEG", quality=90)
            os.replace(out_path + ".tmp.jpg", out_path)
            return True
        except Exception:
            pass
    return False


def get_photos(df, folder, short_side, what):
    os.makedirs(folder, exist_ok=True)
    todo = df[~df["file"].apply(lambda f: os.path.exists(os.path.join(folder, f)))]
    log(f"{what}: {len(df):,} photos, {len(todo):,} to download (short side {short_side}) ...")
    t0 = time.time()
    with ThreadPoolExecutor(cs.N_THREADS) as pool:
        list(pool.map(lambda u, f: download_photo(u, os.path.join(folder, f), short_side), todo["url"], todo["file"]))
    ok = df["file"].apply(lambda f: os.path.exists(os.path.join(folder, f)))
    log(f"{what}: ready {ok.sum():,} | failed {(~ok).sum():,} | {(time.time() - t0) / 60:.1f} min")
    return df[ok].reset_index(drop=True)


def all_frames(sub, links):
    """One row per photo of every event in sub (usually 3 photos per event)."""
    img = pd.read_csv(os.path.join(cs.DATA, "SnapshotSerengeti_v2_1_images.csv"), low_memory=False,
                      usecols=["capture_id", "image_rank_in_capture", "image_path_rel"])
    img = img[img["capture_id"].isin(sub["capture_id"])]
    fr = img.merge(sub[["capture_id", "split", "label", "path", "file"]], on="capture_id")
    fr["middle"] = fr["image_path_rel"] == fr["path"]
    # the middle photo is already on disk with code.py's name; the others get "<id>_r<rank>.jpg"
    fr["file"] = np.where(fr["middle"], fr["file"],
                          fr["capture_id"].str.replace("#", "_") + "_r" + fr["image_rank_in_capture"].astype(str) + ".jpg")
    fr["url"] = links["photos"] + fr["image_path_rel"]
    return fr[["capture_id", "split", "label", "image_rank_in_capture", "middle", "file", "url"]].reset_index(drop=True)


# ---------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------
class CutBanner:
    def __init__(self, px):
        self.px = px
    def __call__(self, img):
        w, h = img.size
        return img.crop((0, 0, w, h - self.px))


def transforms_for(exp):
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    jitter = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.2, contrast=0.2)]
    if exp == "A":
        return cs.train_tf, cs.eval_tf, cs.BANNER
    if exp in ["B", "TTA", "D"]:   # B (full frame) won clearly, so TTA and D build on it          # 256 photos: 341 x 256, banner 22 -> 341 x 234
        size, banner = (234, 341), 22
    else:                   # C: 512 photos: 683 x 512, banner 44 -> 683 x 468 -> resized to 448 x 653
        size, banner = (448, 653), 44
    r = size[1] / size[0]
    train = transforms.Compose([CutBanner(banner),
                                transforms.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85 * r, 1.15 * r))] + jitter + norm)
    evalt = transforms.Compose([CutBanner(banner), transforms.Resize(size)] + norm)
    return train, evalt, banner


# ---------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------
class PhotoDataset(Dataset):
    """One row = one photo."""
    def __init__(self, df, tf, c2i, folder):
        self.files, self.y, self.tf, self.folder = df["file"].tolist(), [c2i[l] for l in df["label"]], tf, folder
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        return self.tf(Image.open(os.path.join(self.folder, self.files[i])).convert("RGB")), self.y[i]


class RandomFrameDataset(Dataset):
    """One row = one EVENT; each time it is asked, it gives one random photo of that event (D training)."""
    def __init__(self, frames, tf, c2i, folders):
        g = frames.groupby("capture_id", sort=False)
        self.files = [list(zip(d["file"], d["middle"])) for _, d in g]
        self.y = [c2i[d["label"].iloc[0]] for _, d in g]
        self.tf, self.folders = tf, folders
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        f, mid = self.files[i][np.random.randint(len(self.files[i]))]
        return self.tf(Image.open(os.path.join(self.folders[mid], f)).convert("RGB")), self.y[i]


def predict_probs(model, loader, device):
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def event_probs(frames, probs):
    """Average the probabilities of all photos of an event."""
    df = pd.DataFrame(probs); df["capture_id"] = frames["capture_id"].values
    return df.groupby("capture_id", sort=False).mean()


# ---------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------
def run(exp, quick):
    np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    workers, pin = min(4, os.cpu_count() or 1), device == "cuda"
    photos = cs.PHOTOS if not quick else os.path.join(cs.DATA, "photos_quick")
    tag = "_quick" if quick else ""
    links = cs.read_links()

    sub = pd.read_csv(os.path.join(cs.DATA, "subset.csv"))
    sub = sub[sub["file"].apply(lambda f: os.path.exists(os.path.join(photos, f)))]   # same photos as code.py
    if quick:
        sub = sub.groupby(["split", "label"]).head(10)
    sub = sub.reset_index(drop=True)
    times = pd.read_csv(os.path.join(cs.DATA, "SnapshotSerengeti_v2_1_annotations.csv"),
                        usecols=["capture_id", "capture_time_local"]).drop_duplicates("capture_id")
    hour = pd.to_datetime(times["capture_time_local"], format="%H:%M:%S", errors="coerce").dt.hour
    night_of = dict(zip(times["capture_id"], (hour >= 19) | (hour < 7)))
    classes = sorted(sub["label"].unique()); c2i = {c: i for i, c in enumerate(classes)}
    counts = sub[sub["split"] == "train"]["label"].value_counts().reindex(classes).values
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(device)
    train_tf, eval_tf, _ = transforms_for(exp)
    batch = 16 if quick else (32 if exp == "C" else cs.BATCH)     # 448 x 653 photos do not fit 64 per batch on a T4
    L = lambda ds, shuffle=False: DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=pin)

    # photos for this experiment
    folder = photos
    if exp == "C":
        folder = os.path.join(cs.DATA, "photos512" + tag)
        sub = get_photos(sub, folder, 512, "C: photos at short side 512")
    if exp in ["TTA", "D"]:
        frames_dir = os.path.join(cs.DATA, "photos_frames" + tag)
        fr = all_frames(sub, links)
        need = fr[~fr["middle"]] if exp == "D" else fr[~fr["middle"] & fr["split"].isin(["val", "test"])]
        need = get_photos(need, frames_dir, cs.SHORT_SIDE, f"{exp}: other photos of each event")
        fr = pd.concat([fr[fr["middle"]], need]).sort_values(["capture_id", "image_rank_in_capture"]).reset_index(drop=True)
        folders = {True: photos, False: frames_dir}
        log(f"{exp}: photos per event: {fr.groupby('capture_id').size().value_counts().sort_index().to_dict()}")

    loaders = {s: L(PhotoDataset(sub[sub["split"] == s], train_tf if s == "train" else eval_tf, c2i, folder), s == "train")
               for s in ["train", "val", "test"]}
    if exp == "D":
        loaders["train"] = L(RandomFrameDataset(fr[fr["split"] == "train"], train_tf, c2i, folders), True)
    T = cs.Trainer(classes, loaders, class_w, device)

    # model
    torch.manual_seed(SEED)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    if exp == "TTA":                                   # no training: re-use model A (or the report's M2)
        for name in ["EXP_B" + tag]:
            p = os.path.join(cs.MODELS, name + ".pt")
            if os.path.exists(p):
                model.load_state_dict(torch.load(p, map_location=device)); log(f"TTA: using {p}"); break
        else:
            raise SystemExit("TTA needs model B: run  python experiments/exp_input.py --exp B  first")
    else:
        model = T.train("EXP_" + exp + tag, model, epochs=1 if quick else 8, lr=1e-4)

    # predictions per EVENT (middle photo only, or the average over all photos)
    res = {}
    for s in ["val", "test"]:
        if exp in ["TTA", "D"]:
            f = fr[fr["split"] == s].reset_index(drop=True)
            pr = event_probs(f, predict_probs(model, L(_MixedFolders(f, eval_tf, c2i, folders)), device))
        else:
            d = sub[sub["split"] == s].reset_index(drop=True)
            pr = pd.DataFrame(predict_probs(model, loaders[s], device)); pr.index = d["capture_id"].values
        lab = sub.set_index("capture_id").loc[pr.index, "label"]
        res[s] = (np.array([c2i[l] for l in lab]), pr.values.argmax(1), pr.values.max(1), pr.index.values)

    yv, pv, cv, _ = res["val"]; yt, pt, ct, ids = res["test"]
    t = T.scores(yt, pt)
    night = np.array([bool(night_of.get(i, False)) for i in ids])
    th = cs.threshold_for(yv, pv, cv)                  # chosen on validation, checked on test (like RQ3)
    keep = ct >= th
    out = {"exp": exp, "name": NAMES[exp], "quick": quick, "device": device,
           "test_events": int(len(yt)), "acc": t["acc"], "macro_f1": t["macro_f1"], "animals_found": t["animals_found"],
           "day_acc": float((yt[~night] == pt[~night]).mean()), "night_acc": float((yt[night] == pt[night]).mean()) if night.any() else None,
           "val_macro_f1": T.scores(yv, pv)["macro_f1"], "threshold": th, "work_saved": float(keep.mean()),
           "acc_kept": float((yt[keep] == pt[keep]).mean()) if keep.any() else None, "recall": t["recall"]}
    log(f"\n##### EXP {exp} ({NAMES[exp]}) on TEST: macro-F1 {out['macro_f1']:.3f} | acc {out['acc']:.3f} | "
        f"night {out['night_acc'] or 0:.3f} | work saved {100 * out['work_saved']:.1f}%")
    json.dump(out, open(os.path.join(cs.RESULTS, f"exp_input_{exp}{tag}.json"), "w"), indent=1)
    pd.DataFrame({"capture_id": ids, "true": [classes[i] for i in yt], "pred": [classes[i] for i in pt], "conf": ct.round(4)}
                 ).to_csv(os.path.join(cs.RESULTS, f"exp_input_{exp}{tag}_test_preds.csv"), index=False)
    return out


class _MixedFolders(PhotoDataset):
    """Middle photos live in code.py's folder, the other photos in photos_frames/."""
    def __init__(self, df, tf, c2i, folders):
        super().__init__(df, tf, c2i, None)
        self.mid, self.folders = df["middle"].tolist(), folders
    def __getitem__(self, i):
        return self.tf(Image.open(os.path.join(self.folders[self.mid[i]], self.files[i])).convert("RGB")), self.y[i]


def table(quick):
    tag = "_quick" if quick else ""
    rows = [{"exp": "report M2", "name": "report (code.py, 224 center crop)", **cs.REPORT["M2_resnet50"],
             "night_acc": 0.747, "work_saved": 0.552}]
    for e in EXPS:
        p = os.path.join(cs.RESULTS, f"exp_input_{e}{tag}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    df = pd.DataFrame(rows)[["exp", "name", "macro_f1", "acc", "animals_found", "night_acc", "work_saved"]]
    a = df.loc[df["exp"] == "A", "macro_f1"]
    df["vs_A"] = df["macro_f1"] - (a.iloc[0] if len(a) else cs.REPORT["M2_resnet50"]["macro_f1"])
    df.to_csv(os.path.join(cs.RESULTS, f"exp_input_table{tag}.csv"), index=False)
    md = ["| Exp | Input | Test macro-F1 | vs A | Accuracy | Animals found | Night acc | Work saved |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v, pct=False: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{100 * v:.1f}%" if pct else f"{v:.3f}")
    for _, r in df.iterrows():
        md.append(f"| {r['exp']} | {r['name']} | {f(r['macro_f1'])} | {r['vs_A']:+.3f} | {f(r['acc'])} | {f(r['animals_found'])} | "
                  f"{f(r['night_acc'])} | {f(r['work_saved'], True)} |")
    open(os.path.join(cs.RESULTS, f"exp_input_table{tag}.md"), "w").write("\n".join(md) + "\n")
    log("\n" + "\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=EXPS + ["all", "table"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for e in (EXPS if a.exp == "all" else [] if a.exp == "table" else [a.exp]):
        run(e, a.quick)
    table(a.quick)
