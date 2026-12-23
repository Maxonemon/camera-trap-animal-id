"""
Experiment 3 - Stronger backbones + a modern training recipe
Serengeti camera-trap classification (empty + 10 animals), follow-up to the CS-4212 capstone.
Mouhamadou Maguette Sall

QUESTION
    Can a newer backbone (ConvNeXt-Tiny, EfficientNetV2-S) trained with a modern recipe beat
    the capstone's best model, ResNet-50 (test macro-F1 0.780, day 0.784 / night 0.747)?

WHAT CHANGES COMPARED TO code.py (only the training, the data and the test set are the SAME)
    1. Learning rate: 1 epoch of warmup, then a cosine curve down to ~0 (code.py: constant lr)
    2. Label smoothing 0.1 (the model is never pushed to be 100% sure)
    3. Stronger photo changes in training: bigger random crops (35-100% of the photo),
       TrivialAugment (one random change per photo: brightness, contrast, rotate, ...),
       random erasing (hides a patch, like an animal half hidden by grass)
    4. Weight decay 0.05, gradient clipping, stochastic depth (drop path) in the backbones
    5. EMA: a slowly moving average of the weights is kept and used for testing (more stable)
    6. 18 epochs with no early stopping; the best epoch on VALIDATION is kept (never test)
    7. Test also with flip TTA (average of the photo and its mirror image)

THREE RUNS (same recipe, so we can tell the backbone effect from the recipe effect)
    R50_recipe        ResNet-50 again, with the new recipe   -> how much does the recipe alone give?
    ConvNeXt_T        ConvNeXt-Tiny (28M weights, 2022)
    EffNetV2_S        EfficientNetV2-S (21M weights, 2021)

WHAT IT REPORTS (outputs/exp3/)
    - accuracy, macro-F1, per-class recall, day vs night accuracy AND macro-F1
    - Thomson's <-> Grant's gazelle and buffalo <-> wildebeest confusion rates
    - the gain over the capstone ResNet-50, with a 95% interval from a bootstrap BY CAMERA
      (so we know if the gain is real or just luck of the 46 test cameras)
    - exp3_summary.csv / exp3_summary.json / confusion tables / test predictions

HOW TO RUN (Colab with a T4 GPU, in the capstone folder, AFTER code.py has made data/subset.csv and data/photos/)
    pip install -r requirements.txt
    python experiments/exp3_stronger_recipe.py                 # all three runs (about 3 hours on a T4, guess)
    python experiments/exp3_stronger_recipe.py --models convnext_t
    python experiments/exp3_stronger_recipe.py --quick         # tiny test: a few photos, 1 epoch
    python experiments/exp3_stronger_recipe.py --full-frame    # whole 234 x 341 photo (the input experiment's winner)
    If Colab stops, run the same line again: it continues after the last finished epoch.
"""
import os, sys, json, time, math, argparse, importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

# ---------------------------------------------------------------------
# Re-use the capstone code (same data, same banner cut, same scores)
# code.py is loaded by its path because "code" is also the name of a Python module.
# ---------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("capstone", os.path.join(BASE, "code.py"))
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)

OUT = os.path.join(BASE, "outputs", "exp3")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "log.txt")
SEED = 42
BASELINE = {"name": "M2 ResNet-50 (capstone)", "macro_f1": 0.780, "acc": 0.778, "day_acc": 0.784, "night_acc": 0.747}

# One line per run. lr = learning rate for the backbone; the new last layer gets 10x.
# These learning rates are GUESSES from usual fine-tuning values (not tuned on this data yet).
RUNS = {
    "r50_recipe": dict(name="R50_recipe", lr=3e-4, drop_path=0.0),
    "convnext_t": dict(name="ConvNeXt_T", lr=2e-4, drop_path=0.1),
    "effnetv2_s": dict(name="EffNetV2_S", lr=3e-4, drop_path=0.2),
}
EPOCHS, WARMUP_EPOCHS = 18, 1
BATCH, IMG = 64, 224               # same input size as the capstone, so only the recipe/backbone changes
WEIGHT_DECAY, LABEL_SMOOTHING, EMA_DECAY = 0.05, 0.1, 0.999


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# ---------------------------------------------------------------------
# Photo changes
# ---------------------------------------------------------------------
MEAN, STD = cap.MEAN, cap.STD


def make_tfs(full_frame):
    """Training and test photo changes.
    full_frame=False: 224 x 224 centre crop at test (same as the capstone, drops ~1/3 of the width).
    full_frame=True : the whole photo after the banner cut, 234 x 341 (input thread's run B: 0.875 vs 0.782)."""
    if full_frame:
        size, r = (234, 341), 341 / 234
        crop = transforms.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.85 * r, 1.15 * r))
        evalt = transforms.Compose([cap.CutBanner(), transforms.Resize(size), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    else:
        crop = transforms.RandomResizedCrop(IMG, scale=(0.35, 1.0))      # capstone: (0.6, 1.0)
        evalt = cap.eval_tf                                              # SAME test photos as the capstone
    train = transforms.Compose([
        cap.CutBanner(), crop,
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(),                                 # one random change per photo
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),            # hide a small patch
    ])
    return train, evalt


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------
def build(key, n_classes):
    dp = RUNS[key]["drop_path"]
    if key == "r50_recipe":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        head = m.fc
    elif key == "convnext_t":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, stochastic_depth_prob=dp)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
        head = m.classifier[2]
    elif key == "effnetv2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1, stochastic_depth_prob=dp)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        head = m.classifier[1]
    else:
        raise ValueError(key)
    return m, head


def param_groups(model, head, lr):
    """Backbone gets lr, new last layer gets 10x lr. No weight decay on biases and norm layers."""
    head_ids = {id(p) for p in head.parameters()}
    groups = {(h, d): [] for h in (0, 1) for d in (0, 1)}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        h = int(id(p) in head_ids)
        d = int(p.ndim > 1)                    # weights of conv/linear layers get weight decay
        groups[(h, d)].append(p)
    return [{"params": ps, "lr": lr * (10 if h else 1), "weight_decay": WEIGHT_DECAY if d else 0.0}
            for (h, d), ps in groups.items() if ps]


def warmup_cosine(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))   # ends at 1% of the top lr
    return f


# ---------------------------------------------------------------------
# Training (resumes after every epoch, like code.py)
# ---------------------------------------------------------------------
def predict(model, loader, device, tta=False):
    model.eval()
    ys, probs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model(x).float().softmax(1)
                if tta:
                    out = (out + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
            ys.append(y.numpy()); probs.append(out.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs)


def train(key, n_classes, loaders, class_w, scorer, device, epochs, tag):
    cfg = RUNS[key]
    name = cfg["name"] + tag
    path, resume, done = [os.path.join(OUT, name + ext) for ext in ["_ema.pt", "_resume.pt", ".done"]]
    torch.manual_seed(SEED)
    model, head = build(key, n_classes)
    model = model.to(device).to(memory_format=torch.channels_last)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    if os.path.exists(done) and os.path.exists(path):
        ema.module.load_state_dict(torch.load(path, map_location=device))
        log(f"\n{name}: already trained, loaded from {path}")
        return name, ema.module

    steps_per_epoch = len(loaders["train"])
    opt = torch.optim.AdamW(param_groups(model, head, cfg["lr"]), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(epochs * steps_per_epoch, WARMUP_EPOCHS * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(weight=class_w, label_smoothing=LABEL_SMOOTHING)
    best, start, history = -1.0, 1, []
    if os.path.exists(resume):
        r = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(r["model"]); ema.load_state_dict(r["ema"]); opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"]); scaler.load_state_dict(r["scaler"])
        best, start, history = r["best"], r["ep"] + 1, r["history"]
        log(f"\n{name}: resuming after epoch {r['ep']}")
    log(f"\n===== {name} | epochs {start}-{epochs} | lr {cfg['lr']} | drop path {cfg['drop_path']} | "
        f"weights {sum(p.numel() for p in model.parameters()):,} | device {device} =====")

    for ep in range(start, epochs + 1):
        model.train(); t0 = time.time(); total, n = 0.0, 0
        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update_parameters(model)
            total += loss.item() * len(y); n += len(y)
        yv, pv = predict(ema.module, loaders["val"], device)
        v = scorer.scores(yv, pv.argmax(1))
        history.append({"epoch": ep, "train_loss": total / n, "val_acc": v["acc"], "val_macro_f1": v["macro_f1"]})
        log(f"{name} epoch {ep}: train loss {total / n:.3f} | val acc {v['acc']:.3f} | val macro-F1 (EMA) {v['macro_f1']:.3f} "
            f"| lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.0f} s")
        if v["macro_f1"] > best:
            best = v["macro_f1"]
            torch.save(ema.module.state_dict(), path)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ep": ep, "best": best, "history": history}, resume)

    pd.DataFrame(history).to_csv(os.path.join(OUT, f"{name}_history.csv"), index=False)
    if os.path.exists(resume):
        os.remove(resume)
    with open(done, "w") as f:
        f.write(f"best val macro-F1 {best:.3f}")
    ema.module.load_state_dict(torch.load(path, map_location=device))
    log(f"{name}: best val macro-F1 {best:.3f}")
    return name, ema.module


# ---------------------------------------------------------------------
# Test: scores, day/night, gazelle confusion, bootstrap by camera
# ---------------------------------------------------------------------
def macro_f1(y, p, n):
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    pre = np.diag(cm) / np.maximum(cm.sum(0), 1)
    return float((2 * pre * rec / np.maximum(pre + rec, 1e-9)).mean())


def pair_rate(cm, classes, a, b):
    """Share of true `a` photos that the model calls `b`."""
    if a not in classes or b not in classes:
        return float("nan")
    i, j = classes.index(a), classes.index(b)
    return float(cm[i, j] / max(cm[i].sum(), 1))


def camera_bootstrap(y, p_new, p_old, sites, n_classes, reps=1000):
    """95% interval of (new macro-F1 - old macro-F1), resampling whole CAMERAS (photos of a camera are not independent)."""
    rng = np.random.default_rng(SEED)
    uniq = np.unique(sites)
    idx_by_site = {s: np.where(sites == s)[0] for s in uniq}
    diffs = []
    for _ in range(reps):
        pick = np.concatenate([idx_by_site[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        diffs.append(macro_f1(y[pick], p_new[pick], n_classes) - macro_f1(y[pick], p_old[pick], n_classes))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def evaluate(name, model, loader, test_df, scorer, classes, device, baseline_preds):
    n = len(classes)
    y, prob = predict(model, loader, device)
    _, prob_tta = predict(model, loader, device, tta=True)
    p, p_tta = prob.argmax(1), prob_tta.argmax(1)
    t = scorer.scores(y, p)
    night = test_df["night"].values.astype(bool)
    sites = test_df["site"].values
    res = {"model": name, "acc": t["acc"], "macro_f1": t["macro_f1"], "macro_f1_tta": macro_f1(y, p_tta, n),
           "animals_found": t["animals_found"],
           "day_acc": float((y[~night] == p[~night]).mean()), "night_acc": float((y[night] == p[night]).mean()),
           "day_macro_f1": macro_f1(y[~night], p[~night], n), "night_macro_f1": macro_f1(y[night], p[night], n),
           "thomsons_to_grants": pair_rate(t["cm"], classes, "gazellethomsons", "gazellegrants"),
           "grants_to_thomsons": pair_rate(t["cm"], classes, "gazellegrants", "gazellethomsons"),
           "buffalo_to_wildebeest": pair_rate(t["cm"], classes, "buffalo", "wildebeest"),
           "wildebeest_to_buffalo": pair_rate(t["cm"], classes, "wildebeest", "buffalo")}
    res.update({f"recall_{c}": r for c, r in t["recall"].items()})
    if baseline_preds is not None:
        lo, hi = camera_bootstrap(y, p, baseline_preds, sites, n)
        res["gain_vs_baseline"] = res["macro_f1"] - macro_f1(y, baseline_preds, n)
        res["gain_ci_low"], res["gain_ci_high"] = lo, hi
    log(f"\n----- {name} on TEST (46 new cameras) -----")
    log(f"acc {res['acc']:.3f} | macro-F1 {res['macro_f1']:.3f} (flip TTA {res['macro_f1_tta']:.3f}) | animals found {res['animals_found']:.3f}")
    log(f"day acc {res['day_acc']:.3f} / night acc {res['night_acc']:.3f} | day macro-F1 {res['day_macro_f1']:.3f} / night macro-F1 {res['night_macro_f1']:.3f}")
    log(f"Thomson's->Grant's {res['thomsons_to_grants']:.3f} | Grant's->Thomson's {res['grants_to_thomsons']:.3f} | "
        f"buffalo->wildebeest {res['buffalo_to_wildebeest']:.3f} | wildebeest->buffalo {res['wildebeest_to_buffalo']:.3f}")
    if "gain_vs_baseline" in res:
        log(f"gain vs {BASELINE['name']}: {res['gain_vs_baseline']:+.3f} macro-F1 (95% camera bootstrap {res['gain_ci_low']:+.3f} to {res['gain_ci_high']:+.3f})")
    log("recall per class:", t["recall"])
    pd.DataFrame({"file": test_df["file"], "site": sites, "true": [classes[i] for i in y], "pred": [classes[i] for i in p],
                  "pred_tta": [classes[i] for i in p_tta], "conf": prob.max(1).round(4), "night": night}
                 ).to_csv(os.path.join(OUT, f"{name}_test_preds.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(t["cm"] / np.maximum(t["cm"].sum(1, keepdims=True), 1), cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=90); ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    ax.set_xlabel("model's answer"); ax.set_ylabel("true animal"); ax.set_title(f"{name}: confusion table (test)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"{name}_confusion.png"), dpi=80); plt.close()
    return res


def baseline_row(test_df, classes, scorer, full_frame=False):
    """Baseline numbers. Crop mode: the capstone ResNet-50. Full-frame mode: the input experiment's run B
    (ResNet-50, old recipe, full frame), so the gain shown is the gain of the recipe/backbone ONLY.
    If the baseline's test predictions file is there, compute everything from it (same photos)."""
    f = os.path.join(BASE, "outputs", "results", "M2_resnet50_test_preds.csv")
    fb = os.path.join(cap.RESULTS, "exp_input_B_test_preds.csv")
    if full_frame and os.path.exists(fb):
        f = fb
        BASELINE["name"] = "ResNet-50 full frame (input run B)"
    elif full_frame:
        log(f"\n(No {fb}: comparing with the capstone crop ResNet-50 instead.)")
    if not os.path.exists(f):
        log(f"\n(No {f}: the capstone ResNet-50 numbers come from the report; no day/night macro-F1, gazelle rates or bootstrap.)")
        return dict(BASELINE, model=BASELINE["name"]), None
    b = pd.read_csv(f)
    key = "file" if "file" in b.columns else "capture_id"          # input run B saves capture_id, not file
    b = b.drop_duplicates(key).set_index(key).reindex(test_df[key])
    if b["pred"].isna().any():
        log("\n(Capstone predictions do not cover the same test photos; using report numbers.)")
        return dict(BASELINE, model=BASELINE["name"]), None
    c2i = {c: i for i, c in enumerate(classes)}
    y = test_df["label"].map(c2i).values
    p = b["pred"].map(c2i).values.astype(int)
    n = len(classes)
    t = scorer.scores(y, p)
    night = test_df["night"].values.astype(bool)
    row = {"model": BASELINE["name"], "acc": t["acc"], "macro_f1": t["macro_f1"], "animals_found": t["animals_found"],
           "day_acc": float((y[~night] == p[~night]).mean()), "night_acc": float((y[night] == p[night]).mean()),
           "day_macro_f1": macro_f1(y[~night], p[~night], n), "night_macro_f1": macro_f1(y[night], p[night], n),
           "thomsons_to_grants": pair_rate(t["cm"], classes, "gazellethomsons", "gazellegrants"),
           "grants_to_thomsons": pair_rate(t["cm"], classes, "gazellegrants", "gazellethomsons"),
           "buffalo_to_wildebeest": pair_rate(t["cm"], classes, "buffalo", "wildebeest"),
           "wildebeest_to_buffalo": pair_rate(t["cm"], classes, "wildebeest", "buffalo")}
    row.update({f"recall_{c}": r for c, r in t["recall"].items()})
    return row, p


# ---------------------------------------------------------------------
# Data: the SAME 59,973 photos and split as code.py
# ---------------------------------------------------------------------
def load_data(quick):
    sub_path = os.path.join(cap.DATA, "subset.csv")
    ann_path = os.path.join(cap.DATA, "SnapshotSerengeti_v2_1_annotations.csv")
    if not os.path.exists(sub_path):
        sys.exit(f"Missing {sub_path}. Run code.py first (at least until the photos are downloaded).")
    data = pd.read_csv(sub_path)
    data = data[[os.path.exists(os.path.join(cap.PHOTOS, f)) for f in data["file"]]].reset_index(drop=True)
    if os.path.exists(ann_path):              # night = 19:00 to 06:59, same rule as code.py
        times = pd.read_csv(ann_path, usecols=["capture_id", "capture_time_local"]).drop_duplicates("capture_id")
        data = data.merge(times, on="capture_id", how="left")
        hour = pd.to_datetime(data["capture_time_local"], format="%H:%M:%S", errors="coerce").dt.hour
        data["night"] = (hour >= 19) | (hour < 7)
    else:
        log(f"WARNING: {ann_path} not found, day/night split not available (all marked day).")
        data["night"] = False
    if quick:
        data = data.groupby(["split", "label"]).head(4).reset_index(drop=True)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--quick", action="store_true", help="tiny test run: 4 photos per class and split, 1 epoch")
    ap.add_argument("--full-frame", action="store_true", help="train and test on the whole 234 x 341 photo instead of a 224 crop")
    args = ap.parse_args()
    tag = ("_full" if args.full_frame else "") + ("_quick" if args.quick else "")
    train_tf, eval_tf = make_tfs(args.full_frame)
    epochs = 1 if args.quick else args.epochs

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    log(f"\n######## Experiment 3 started {time.strftime('%Y-%m-%d %H:%M')} | quick={args.quick} | full frame={args.full_frame} | device={device} | torch {torch.__version__} ########")

    data = load_data(args.quick)
    classes = sorted(data["label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    workers = min(4, os.cpu_count() or 1)
    batch = 8 if args.quick else BATCH
    loaders = {}
    for s in ["train", "val", "test"]:
        ds = cap.CameraTrapDataset(data[data["split"] == s], train_tf if s == "train" else eval_tf, c2i, cap.PHOTOS)
        loaders[s] = DataLoader(ds, batch_size=batch, shuffle=(s == "train"), drop_last=(s == "train" and len(ds) > 10 * batch),
                                num_workers=workers, pin_memory=device == "cuda", persistent_workers=workers > 0)
    counts = data[data["split"] == "train"]["label"].value_counts().reindex(classes).values
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(device)
    log("Photos per split:", {s: len(loaders[s].dataset) for s in loaders}, "| night in test:",
        f"{100 * data.loc[data['split'] == 'test', 'night'].mean():.1f}%")
    scorer = cap.Trainer(classes, loaders, class_w, device)      # only its scores() is used
    test_df = data[data["split"] == "test"].reset_index(drop=True)

    base, base_preds = baseline_row(test_df, classes, scorer, args.full_frame)
    rows = [base]
    for key in args.models:
        name, model = train(key, len(classes), loaders, class_w, scorer, device, epochs, tag)
        rows.append(evaluate(name, model, loaders["test"], test_df, scorer, classes, device, base_preds))
        model.cpu(); del model
        if device == "cuda":
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, f"exp3_summary{tag}.csv"), index=False)
    with open(os.path.join(OUT, f"exp3_summary{tag}.json"), "w") as f:
        json.dump(table.round(4).to_dict("records"), f, indent=2)
    cols = [c for c in ["model", "macro_f1", "macro_f1_tta", "acc", "day_acc", "night_acc", "night_macro_f1",
                        "thomsons_to_grants", "grants_to_thomsons", "gain_vs_baseline", "gain_ci_low", "gain_ci_high"] if c in table]
    log("\n===== Experiment 3 summary (test, new cameras) =====")
    log(table[cols].round(3).to_string(index=False))
    log(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
