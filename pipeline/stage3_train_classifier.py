"""
STAGE 3 - crop classifier: ConvNeXt-Tiny (ImageNet-22k) on MegaDetector crops. Mouhamadou Maguette Sall, CS-4212

Trains an 11-answer classifier on the 256 x 256 crops of Stage 1, with the camera split of Stage 2.
The 11th answer "empty" is learnt from MegaDetector false alarms on empty photos (crops of photos labelled empty).

Recipe (T4 friendly): timm convnext_tiny.fb_in22k_ft_in1k at 256 px, AdamW, 1 warm-up epoch then cosine,
mixed precision (torch.amp), RandAugment + flip + colour jitter + random erasing, Mixup/CutMix, label smoothing 0.1,
EMA of the weights, and either a sqrt class-balanced sampler or class-balanced focal loss (--balance).

How a PHOTO gets its answer (this is what macro-F1 is computed on, like every result so far):
    no animal box >= t (MegaDetector)  -> empty
    otherwise                          -> average the crop probabilities of the photo (weighted by box confidence), argmax
    t is fixed at 0.15 during training; at the end it is chosen on VAL and used once on TEST.

Every epoch it logs crop-level and photo-level VAL macro-F1 + per-class F1, and keeps the best checkpoint
(photo-level val macro-F1). It saves a checkpoint every epoch on Drive: run the same command again after a
Colab disconnect and it continues.

OUTPUT (in --out/<run>, on Drive)
    best.pt  last.pt  history.csv  log.txt
    crop_probs_val.csv / crop_probs_test.csv   probabilities of every crop (used by Stage 4 sequence voting)
    photo_results_val.csv / photo_results_test.csv
    confusion_val.png  confusion_test.png  results.json  model_card.json

HOW TO RUN (Colab, T4, after Stages 1 and 2)
    !pip install -q timm
    !python pipeline/stage3_train_classifier.py --quick         # 1 epoch on a few crops, checks everything works
    !python pipeline/stage3_train_classifier.py                 # 25 epochs, about 3 h on a T4 (guess: 7 min/epoch)
    !python pipeline/stage3_train_classifier.py --model tf_efficientnetv2_s.in21k_ft_in1k --batch 48 --run effv2s
"""
import os, sys, io, json, time, math, zipfile, argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc
from balance import make_weighted_sampler, ClassBalancedFocalLoss, class_counts

C2I = {c: i for i, c in enumerate(cc.CLASSES)}
E = C2I["empty"]


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def unzip_crops(chunks_dirs, dest, log):
    """Stage 1 keeps crops in one zip per chunk on Drive; training reads them from the fast local disk."""
    os.makedirs(dest, exist_ok=True)
    n = 0
    for d in chunks_dirs:
        if not os.path.isdir(d):
            continue
        for z in sorted(f for f in os.listdir(d) if f.endswith("_crops.zip")):
            marker = os.path.join(dest, "." + os.path.basename(d.rstrip('/')) + "_" + z)
            if not os.path.exists(marker):
                with zipfile.ZipFile(os.path.join(d, z)) as f:
                    f.extractall(dest)
                open(marker, "w").write("ok"); n += 1
    log(f"unzipped {n} new crop zips into {dest}")


class Crops(Dataset):
    def __init__(self, df, folder, tf):
        self.paths = [os.path.join(folder, f) for f in df["crop_file"]]
        self.y = df["y"].values
        self.tf = tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.y[i])


def make_transforms(size, mean, std):
    train = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ColorJitter(0.2, 0.2, 0.1),
        transforms.ToTensor(), transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, value="random")])
    evalt = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    return train, evalt


# ---------------------------------------------------------------------
# Photo-level answers from crop probabilities
# ---------------------------------------------------------------------
def photo_probs(photos, crops, probs):
    """For each photo: confidence-weighted mean of its crops' probabilities (zeros if it has no crop)."""
    df = pd.DataFrame(probs, columns=cc.CLASSES)
    df["file"] = crops["file"].values
    w = crops["det_conf"].values[:, None]
    df[cc.CLASSES] = df[cc.CLASSES].values * w
    df["w"] = w[:, 0]
    g = df.groupby("file")[cc.CLASSES + ["w"]].sum()
    g[cc.CLASSES] = g[cc.CLASSES].values / np.maximum(g[["w"]].values, 1e-9)
    return g.reindex(photos["file"]).fillna(0.0)[cc.CLASSES].values


def photo_answers(photos, pp, t):
    """MegaDetector decides empty (no animal box >= t); otherwise the crop classifier decides (11 answers)."""
    pred = pp.argmax(1)
    pred[(photos["max_animal_conf"].values < t) | (pp.sum(1) == 0)] = E
    return pred


# ---------------------------------------------------------------------
# Model, training, evaluation
# ---------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    model.eval(); out = []
    for x, _ in loader:
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().softmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(cc.CLASSES)))


def per_class_text(f1):
    return " ".join(f"{c[:6]} {v:.2f}" for c, v in zip(cc.CLASSES, f1))


def plot_cm(cm, title, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cc.CLASSES))); ax.set_xticklabels(cc.CLASSES, rotation=60, ha="right")
    ax.set_yticks(range(len(cc.CLASSES))); ax.set_yticklabels(cc.CLASSES)
    for i in range(len(cc.CLASSES)):
        for j in range(len(cc.CLASSES)):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Stage 3: crop classifier")
    ap.add_argument("--stage1", default="/content/drive/MyDrive/dl-capstone/pipeline/stage1")
    ap.add_argument("--stage1_frames", default="", help="Stage 1 --frames all output (optional, only its chunks are unzipped)")
    ap.add_argument("--stage2", default="", help="default: <stage1>/../stage2")
    ap.add_argument("--out", default="/content/drive/MyDrive/dl-capstone/pipeline/stage3")
    ap.add_argument("--run", default="convnext_t")
    ap.add_argument("--local", default="/content/crops", help="fast local disk for the unzipped crops")
    ap.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--warmup", type=float, default=1.0, help="warm-up epochs")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4, help="GUESS for ConvNeXt-T fine-tuning, batch 64")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.2, help="Mixup alpha (0 = off)")
    ap.add_argument("--cutmix", type=float, default=1.0, help="CutMix alpha (0 = off)")
    ap.add_argument("--mix_prob", type=float, default=0.5, help="share of batches that get Mixup or CutMix")
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--balance", choices=["sampler", "focal", "none"], default="sampler",
                    help="sampler = sqrt class-balanced sampling + CE; focal = class-balanced focal loss")
    ap.add_argument("--ema", type=float, default=0.9998, help="EMA decay (0 = off)")
    ap.add_argument("--min_conf", type=float, default=0.2, help="crops below this box confidence are not used")
    ap.add_argument("--t_train", type=float, default=0.15, help="MegaDetector empty threshold during training")
    ap.add_argument("--patience", type=int, default=6, help="stop after this many epochs without val improvement")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true", help="only for offline tests")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    import timm
    from timm.data import Mixup
    from timm.loss import SoftTargetCrossEntropy

    s1 = args.stage1.rstrip("/")
    stage2 = args.stage2 or os.path.join(os.path.dirname(s1), os.path.basename(s1).replace("stage1", "stage2", 1))
    run_dir = os.path.join(args.out, args.run + ("_quick" if args.quick else ""))
    os.makedirs(run_dir, exist_ok=True)
    log = cc.Logger(os.path.join(run_dir, "log.txt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42)
    log(f"\n######## Stage 3 {args.run} started {time.strftime('%Y-%m-%d %H:%M')} | {args.model} | device {device} ########")
    log(json.dumps(vars(args)))

    # ---- data ----
    photos = pd.read_csv(os.path.join(stage2, "split_photos.csv"))
    crops = pd.read_csv(os.path.join(stage2, "split_crops.csv"))
    photos = photos[photos["frame"] == "middle"].reset_index(drop=True)
    crops = crops[(crops["det_label"] == "animal") & (crops["det_conf"] >= args.min_conf) & (crops["frame"] == "middle")]
    crops = crops.assign(y=crops["label"].map(C2I)).reset_index(drop=True)
    if args.quick:
        crops = crops.groupby(["split", "label"]).head(3).reset_index(drop=True)
        photos = photos[photos["file"].isin(crops["file"]) | (photos["label"] == "empty")]
        photos = photos.groupby(["split", "label"]).head(3).reset_index(drop=True)
        args.epochs, args.warmup = 1, 0.2
    unzip_crops([os.path.join(s1, "chunks")], args.local, log)
    split = {s: crops[crops["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    ph = {s: photos[photos["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    log("training crops per class:", split["train"]["label"].value_counts().reindex(cc.CLASSES).fillna(0).astype(int).to_dict())
    log(f"crops train/val/test: {len(split['train'])}/{len(split['val'])}/{len(split['test'])} | "
        f"photos val/test: {len(ph['val'])}/{len(ph['test'])}")

    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=len(cc.CLASSES),
                              drop_path_rate=args.drop_path)
    cfg = model.pretrained_cfg
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    train_tf, eval_tf = make_transforms(args.img, mean, std)
    model.to(device)

    counts = class_counts(split["train"]["y"], len(cc.CLASSES))
    sampler = make_weighted_sampler(split["train"]["y"], len(cc.CLASSES)) if args.balance == "sampler" else None
    train_dl = DataLoader(Crops(split["train"], args.local, train_tf), batch_size=args.batch, sampler=sampler,
                          shuffle=sampler is None, num_workers=args.workers, pin_memory=True, drop_last=len(split["train"]) > args.batch,
                          persistent_workers=args.workers > 0)
    eval_dl = {s: DataLoader(Crops(split[s], args.local, eval_tf), batch_size=args.batch * 2, num_workers=args.workers,
                             pin_memory=True) for s in ["val", "test"]}

    mix_on = args.mixup > 0 or args.cutmix > 0
    mixer = Mixup(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, prob=args.mix_prob, label_smoothing=args.smoothing,
                  num_classes=len(cc.CLASSES)) if mix_on else None
    if args.balance == "focal":   # smoothing already inside the Mixup targets when Mixup is on
        loss_fn = ClassBalancedFocalLoss(counts, smoothing=0.0 if mix_on else args.smoothing).to(device)
    elif mix_on:
        loss_fn = SoftTargetCrossEntropy()
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, len(train_dl))
    total, warm = args.epochs * steps_per_epoch, int(args.warmup * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ema = timm.utils.ModelEmaV3(model, decay=args.ema) if args.ema > 0 else None

    # ---- resume ----
    start, best, bad, history = 1, -1.0, 0, []
    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema"):
            ema.module.load_state_dict(ck["ema"])
        start, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        log(f"resumed after epoch {ck['epoch']} (best val photo macro-F1 {best:.4f})")

    def evaluate(net, s, t):
        probs = predict(net, eval_dl[s], device)
        crop_f1 = cc.macro_f1(split[s]["y"].values, probs.argmax(1))[0] if len(probs) else float("nan")
        pp = photo_probs(ph[s], split[s], probs)
        y = ph[s]["label"].map(C2I).values
        res = cc.macro_f1(y, photo_answers(ph[s], pp, t))
        return probs, pp, crop_f1, res

    for ep in range(start, args.epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if mixer is not None and len(x) % 2 == 0:
                x, yt = mixer(x, y)
            else:
                yt = y if not mix_on else torch.nn.functional.one_hot(y, len(cc.CLASSES)).float() * (1 - args.smoothing) + args.smoothing / len(cc.CLASSES)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                loss = loss_fn(model(x), yt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema.update(model)
            tot += loss.item() * len(x); n += len(x)
        net = ema.module if ema is not None else model
        _, _, crop_f1, (f1, f1c, _, _, _) = evaluate(net, "val", args.t_train)
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_crop_macro_f1": crop_f1, "val_photo_macro_f1": f1,
                        **{f"f1_{c}": v for c, v in zip(cc.CLASSES, f1c)}, "lr": opt.param_groups[0]["lr"],
                        "seconds": time.time() - t0})
        log(f"epoch {ep}/{args.epochs}: loss {tot / max(n, 1):.3f} | val crop macro-F1 {crop_f1:.4f} | "
            f"val PHOTO macro-F1 {f1:.4f} | {time.time() - t0:.0f} s\n    per-class F1: {per_class_text(f1c)}")
        if f1 > best:
            best, bad = f1, 0
            torch.save({"model": net.state_dict(), "arch": args.model, "img": args.img, "classes": cc.CLASSES,
                        "mean": list(mean), "std": list(std), "epoch": ep, "val_photo_macro_f1": f1},
                       os.path.join(run_dir, "best.pt"))
            log(f"    new best -> best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ema": ema.module.state_dict() if ema is not None else None,
                    "epoch": ep, "best": best, "bad": bad, "history": history}, last + ".tmp")
        os.replace(last + ".tmp", last)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        if bad >= args.patience:
            log(f"early stopping (no val improvement for {args.patience} epochs)")
            break

    # ---- final: best checkpoint, MegaDetector threshold chosen on VAL, used once on TEST ----
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    log(f"\n===== best epoch {ck['epoch']} (val photo macro-F1 {ck['val_photo_macro_f1']:.4f}) =====")
    results = {}
    out = {}
    for s in ["val", "test"]:
        probs, pp, crop_f1, _ = evaluate(model, s, args.t_train)
        out[s] = (probs, pp, crop_f1)
        pd.concat([split[s][["crop_file", "file", "sequence_id", "camera_id", "label", "det_conf"]],
                   pd.DataFrame(probs, columns=cc.CLASSES)], axis=1).to_csv(os.path.join(run_dir, f"crop_probs_{s}.csv"), index=False)
    yv = ph["val"]["label"].map(C2I).values
    grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    t_best = max(grid, key=lambda t: cc.macro_f1(yv, photo_answers(ph["val"], out["val"][1], t))[0])
    log(f"MegaDetector empty threshold chosen on val: {t_best}")
    for s in ["val", "test"]:
        y = ph[s]["label"].map(C2I).values
        pred = photo_answers(ph[s], out[s][1], t_best)
        f1, f1c, prec, rec, cm = cc.macro_f1(y, pred)
        results[s] = {"photo_macro_f1": f1, "crop_macro_f1": out[s][2], "accuracy": float((y == pred).mean()),
                      "per_class_f1": dict(zip(cc.CLASSES, np.round(f1c, 4).tolist())),
                      "photos": int(len(y)), "md_threshold": t_best}
        log(f"{s.upper()}: photo macro-F1 {f1:.4f} | accuracy {(y == pred).mean():.4f} | crop macro-F1 {out[s][2]:.4f}\n"
            f"    per-class F1: {per_class_text(f1c)}")
        plot_cm(cm, f"{args.run} - {s} photos (macro-F1 {f1:.3f})", os.path.join(run_dir, f"confusion_{s}.png"))
        pd.DataFrame({"file": ph[s]["file"], "sequence_id": ph[s]["sequence_id"], "camera_id": ph[s]["camera_id"],
                      "label": ph[s]["label"], "pred": [cc.CLASSES[i] for i in pred],
                      "max_animal_conf": ph[s]["max_animal_conf"], **{c: out[s][1][:, i] for i, c in enumerate(cc.CLASSES)}}
                     ).to_csv(os.path.join(run_dir, f"photo_results_{s}.csv"), index=False)
    log(f"reference: old ResNet-50 0.780 | full frame 0.875 | exp2 MD + crop/full mix 0.905 | ConvNeXt-T full frame 0.911 (all TEST)")
    json.dump(results, open(os.path.join(run_dir, "results.json"), "w"), indent=2)
    json.dump({"arch": args.model, "img": args.img, "classes": cc.CLASSES, "mean": list(mean), "std": list(std),
               "md_threshold": t_best, "crop_min_conf": args.min_conf, "pad": cc.PAD, "weights": "best.pt"},
              open(os.path.join(run_dir, "model_card.json"), "w"), indent=2)
    log(f"Saved in {run_dir}")


if __name__ == "__main__":
    main()
