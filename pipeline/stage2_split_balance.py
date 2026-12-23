"""
STAGE 2 - leakage-free camera split + class balance check. Mouhamadou Maguette Sall, CS-4212

Reads Stage 1's cropped_metadata.csv + photos_md.csv and gives every photo and crop a split, grouped by CAMERA:
a camera's background is only ever in one split, so the model can't score well by memorising backgrounds.

Two modes
    --mode regroup (default) : TEST = the official LILA test cameras (46 cameras, the same test set as every result so
                               far: 0.780, 0.875, 0.905, 0.911), untouched. The other cameras are split 80% TRAIN /
                               20% VAL with StratifiedGroupKFold (groups = camera, stratified by label).
    --mode keep              : keep code.py's split (val = 17 cameras, ~10%), to compare 1:1 with the old experiments.

Why keep a separate test set instead of only train/val 80/20:
    the checkpoint is chosen on val (best macro-F1 epoch), so val macro-F1 is a bit too optimistic.
    The test cameras are never used for any choice, so their number is the honest one for the report.

OUTPUT (in --out, default next to the Stage 1 results)
    split_photos.csv      one row per photo: file, sequence_id, camera_id, label, split
    split_crops.csv       cropped_metadata.csv + the new split column
    class_counts.csv      photos and crops per class and split
    stage2_log.txt

HOW TO RUN (Colab, after Stage 1; takes seconds, no GPU)
    !python pipeline/stage2_split_balance.py --stage1 /content/drive/MyDrive/dl-capstone/pipeline/stage1
"""
import os, sys, time, argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc


def regroup(photos, val_share, seed, log):
    """Train/val split of the non-test cameras, grouped by camera, stratified by label.
    Tries several shuffles and keeps the one whose per-class val share is closest to val_share."""
    pool = photos[photos["split"] != "test"].reset_index(drop=True)
    n_splits = max(2, min(round(1 / val_share), int(pool["label"].value_counts().min())))  # tiny test sets
    best = None
    for s in range(seed, seed + 20):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
        for _, val_idx in sgkf.split(pool, pool["label"], groups=pool["camera_id"]):
            is_val = np.zeros(len(pool), bool); is_val[val_idx] = True
            share = pd.Series(is_val).groupby(pool["label"]).mean()
            # a class missing from val is heavily penalised (only accepted if nothing else is possible)
            err = float((share - val_share).abs().max()) + (10.0 if share.min() == 0 else 0.0)
            if best is None or err < best[0]:
                best = (err, s, set(pool.loc[is_val, "camera_id"]))
    err, s, val_cams = best
    log(f"regroup: {n_splits}-fold StratifiedGroupKFold, best shuffle seed {s}: val share per class is within "
        f"{err:.3f} of {val_share:.2f} | val cameras: {len(val_cams)}")
    new = photos["split"].copy()
    rest = photos["split"] != "test"
    new[rest] = np.where(photos.loc[rest, "camera_id"].isin(val_cams), "val", "train")
    return new


def main():
    ap = argparse.ArgumentParser(description="Stage 2: camera split + class balance")
    ap.add_argument("--stage1", default="/content/drive/MyDrive/dl-capstone/pipeline/stage1", help="Stage 1 output folder")
    ap.add_argument("--out", default="", help="output folder (default: <stage1>/../stage2)")
    ap.add_argument("--mode", choices=["regroup", "keep"], default="regroup")
    ap.add_argument("--val_share", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_min_conf", type=float, default=0.2, help="crop confidence used for training counts")
    args = ap.parse_args()
    s1 = args.stage1.rstrip("/")
    out = args.out or os.path.join(os.path.dirname(s1), os.path.basename(s1).replace("stage1", "stage2", 1))
    os.makedirs(out, exist_ok=True)
    log = cc.Logger(os.path.join(out, "stage2_log.txt"))
    log(f"\n######## Stage 2 started {time.strftime('%Y-%m-%d %H:%M')} | mode={args.mode} ########")

    photos = pd.read_csv(os.path.join(args.stage1, "photos_md.csv"))
    crops = pd.read_csv(os.path.join(args.stage1, "cropped_metadata.csv"))
    photos = photos[photos["downloaded"]].reset_index(drop=True)
    log(f"Stage 1: {len(photos):,} photos, {len(crops):,} crops, {photos['camera_id'].nunique()} cameras")

    photos["split"] = regroup(photos, args.val_share, args.seed, log) if args.mode == "regroup" else photos["split"]
    split_of = dict(zip(photos["file"], photos["split"]))
    crops["split"] = crops["file"].map(split_of)
    crops = crops[crops["split"].notna()]

    # ---- leakage check: no camera in two splits, no event in two splits ----
    cams = photos.groupby("camera_id")["split"].nunique()
    seqs = photos.groupby("sequence_id")["split"].nunique()
    assert (cams == 1).all(), f"cameras in 2 splits: {list(cams[cams > 1].index)[:10]}"
    assert (seqs == 1).all(), "an event is in 2 splits"
    log("leakage check passed: every camera and every event is in exactly one split")
    log("cameras per split:", photos.groupby("split")["camera_id"].nunique().reindex(["train", "val", "test"]).to_dict())

    # ---- class distributions ----
    ph = pd.crosstab(photos["label"], photos["split"]).reindex(columns=["train", "val", "test"]).fillna(0).astype(int)
    tr = crops[(crops["det_label"] == "animal") & (crops["det_conf"] >= args.train_min_conf)]
    cr = pd.crosstab(tr["label"], tr["split"]).reindex(index=cc.CLASSES, columns=["train", "val", "test"]).fillna(0).astype(int)
    log("\nPHOTOS per class and split (one photo = one event in the middle-frame set):")
    log(ph.assign(val_share=(ph["val"] / (ph["train"] + ph["val"])).round(3)).to_string())
    log(f"\nANIMAL CROPS (box >= {args.train_min_conf}) per class and split. 'empty' = MegaDetector false alarms on empty photos:")
    log(cr.to_string())
    c = cr["train"].values.astype(float)
    nz = c[c > 0]
    log(f"train crop imbalance: largest / smallest class = {nz.max() / nz.min():.2f}")
    from balance import class_balanced_weights   # torch-free part is fine to import here
    w = class_balanced_weights(c, beta=0.999)
    log("class-balanced loss weights (beta 0.999, mean 1): " +
        ", ".join(f"{k} {v:.2f}" for k, v in zip(cc.CLASSES, w)))
    log("sampler draw share per class (sqrt balancing): " +
        ", ".join(f"{k} {v:.3f}" for k, v in zip(cc.CLASSES, (np.sqrt(c) / np.sqrt(c).sum()))))

    photos[["file", "sequence_id", "camera_id", "season", "label", "split", "frame", "n_animal", "n_human",
            "max_animal_conf", "max_human_conf"]].to_csv(os.path.join(out, "split_photos.csv"), index=False)
    crops.to_csv(os.path.join(out, "split_crops.csv"), index=False)
    pd.concat({"photos": ph, "animal_crops": cr}, axis=1).to_csv(os.path.join(out, "class_counts.csv"))
    log(f"\nSaved in {out}: split_photos.csv, split_crops.csv, class_counts.csv")


if __name__ == "__main__":
    main()
