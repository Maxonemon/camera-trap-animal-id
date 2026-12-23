"""
STAGE 1 - MegaDetector pre-cropping (offline, run once). Mouhamadou Maguette Sall, CS-4212

For every photo of data/subset.csv (made by code.py):
    1. download the FULL-SIZE original (2048 x 1536) from LILA (or read it from disk if a `local_path` column exists)
    2. run MegaDetector v5a (through the `speciesnet` package) -> boxes labelled animal / human / vehicle
    3. save each box as a 256 x 256 RGB crop (box + 15% padding, made square, banner blacked out)
    4. write the metadata, keeping camera_id (= site) and sequence_id (= capture_id)

Work is done in chunks of 1,000 photos. Each finished chunk is saved on Google Drive (one zip of crops + one csv),
so if Colab disconnects you just run the same command again and it continues with the next chunk.

OUTPUT (in --out, default /content/drive/MyDrive/dl-capstone/pipeline/stage1)
    chunks/<split>_<n>_crops.zip     the crops (zip: thousands of small files on Drive are very slow)
    chunks/<split>_<n>_photos.csv    one row per photo (MegaDetector summary)
    cropped_metadata.csv             one row per crop  (all chunks together, rebuilt at the end of every run)
    photos_md.csv                    one row per photo (all chunks together)
    empty_frames.csv                 photos with NO box >= --min_conf (MegaDetector says "empty")
    stage1_log.txt

cropped_metadata.csv columns
    crop_file      name of the crop inside the zips (e.g. SER_S7_K08_1_1075_a0.jpg; a = animal, h = human, v = vehicle)
    zip            which chunk zip holds it
    file           the photo it comes from
    sequence_id    capture_id (one camera trigger = 1 to 3 photos)
    camera_id      site (e.g. K08)
    season, split  from subset.csv (split: train / val / test, the camera split used in all experiments)
    label          the photo's label (event level: every crop of the photo gets it, see GUESS 1 below)
    det_label      animal / human / vehicle (MegaDetector)
    det_conf       MegaDetector confidence of the box
    det_rank       0 = most confident box of that kind in the photo
    x, y, w, h     the box as fractions of the photo

HOW TO RUN (Colab, T4 GPU; capstone folder on Drive)
    !pip install -q speciesnet
    %cd /content/drive/MyDrive/dl-capstone/capstone      # where code.py and data/subset.csv are
    !python pipeline/stage1_megadetector_crops.py --quick          # 2 photos per class and split, ~5 min: check it works
    !python pipeline/stage1_megadetector_crops.py                  # all 59,999 middle photos, ~7 h on a T4 (resumable)
    !python pipeline/stage1_megadetector_crops.py --frames all --frames_only_other --splits val,test \
            --split_csv /content/drive/MyDrive/dl-capstone/pipeline/stage2/split_photos.csv
          # AFTER Stage 2: the OTHER photos of every val/test event (~30,000 more, ~3.5 h), for Stage 4 sequence voting
    Timing comes from the real exp2 run on a Kaggle T4: ~380 s per 1,000 photos + ~35 s download.

GUESSES
    1. Labels are per event (capture), not per box. If a photo has 2 boxes, both crops get the event label.
       In this subset each event has exactly one species, so this is right for animals, but a box on a rock
       in a "zebra" photo is labelled zebra. Stage 3 only trains on boxes >= 0.2 to limit this.
    2. Crops from photos labelled "empty" (MegaDetector false alarms) are kept with label "empty".
       Stage 3 can learn an 11th "not an animal" answer from them, which helps reject MegaDetector mistakes.
    3. Humans: the subset has no human label. Human boxes are saved and logged (det_label = human) but are not
       used for training. For Niokolo-Koba, MegaDetector's own human class is what flags people (Stage 4).
    4. Up to 3 animal boxes and 2 human boxes per photo are kept (more is rare and slows training).
"""
import os, io, sys, time, shutil, zipfile, argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True      # a few LILA originals are cut short: read what is there

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc

CHUNK = 1000
MAX_BOXES = {"animal": 3, "human": 2, "vehicle": 1}
PHOTOS_URL = "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"


def download_original(url, path):
    """Download one full-size photo (~650 KB). 3 tries. True if the file is there."""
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


def load_photos(args, log):
    """The photo list: one row per photo with file, url (or local_path), label, camera_id, sequence_id, split."""
    sub = pd.read_csv(args.csv)
    sub = sub.rename(columns={"site": "camera_id", "capture_id": "sequence_id"})
    need = {"file", "label", "camera_id", "sequence_id"}
    missing = need - set(sub.columns)
    if missing:
        sys.exit(f"{args.csv} is missing columns {missing}. Expected code.py's data/subset.csv "
                 f"(capture_id, season, site, split, label, path, url, file) or the same names with camera_id/sequence_id.")
    if args.split_csv:                       # use Stage 2's camera split (so --splits val means the NEW val cameras)
        sp = pd.read_csv(args.split_csv)
        sub["split"] = sub["sequence_id"].map(dict(zip(sp["sequence_id"], sp["split"])))
        sub = sub[sub["split"].notna()]
    if "split" not in sub:
        sub["split"] = "all"
    if "season" not in sub:
        sub["season"] = ""
    sub["frame"] = "middle"
    if args.frames == "all":
        # all photos of each event: read LILA's image list (code.py downloads it to data/)
        img_csv = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "SnapshotSerengeti_v2_1_images.csv")
        if not os.path.exists(img_csv):
            sys.exit(f"--frames all needs {img_csv} (made by code.py step 1)")
        img = pd.read_csv(img_csv, low_memory=False, usecols=["capture_id", "image_rank_in_capture", "image_path_rel"])
        img = img[img["capture_id"].isin(sub["sequence_id"])].rename(columns={"capture_id": "sequence_id"})
        fr = img.merge(sub.drop(columns=["file", "url", "frame"], errors="ignore"), on="sequence_id")
        middle = fr["image_path_rel"] == fr["path"] if "path" in fr else False
        fr["file"] = fr["sequence_id"].str.replace("#", "_") + "_r" + fr["image_rank_in_capture"].astype(str) + ".jpg"
        fr["url"] = PHOTOS_URL + fr["image_path_rel"]
        fr["frame"] = np.where(middle, "middle", "other")
        if args.frames_only_other:
            fr = fr[fr["frame"] == "other"]
        sub = fr
        log(f"--frames all: {len(sub):,} photos for {sub['sequence_id'].nunique():,} events")
    if args.splits:
        sub = sub[sub["split"].isin(args.splits.split(","))]
    failed_csv = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "failed.csv")
    if os.path.exists(failed_csv) and args.frames == "middle":
        bad = set(pd.read_csv(failed_csv)["file"])
        sub = sub[~sub["file"].isin(bad)]
    if args.quick:
        sub = sub.groupby(["split", "label"]).head(2)
    return sub.sort_values(["split", "file"]).reset_index(drop=True)


def process_chunk(name, g, args, chunks_dir, log):
    t0 = time.time()
    tmp = os.path.join(args.scratch, "originals", name)
    os.makedirs(tmp, exist_ok=True)
    if "local_path" in g:                                   # photos already on disk (e.g. a Niokolo SD card copy)
        paths = list(g["local_path"])
        ok = [os.path.exists(p) for p in paths]
    else:
        paths = [os.path.join(tmp, f) for f in g["file"]]
        with ThreadPoolExecutor(args.threads) as pool:
            ok = list(pool.map(download_original, g["url"], paths))
        # MegaDetector reads the whole folder, so the photo name must be the `file` name
    t1 = time.time()
    folder = tmp if "local_path" not in g else os.path.dirname(paths[0])
    md_json = os.path.join(args.scratch, name + "_md.json")
    if os.path.exists(md_json):                             # left by an interrupted run: start this chunk clean
        os.remove(md_json)
    preds = cc.run_megadetector(folder, md_json, log)
    photo_rows, crop_rows = [], []
    zip_name = name + "_crops.zip"
    with zipfile.ZipFile(os.path.join(chunks_dir, zip_name + ".tmp"), "w", zipfile.ZIP_STORED) as z:
        for (_, r), path, good in zip(g.iterrows(), paths, ok):
            p = preds.get(os.path.basename(path), {})
            dets = cc.detections(p, args.min_conf) if good else []
            kinds = {k: [d for d in dets if d["label"] == k] for k in MAX_BOXES}
            photo_rows.append({
                "file": r["file"], "sequence_id": r["sequence_id"], "camera_id": r["camera_id"], "season": r["season"],
                "split": r["split"], "label": r["label"], "frame": r["frame"], "downloaded": bool(good),
                "md_failed": bool(good and (not p or p.get("failures"))),
                "n_animal": len(kinds["animal"]), "n_human": len(kinds["human"]), "n_vehicle": len(kinds["vehicle"]),
                "max_animal_conf": kinds["animal"][0]["conf"] if kinds["animal"] else 0.0,
                "max_human_conf": kinds["human"][0]["conf"] if kinds["human"] else 0.0})
            keep = [(k, i, d) for k in MAX_BOXES for i, d in enumerate(kinds[k][:MAX_BOXES[k]])]
            if not keep:
                continue
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:                           # broken file: keep the photo row, skip its crops
                log(f"  cannot read {r['file']}: {e}")
                photo_rows[-1]["md_failed"] = True
                continue
            for kind, rank, d in keep:
                cname = r["file"].rsplit(".", 1)[0] + f"_{kind[0]}{rank}.jpg"
                buf = io.BytesIO()
                cc.cut_crop(img, d["bbox"], banner_frac=args.banner).save(buf, "JPEG", quality=92)
                z.writestr(cname, buf.getvalue())
                crop_rows.append({"crop_file": cname, "zip": zip_name, "file": r["file"],
                                  "sequence_id": r["sequence_id"], "camera_id": r["camera_id"], "season": r["season"],
                                  "split": r["split"], "label": r["label"], "frame": r["frame"],
                                  "det_label": kind, "det_conf": round(d["conf"], 4), "det_rank": rank,
                                  "x": round(d["bbox"][0], 4), "y": round(d["bbox"][1], 4),
                                  "w": round(d["bbox"][2], 4), "h": round(d["bbox"][3], 4)})
    os.replace(os.path.join(chunks_dir, zip_name + ".tmp"), os.path.join(chunks_dir, zip_name))
    pd.DataFrame(photo_rows).to_csv(os.path.join(chunks_dir, name + "_photos.csv"), index=False)
    pd.DataFrame(crop_rows, columns=["crop_file", "zip", "file", "sequence_id", "camera_id", "season", "split", "label",
                                     "frame", "det_label", "det_conf", "det_rank", "x", "y", "w", "h"]
                 ).to_csv(os.path.join(chunks_dir, name + "_crops.csv"), index=False)
    if "local_path" not in g:
        shutil.rmtree(tmp, ignore_errors=True)               # free the disk: originals are big
    open(os.path.join(chunks_dir, name + ".done"), "w").write("ok")
    pr = pd.DataFrame(photo_rows)
    log(f"chunk {name}: {sum(ok)}/{len(g)} photos ok ({t1 - t0:.0f} s download) | MegaDetector {time.time() - t1:.0f} s | "
        f"animal box: {(pr['n_animal'] > 0).mean():.1%} | human box: {(pr['n_human'] > 0).mean():.1%} | {len(crop_rows)} crops")


def main():
    ap = argparse.ArgumentParser(description="Stage 1: MegaDetector crops")
    ap.add_argument("--csv", default="data/subset.csv", help="photo list (code.py's data/subset.csv)")
    ap.add_argument("--out", default="/content/drive/MyDrive/dl-capstone/pipeline/stage1",
                    help="results folder (put it on Google Drive so it survives disconnects)")
    ap.add_argument("--scratch", default="/content/scratch", help="fast local disk for the big originals")
    ap.add_argument("--min_conf", type=float, default=0.10, help="boxes below this are ignored (0.10 like exp2)")
    ap.add_argument("--banner", type=float, default=cc.SERENGETI_BANNER,
                    help="bottom fraction to black out in crops (Serengeti 22/256; use 0 for other cameras)")
    ap.add_argument("--frames", choices=["middle", "all"], default="middle",
                    help="middle = one photo per event (what all experiments used); all = every photo of the event")
    ap.add_argument("--frames_only_other", action="store_true",
                    help="with --frames all: skip the middle photos (already done by a normal run)")
    ap.add_argument("--splits", default="", help="only these splits, e.g. val,test")
    ap.add_argument("--split_csv", default="", help="Stage 2 split_photos.csv: take the split from there")
    ap.add_argument("--threads", type=int, default=32, help="parallel downloads")
    ap.add_argument("--quick", action="store_true", help="2 photos per class and split, to check everything works")
    ap.add_argument("--shard", default="", help="k/n: only every n-th chunk starting at k (two GPUs on one split); "
                    "skips the final merge, run once more without --shard to merge")
    args = ap.parse_args()

    tag = ("_quick" if args.quick else "") + ("_allframes" if args.frames == "all" else "")
    args.out = args.out + tag
    chunks_dir = os.path.join(args.out, "chunks")
    # one scratch folder per run, so a middle run and an all-frames run never mix photos or MegaDetector files
    args.scratch = os.path.join(args.scratch, os.path.basename(args.out.rstrip("/")))
    os.makedirs(chunks_dir, exist_ok=True); os.makedirs(args.scratch, exist_ok=True)
    log = cc.Logger(os.path.join(args.out, "stage1_log.txt"))
    log(f"\n######## Stage 1 started {time.strftime('%Y-%m-%d %H:%M')} | frames={args.frames} | quick={args.quick} ########")

    sub = load_photos(args, log)
    log(f"{len(sub):,} photos | per split: {sub['split'].value_counts().to_dict()} | cameras: {sub['camera_id'].nunique()}")
    jobs = []
    for split, g in sub.groupby("split", sort=False):
        for i in range(0, len(g), CHUNK):
            jobs.append((f"{split}_{i // CHUNK:03d}", g.iloc[i:i + CHUNK]))
    todo = [(n, g) for n, g in jobs if not os.path.exists(os.path.join(chunks_dir, n + ".done"))]
    log(f"{len(jobs)} chunks, {len(jobs) - len(todo)} already done, {len(todo)} to do "
        f"(~{len(todo) * 7} min on a T4)")
    if args.shard:
        k, n_sh = map(int, args.shard.split("/"))
        todo = todo[k::n_sh]
        log(f"shard {args.shard}: {len(todo)} chunks")
    for n, g in todo:
        process_chunk(n, g, args, chunks_dir, log)
    if args.shard:
        return

    # ----- put all chunks together -----
    photos = pd.concat([pd.read_csv(os.path.join(chunks_dir, n + "_photos.csv")) for n, _ in jobs], ignore_index=True)
    crops = pd.concat([pd.read_csv(os.path.join(chunks_dir, n + "_crops.csv")) for n, _ in jobs], ignore_index=True)
    photos.to_csv(os.path.join(args.out, "photos_md.csv"), index=False)
    crops.to_csv(os.path.join(args.out, "cropped_metadata.csv"), index=False)
    empty = photos[(photos["n_animal"] == 0) & (photos["n_human"] == 0) & (photos["n_vehicle"] == 0)]
    empty.to_csv(os.path.join(args.out, "empty_frames.csv"), index=False)

    log("\n===== Stage 1 summary =====")
    log(f"photos: {len(photos):,} | download failed: {(~photos['downloaded']).sum()} | MegaDetector failed: {photos['md_failed'].sum()}")
    log(f"crops: {len(crops):,} | by kind: {crops['det_label'].value_counts().to_dict()}")
    log(f"empty frames (no box >= {args.min_conf}): {len(empty):,} -> empty_frames.csv")
    is_empty = photos["label"] == "empty"
    if is_empty.any() and (~is_empty).any():
        for t in [0.1, 0.2, 0.3, 0.5]:
            found = (photos.loc[~is_empty, "max_animal_conf"] >= t).mean()
            kept = (photos.loc[is_empty, "max_animal_conf"] < t).mean()
            log(f"  MegaDetector alone at {t:.1f}: animals found {found:.3f} | empty photos kept empty {kept:.3f}")
    log("animal crops per label and split (boxes >= 0.2):")
    a = crops[(crops["det_label"] == "animal") & (crops["det_conf"] >= 0.2)]
    log(pd.crosstab(a["label"], a["split"], margins=True).to_string())
    if (crops["det_label"] == "human").any():
        h = crops[crops["det_label"] == "human"]
        log(f"human boxes: {len(h)} in {h['file'].nunique()} photos (labels of those photos: {h['label'].value_counts().head(5).to_dict()})")
    log(f"Saved in {args.out}: cropped_metadata.csv, photos_md.csv, empty_frames.csv, chunks/*.zip")


if __name__ == "__main__":
    main()
