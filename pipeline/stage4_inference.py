"""
Stage 4: sequence (burst) voting + offline inference tool for park rangers.
Mouhamadou Maguette Sall, CS-4212

Two commands:

  1) eval    Measure what sequence voting adds on the Serengeti val/test cameras.
             A camera-trap "event" (sequence_id) is a burst of 1-3 photos. Stage 3 used only the middle photo.
             Here the other photos of the burst are classified too and their probabilities are averaged.
             Needs: the Stage 3 run folder + a Stage 1 run with --frames all (other photos of each event).
             Prints middle-only vs sequence macro-F1 on val and test, and a camera bootstrap 95% CI of the gain.

      python pipeline/stage4_inference.py eval \
          --run /content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t \
          --frames /content/drive/MyDrive/dl-capstone/pipeline/stage1_allframes

  2) folder  process_camera_trap_folder(input_dir, output_csv): raw SD-card folder -> CSV for rangers.
             MegaDetector flags Human / Animal / Empty, the Stage 3 classifier names every animal crop,
             photos are grouped into sequences by EXIF time (per camera folder) and the sequence votes.

      python pipeline/stage4_inference.py folder --input /content/sdcard --output /content/sdcard_results.csv \
          --run /content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t

Outputs of "folder":
    <output>.csv              one row per photo (file, camera, time, sequence, status, species, confidence, review flag)
    <output>_sequences.csv    one row per sequence (the line a ranger reads first)
    <output>_megadetector.json   raw MegaDetector boxes (kept so the run can be re-checked)

Offline use (no internet at the park):
    - Copy the Stage 3 run folder (best.pt + model_card.json; best.pt holds all weights, no timm download needed).
    - Copy a SpeciesNet model folder that already contains the MegaDetector weights (run once with internet,
      then point --sn_model / env SN_MODEL at that folder). pip wheels for torch, timm, speciesnet installed beforehand.

GUESSES (to check on real data):
    G1  Sequence gap 30 s: photos from the same camera folder less than 30 s apart are one sequence.
        Serengeti cameras take bursts ~1 s apart; Niokolo cameras may use other settings.
    G2  Human threshold 0.2 (a missed person is worse than a false alarm for park security).
    G3  "needs_review" when the sequence confidence is below 0.5. The model only knows the 10 Serengeti species:
        at Niokolo-Koba most animals (e.g. kob, roan, baboon, warthog is shared) will be WRONG names with low
        confidence, so every Niokolo answer should be treated as "animal present" until the model is retrained.
"""
import os, sys, json, time, argparse, subprocess, glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile, ExifTags
ImageFile.LOAD_TRUNCATED_IMAGES = True      # SD cards often hold a few cut-short photos

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


# ---------------------------------------------------------------------
# Model loading and crop classification
# ---------------------------------------------------------------------
def load_classifier(run_dir, device=None):
    """best.pt + model_card.json from Stage 3 -> (model, card, eval transform, device). No internet needed."""
    import timm
    from torchvision import transforms
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    card = json.load(open(os.path.join(run_dir, "model_card.json")))
    ck = torch.load(os.path.join(run_dir, card.get("weights", "best.pt")), map_location=device, weights_only=False)
    model = timm.create_model(card["arch"], pretrained=False, num_classes=len(card["classes"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((card["img"], card["img"])), transforms.ToTensor(),
                             transforms.Normalize(card["mean"], card["std"])])
    return model, card, tf, device


class _Images(Dataset):
    """Items are either crop file paths, or (photo path, bbox) pairs that are cut on the fly."""
    def __init__(self, items, tf, banner_frac=0.0, pad=cc.PAD):
        self.items, self.tf, self.banner, self.pad = items, tf, banner_frac, pad
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        if isinstance(it, str):
            img = Image.open(it).convert("RGB")
        else:
            img = cc.cut_crop(Image.open(it[0]).convert("RGB"), it[1], self.banner, self.pad)
        return self.tf(img), 0


@torch.no_grad()
def classify(model, items, tf, device, batch=64, workers=2, tta=False, banner_frac=0.0):
    """Softmax probabilities (n x n_classes). tta=True also averages the horizontally flipped crop."""
    dl = DataLoader(_Images(items, tf, banner_frac), batch_size=batch, num_workers=workers)
    out = []
    for x, _ in dl:
        x = x.to(device)
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            p = model(x).float().softmax(1)
            if tta:
                p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.num_classes if hasattr(model, "num_classes") else 11))


def weighted_photo_probs(keys, crop_keys, crop_conf, probs, n_classes):
    """Per photo: MegaDetector-confidence-weighted mean of its crops' probabilities (zeros if no crop)."""
    df = pd.DataFrame(probs * np.asarray(crop_conf)[:, None])
    df["w"] = np.asarray(crop_conf)
    df["k"] = list(crop_keys)
    g = df.groupby("k").sum()
    pp = g[list(range(n_classes))].values / np.maximum(g[["w"]].values, 1e-9)
    return pd.DataFrame(pp, index=g.index).reindex(list(keys)).fillna(0.0).values


# ---------------------------------------------------------------------
# Sequence voting (shared by eval and folder)
# ---------------------------------------------------------------------
def sequence_vote(seq_ids, pp, max_conf, t, empty_idx, weighted=True):
    """seq_ids, pp (photo probs), max_conf (best animal box per photo) -> per-sequence probs, answer.
    Only photos with an animal box >= t vote. A sequence with no such photo is 'empty'.
    weighted=True: each photo's vote counts by its MegaDetector confidence (sharp, close animal > blurry edge)."""
    df = pd.DataFrame(pp)
    n = pp.shape[1]
    vote = (np.asarray(max_conf) >= t) & (pp.sum(1) > 0)
    w = np.where(vote, np.asarray(max_conf) if weighted else 1.0, 0.0)
    df = df.mul(w, axis=0)
    df["w"] = w
    df["s"] = list(seq_ids)
    g = df.groupby("s", sort=False).sum()
    sp = g[list(range(n))].values / np.maximum(g[["w"]].values, 1e-9)
    ans = sp.argmax(1)
    ans[g["w"].values == 0] = empty_idx
    return g.index.values, sp, ans


def camera_bootstrap_gain(y, p_new, p_old, cams, n=1000, seed=0):
    """95% CI of macro-F1(new) - macro-F1(old), resampling whole cameras (photos of one camera are not independent)."""
    rng = np.random.default_rng(seed)
    cams = np.asarray(cams)
    uc = np.unique(cams)
    idx = {c: np.where(cams == c)[0] for c in uc}
    gains = []
    for _ in range(n):
        pick = np.concatenate([idx[c] for c in rng.choice(uc, len(uc), replace=True)])
        gains.append(cc.macro_f1(y[pick], p_new[pick])[0] - cc.macro_f1(y[pick], p_old[pick])[0])
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


# ---------------------------------------------------------------------
# 1) eval: middle photo only vs whole sequence, Serengeti val/test
# ---------------------------------------------------------------------
def run_eval(args):
    from stage3_train_classifier import unzip_crops, plot_cm
    log = cc.Logger(os.path.join(args.run, "stage4_eval_log.txt"))
    log(f"\n######## Stage 4 eval {time.strftime('%Y-%m-%d %H:%M')} ########\n{json.dumps(vars(args))}")
    C = cc.CLASSES; E = C.index("empty"); C2I = {c: i for i, c in enumerate(C)}

    # middle photos: Stage 3 already has their photo probabilities
    mid = {s: pd.read_csv(os.path.join(args.run, f"photo_results_{s}.csv")) for s in ["val", "test"]}
    rows = []
    for s, d in mid.items():
        d = d.assign(split=s, frame="middle")
        rows.append(d[["file", "sequence_id", "camera_id", "label", "split", "frame", "max_animal_conf"] + C])

    # other photos of each event: classify their crops now
    if args.frames:
        model, card, tf, device = load_classifier(args.run)
        ph = pd.read_csv(os.path.join(args.frames, "photos_md.csv"))
        cr = pd.read_csv(os.path.join(args.frames, "cropped_metadata.csv"))
        keep = set(pd.concat(mid.values())["sequence_id"])
        ph = ph[(ph["frame"] == "other") & ph["sequence_id"].isin(keep)].reset_index(drop=True)
        ph = ph[ph["downloaded"].astype(bool) & ~ph["md_failed"].astype(bool)].reset_index(drop=True)
        cr = cr[(cr["frame"] == "other") & cr["file"].isin(ph["file"]) & (cr["det_label"] == "animal")
                & (cr["det_conf"] >= card["crop_min_conf"])].reset_index(drop=True)
        log(f"other photos: {len(ph):,} | their animal crops: {len(cr):,}")
        unzip_crops([os.path.join(args.frames, "chunks")], args.local, log)
        t0 = time.time()
        probs = classify(model, [os.path.join(args.local, f) for f in cr["crop_file"]], tf, device,
                         args.batch, args.workers, args.tta)
        log(f"classified {len(cr):,} crops in {time.time() - t0:.0f} s")
        pp = weighted_photo_probs(ph["file"], cr["file"], cr["det_conf"], probs, len(C))
        # split of each event = split of its middle photo (Stage 2 camera split)
        s_of = pd.concat([d.assign(split=s)[["sequence_id", "split"]] for s, d in mid.items()]).drop_duplicates("sequence_id")
        o = ph.drop(columns=["split"], errors="ignore").merge(s_of, on="sequence_id", how="left")
        o = pd.concat([o[["file", "sequence_id", "camera_id", "label", "split", "frame", "max_animal_conf"]].reset_index(drop=True),
                       pd.DataFrame(pp, columns=C)], axis=1)
        rows.append(o)
    else:
        log("NOTE: no --frames given -> only the middle photo of each event exists, sequence voting cannot add anything.")
    allp = pd.concat(rows, ignore_index=True)

    grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    methods = {"middle_only": None, "seq_mean": False, "seq_conf_weighted": True}
    res, best_t, answers = {}, {}, {}
    for s in ["val", "test"]:
        d = allp[allp["split"] == s]
        answers[s] = {}
        truth = d.groupby("sequence_id", sort=False)["label"].first()
        cams = d.groupby("sequence_id", sort=False)["camera_id"].first()
        for m, weighted in methods.items():
            dd = d[d["frame"] == "middle"] if weighted is None else d
            def run(t):
                ids, sp, a = sequence_vote(dd["sequence_id"].values, dd[C].values, dd["max_animal_conf"].values,
                                           t, E, weighted=bool(weighted))
                return pd.Series(a, index=ids).reindex(truth.index).fillna(E).astype(int).values, (ids, sp)
            if s == "val":       # threshold chosen on val only, then used once on test
                yv = truth.map(C2I).values
                best_t[m] = max(grid, key=lambda t: cc.macro_f1(yv, run(t)[0])[0])
            a, _ = run(best_t[m])
            answers[s][m] = a
        y = truth.map(C2I).values
        res[s] = {}
        for m in methods:
            f1, f1c, _, rec, cm = cc.macro_f1(y, answers[s][m])
            res[s][m] = {"macro_f1": round(f1, 4), "accuracy": round(float((y == answers[s][m]).mean()), 4),
                         "md_threshold": best_t[m], "per_class_f1": dict(zip(C, np.round(f1c, 4).tolist()))}
            log(f"{s.upper():5s} {m:18s} macro-F1 {f1:.4f} | acc {(y == answers[s][m]).mean():.4f} | t {best_t[m]}")
            if m != "middle_only" and len(np.unique(cams.values)) > 1:
                lo, hi = camera_bootstrap_gain(y, answers[s][m], answers[s]["middle_only"], cams.values)
                res[s][m]["gain_vs_middle_CI95"] = [round(lo, 4), round(hi, 4)]
                log(f"      gain vs middle only: {f1 - res[s]['middle_only']['macro_f1']:+.4f} (camera bootstrap 95% CI {lo:+.4f} .. {hi:+.4f})")
        bm = max(["seq_mean", "seq_conf_weighted"], key=lambda m: res["val"][m]["macro_f1"]) if s == "test" else None
        if bm:
            plot_cm(cc.macro_f1(y, answers[s][bm])[4], f"sequence voting ({bm}) - test (macro-F1 {res[s][bm]['macro_f1']:.3f})",
                    os.path.join(args.run, "confusion_test_sequence.png"))
        pd.DataFrame({"sequence_id": truth.index, "camera_id": cams.values, "label": truth.values,
                      **{m: [C[i] for i in answers[s][m]] for m in methods}}).to_csv(
            os.path.join(args.run, f"sequence_results_{s}.csv"), index=False)
    json.dump(res, open(os.path.join(args.run, "stage4_results.json"), "w"), indent=2)
    log(f"Saved: stage4_results.json, sequence_results_val/test.csv, confusion_test_sequence.png in {args.run}")


# ---------------------------------------------------------------------
# 2) folder: SD card -> CSV for rangers
# ---------------------------------------------------------------------
def photo_time(path):
    """EXIF DateTimeOriginal (what the camera stamped), else the file's modified time. Returns (pd.Timestamp, source)."""
    try:
        ex = Image.open(path).getexif()
        v = ex.get_ifd(0x8769).get(36867) or ex.get(306)        # DateTimeOriginal, else DateTime
        if v:
            return pd.to_datetime(str(v).strip().replace("\x00", ""), format="%Y:%m:%d %H:%M:%S"), "exif"
    except Exception:
        pass
    return pd.Timestamp(os.path.getmtime(path), unit="s"), "file_mtime"


def megadetector_folder(input_dir, out_json, sn_model=None, log=print):
    """MegaDetector over every photo under input_dir (sub-folders included). Results keyed by absolute path
    (two cameras can both have IMG_0001.JPG, so the file name alone is not enough)."""
    if not os.path.exists(out_json):
        cmd = [sys.executable, "-m", "speciesnet.scripts.run_model", "--folders", os.path.abspath(input_dir),
               "--predictions_json", out_json, "--detector_only", "--noprogress_bars"]
        sn_model = sn_model or os.environ.get("SN_MODEL")
        if sn_model:
            cmd += ["--model", sn_model]
        log("running MegaDetector ...")
        r = subprocess.run(cmd, capture_output=True, text=True, cwd="/tmp" if os.path.isdir("/tmp") else None)
        if r.returncode != 0 or not os.path.exists(out_json):
            log("MegaDetector FAILED:\n" + r.stdout[-3000:] + "\n" + r.stderr[-3000:])
            raise RuntimeError("MegaDetector failed")
    else:
        log(f"re-using {out_json} (delete it to run MegaDetector again)")
    return {os.path.abspath(p["filepath"]): p for p in json.load(open(out_json))["predictions"]}


def process_camera_trap_folder(input_dir, output_csv, run_dir, sn_model=None, gap_seconds=30, human_conf=0.2,
                               animal_conf=None, review_below=0.5, max_boxes=3, banner_frac=0.0, tta=True,
                               batch=32, workers=2, log=print):
    """Raw camera-trap folder -> ranger CSV. Returns (photos DataFrame, sequences DataFrame).

    input_dir:    SD-card copy; each sub-folder is treated as one camera (e.g. sdcard/CAM07/DCIM/100MEDIA/*.JPG -> CAM07/DCIM/100MEDIA)
    output_csv:   per-photo CSV; <output>_sequences.csv is written next to it
    run_dir:      Stage 3 run folder (best.pt, model_card.json)
    animal_conf:  MegaDetector animal threshold; default = the one Stage 3 chose on val (model_card md_threshold)
    banner_frac:  share of photo height covered by an info banner to black out (Serengeti 22/256; most cameras 0)
    """
    t0 = time.time()
    input_dir = os.path.abspath(input_dir)
    out_dir = os.path.dirname(os.path.abspath(output_csv)) or "."
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.abspath(output_csv))[0]

    files = sorted(p for p in glob.glob(os.path.join(input_dir, "**", "*"), recursive=True) if p.endswith(IMG_EXT))
    if not files:
        raise SystemExit(f"no photos found under {input_dir}")
    log(f"{len(files):,} photos under {input_dir}")

    model, card, tf, device = load_classifier(run_dir)
    C = card["classes"]; E = C.index("empty")
    t_animal = card["md_threshold"] if animal_conf is None else animal_conf
    md = megadetector_folder(input_dir, base + "_megadetector.json", sn_model, log)

    # ---- per photo: boxes, time, camera ----
    rows, crop_items, crop_keys, crop_conf = [], [], [], []
    for f in files:
        p = md.get(f, {})
        dets = cc.detections(p, min(t_animal, human_conf))
        animals = [d for d in dets if d["label"] == "animal" and d["conf"] >= t_animal][:max_boxes]
        humans = [d for d in dets if d["label"] == "human" and d["conf"] >= human_conf]
        vehicles = [d for d in dets if d["label"] == "vehicle" and d["conf"] >= human_conf]
        when, src = photo_time(f)
        rel = os.path.relpath(f, input_dir)
        rows.append({"file": rel, "camera": os.path.dirname(rel) or ".", "datetime": when, "time_source": src,
                     "md_failed": "failures" in p or not p,
                     "n_animal_boxes": len(animals), "max_animal_conf": round(max([d["conf"] for d in animals], default=0.0), 4),
                     "n_human_boxes": len(humans), "max_human_conf": round(max([d["conf"] for d in humans], default=0.0), 4),
                     "n_vehicle_boxes": len(vehicles)})
        for d in animals:
            crop_items.append((f, d["bbox"])); crop_keys.append(rel); crop_conf.append(d["conf"])
    ph = pd.DataFrame(rows)
    log(f"MegaDetector: {int((ph.n_animal_boxes > 0).sum()):,} photos with animals, {int((ph.n_human_boxes > 0).sum()):,} with "
        f"humans, {int(((ph.n_animal_boxes == 0) & (ph.n_human_boxes == 0) & (ph.n_vehicle_boxes == 0)).sum()):,} empty")

    # ---- classify every animal crop ----
    probs = classify(model, crop_items, tf, device, batch, workers, tta, banner_frac) if crop_items else np.zeros((0, len(C)))
    log(f"classified {len(crop_items):,} animal crops")
    pp = weighted_photo_probs(ph["file"], crop_keys, crop_conf, probs, len(C))

    # ---- sequences: same camera folder, gap < gap_seconds ----
    ph = ph.assign(_i=np.arange(len(ph))).sort_values(["camera", "datetime", "file"])
    new = (ph["camera"] != ph["camera"].shift()) | (ph["datetime"].diff().dt.total_seconds().fillna(1e9) > gap_seconds)
    ph["sequence_id"] = [f"{c}#{k:05d}" for c, k in zip(ph["camera"], new.groupby(ph["camera"]).cumsum())]
    ph = ph.sort_values("_i")  # back to the order of pp

    # ---- photo answers ----
    def top3(p):
        o = np.argsort(-p)[:3]
        return "; ".join(f"{C[i]} {p[i]:.2f}" for i in o) if p.sum() > 0 else ""
    has_animal = (ph["n_animal_boxes"].values > 0) & (pp.sum(1) > 0)
    ph_species = np.where(has_animal, [C[i] for i in pp.argmax(1)], "")
    ph_conf = np.where(has_animal, pp.max(1), 0.0)
    status = []
    for a, h, v, sp in zip(has_animal, ph["n_human_boxes"] > 0, ph["n_vehicle_boxes"] > 0, ph_species):
        animal = a and sp != "empty"
        status.append("human+animal" if h and animal else "human" if h else "animal" if animal else
                      "vehicle" if v else "empty")
    ph["status"] = status
    ph["species"] = np.where(ph["status"].str.contains("animal"), ph_species, "")
    ph["species_conf"] = np.round(np.where(ph["status"].str.contains("animal"), ph_conf, 0.0), 3)
    ph["top3"] = [top3(p) if a else "" for p, a in zip(pp, has_animal)]

    # ---- sequence vote ----
    ids, sp, ans = sequence_vote(ph["sequence_id"].values, pp, ph["max_animal_conf"].values, t_animal, E, weighted=True)
    seq = pd.DataFrame({"sequence_id": ids, "seq_species": [C[i] for i in ans], "seq_conf": np.round(sp.max(1), 3),
                        "seq_top3": [top3(p) for p in sp]})
    g = ph.groupby("sequence_id", sort=False)
    seq = seq.merge(pd.DataFrame({
        "camera": g["camera"].first(), "start": g["datetime"].min(), "end": g["datetime"].max(),
        "n_photos": g.size(), "n_photos_animal": g["status"].apply(lambda s: s.str.contains("animal").sum()),
        "max_animals_in_one_photo": g["n_animal_boxes"].max(),
        "human_detected": g["n_human_boxes"].max() > 0, "max_human_conf": g["max_human_conf"].max(),
        "first_file": g["file"].first()}).reset_index(), on="sequence_id")
    seq.loc[seq["seq_species"] == "empty", "seq_conf"] = 0.0
    seq["status"] = np.where(seq["human_detected"] & (seq["seq_species"] != "empty"), "human+animal",
                             np.where(seq["human_detected"], "human", np.where(seq["seq_species"] != "empty", "animal", "empty")))
    seq.loc[~seq["status"].str.contains("animal"), "seq_species"] = ""
    seq["needs_review"] = seq["human_detected"] | (seq["status"].str.contains("animal") & (seq["seq_conf"] < review_below))
    seq["review_reason"] = np.select(
        [seq["human_detected"], seq["status"].str.contains("animal") & (seq["seq_conf"] < review_below)],
        ["person in photo", f"species confidence < {review_below}"], "")
    ph = ph.merge(seq[["sequence_id", "seq_species", "seq_conf", "needs_review"]], on="sequence_id", how="left")

    cols = ["file", "camera", "datetime", "time_source", "sequence_id", "status", "species", "species_conf", "top3",
            "seq_species", "seq_conf", "needs_review", "n_animal_boxes", "max_animal_conf", "n_human_boxes",
            "max_human_conf", "n_vehicle_boxes", "md_failed"]
    ph = ph.sort_values(["camera", "datetime", "file"])[cols]
    ph.to_csv(output_csv, index=False)
    scols = ["sequence_id", "camera", "start", "end", "n_photos", "status", "seq_species", "seq_conf", "seq_top3",
             "needs_review", "review_reason", "max_animals_in_one_photo", "n_photos_animal", "human_detected",
             "max_human_conf", "first_file"]
    seq = seq.sort_values(["camera", "start"])[scols]
    seq.to_csv(base + "_sequences.csv", index=False)

    log(f"\n{len(ph):,} photos -> {len(seq):,} sequences in {time.time() - t0:.0f} s")
    log("sequences by status: " + json.dumps(seq["status"].value_counts().to_dict()))
    log("species (sequences): " + json.dumps(seq.loc[seq["seq_species"] != "", "seq_species"].value_counts().to_dict()))
    log(f"needs review: {int(seq['needs_review'].sum()):,} sequences | photos you can skip (empty): "
        f"{int((ph['status'] == 'empty').sum()):,} of {len(ph):,}")
    log(f"Saved: {output_csv} and {base}_sequences.csv")
    return ph, seq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="middle photo vs whole sequence on Serengeti val/test")
    e.add_argument("--run", default="/content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t")
    e.add_argument("--frames", default="", help="Stage 1 --frames all output folder (other photos of each event)")
    e.add_argument("--local", default="/content/crops_frames")
    e.add_argument("--batch", type=int, default=128)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--tta", action="store_true", help="also average the flipped crop (other photos only)")
    f = sub.add_parser("folder", help="process_camera_trap_folder: SD card -> CSV")
    f.add_argument("--input", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--run", default="/content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t")
    f.add_argument("--sn_model", default="", help="local SpeciesNet/MegaDetector model folder (offline)")
    f.add_argument("--gap", type=float, default=30, help="GUESS: seconds between photos that start a new sequence")
    f.add_argument("--human_conf", type=float, default=0.2)
    f.add_argument("--animal_conf", type=float, default=None, help="default: threshold chosen by Stage 3 on val")
    f.add_argument("--review_below", type=float, default=0.5)
    f.add_argument("--banner", type=float, default=0.0, help="Serengeti: 0.0859 (22/256); most cameras 0")
    f.add_argument("--no_tta", action="store_true")
    f.add_argument("--batch", type=int, default=32)
    f.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.cmd == "eval":
        run_eval(args)
    else:
        log = cc.Logger(os.path.splitext(os.path.abspath(args.output))[0] + "_log.txt")
        process_camera_trap_folder(args.input, args.output, args.run, args.sn_model or None, args.gap, args.human_conf,
                                   args.animal_conf, args.review_below, banner_frac=args.banner, tta=not args.no_tta,
                                   batch=args.batch, workers=args.workers, log=log)


if __name__ == "__main__":
    main()
