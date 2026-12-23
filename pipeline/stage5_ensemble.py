"""
STAGE 5 - Mix the crop pipeline (Stages 1-4) with the full-frame ConvNeXt-T of experiment 3. Mouhamadou Maguette Sall

Per event:  p = w * p_pipeline + (1 - w) * p_fullframe   ->  answer = argmax p
    p_pipeline  : Stage 4 sequence vote (MegaDetector-confidence weighted crops of all photos of the event)
    p_fullframe : exp3 ConvNeXt_T_full (234 x 341 whole photo, banner cut) on the middle photo, flip TTA
No training: both models are already trained. Only inference.

Choosing w honestly: the full-frame model was trained on the OFFICIAL train cameras, and Stage 2 moved some of
those cameras into the pipeline's val set. On those events the full-frame model has seen the photos, so they would
pick a too-high weight for it. w is therefore chosen only on "clean" val events = pipeline-val events whose camera
is in the OFFICIAL val split (neither model trained on them). If fewer than 300 clean events exist, w = 0.5 is used.
The 46 official test cameras were never trained on by either model, so the test numbers are fair.

RUN (capstone folder, data/subset.csv present, GPU recommended):
    python pipeline/stage5_ensemble.py --run <stage3 run dir> --frames <stage1_allframes dir> --full_ckpt <ConvNeXt_T_full_ema.pt>
OUTPUT (in --run): ensemble_results.json, ensemble_test.csv, stage5_log.txt
"""
import os, sys, json, time, argparse, importlib.util
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc
from stage4_inference import load_classifier, classify, weighted_photo_probs, sequence_vote, camera_bootstrap_gain


def load_capstone(base):
    spec = importlib.util.spec_from_file_location("capstone", os.path.join(base, "code.py"))
    cap = importlib.util.module_from_spec(spec); spec.loader.exec_module(cap)
    return cap


def pipeline_event_probs(args, log):
    """Rebuild Stage 4's photo probabilities and return per-event sequence probabilities (val + test)."""
    from stage3_train_classifier import unzip_crops
    C = cc.CLASSES; E = C.index("empty")
    res4 = json.load(open(os.path.join(args.run, "stage4_results.json")))
    t = res4["val"]["seq_conf_weighted"]["md_threshold"]
    mid = {s: pd.read_csv(os.path.join(args.run, f"photo_results_{s}.csv")) for s in ["val", "test"]}
    rows = [d.assign(split=s, frame="middle")[["file", "sequence_id", "camera_id", "label", "split", "frame",
                                                "max_animal_conf"] + C] for s, d in mid.items()]
    model, card, tf, device = load_classifier(args.run)
    ph = pd.read_csv(os.path.join(args.frames, "photos_md.csv"))
    cr = pd.read_csv(os.path.join(args.frames, "cropped_metadata.csv"))
    keep = set(pd.concat(mid.values())["sequence_id"])
    ph = ph[(ph["frame"] == "other") & ph["sequence_id"].isin(keep)]
    ph = ph[ph["downloaded"].astype(bool) & ~ph["md_failed"].astype(bool)].reset_index(drop=True)
    cr = cr[(cr["frame"] == "other") & cr["file"].isin(ph["file"]) & (cr["det_label"] == "animal")
            & (cr["det_conf"] >= card["crop_min_conf"])].reset_index(drop=True)
    unzip_crops([os.path.join(args.frames, "chunks")], args.local, log)
    t0 = time.time()
    probs = classify(model, [os.path.join(args.local, f) for f in cr["crop_file"]], tf, device, 128, args.workers, True)
    log(f"pipeline: {len(cr):,} crops of {len(ph):,} other photos classified in {time.time() - t0:.0f} s (t = {t})")
    pp = weighted_photo_probs(ph["file"], cr["file"], cr["det_conf"], probs, len(C))
    s_of = pd.concat([d.assign(split=s)[["sequence_id", "split"]] for s, d in mid.items()]).drop_duplicates("sequence_id")
    o = ph.drop(columns=["split"], errors="ignore").merge(s_of, on="sequence_id", how="left")
    rows.append(pd.concat([o[["file", "sequence_id", "camera_id", "label", "split", "frame", "max_animal_conf"]]
                           .reset_index(drop=True), pd.DataFrame(pp, columns=C)], axis=1))
    allp = pd.concat(rows, ignore_index=True)
    out = {}
    for s in ["val", "test"]:
        d = allp[allp["split"] == s]
        ids, sp, ans = sequence_vote(d["sequence_id"].values, d[C].values, d["max_animal_conf"].values, t, E, True)
        sp = sp.copy()
        sp[ans == E] = np.eye(len(C))[E]          # no voting photo -> empty for sure
        mids = mid[s].drop_duplicates("sequence_id").set_index("sequence_id")
        out[s] = pd.DataFrame(sp, index=ids, columns=C).join(mids[["file", "camera_id", "label"]])
    return out


class FullFrame(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (341, 256))
        return self.tf(img), 0


@torch.no_grad()
def fullframe_probs(args, cap, files, urls, log):
    from torchvision import transforms, models
    os.makedirs(cap.PHOTOS, exist_ok=True)
    paths = [os.path.join(cap.PHOTOS, f) for f in files]
    todo = [(u, p) for u, p in zip(urls, paths) if not os.path.exists(p)]
    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        ok = list(pool.map(lambda a: cap.download_photo(*a), todo))
    log(f"full frame: downloaded {sum(ok):,}/{len(todo):,} missing middle photos in {time.time() - t0:.0f} s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(cc.CLASSES))
    sd = torch.load(args.full_ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items() if k != "n_averaged"}
    m.load_state_dict(sd)
    m.to(device).eval().to(memory_format=torch.channels_last)
    tf = transforms.Compose([cap.CutBanner(), transforms.Resize((234, 341)), transforms.ToTensor(),
                             transforms.Normalize(cap.MEAN, cap.STD)])
    dl = DataLoader(FullFrame(paths, tf), batch_size=128, num_workers=args.workers)
    out, t0 = [], time.time()
    for x, _ in dl:
        x = x.to(device).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            p = (m(x).float().softmax(1) + m(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(p.cpu().numpy())
    log(f"full frame: {len(paths):,} photos classified in {time.time() - t0:.0f} s")
    missing = np.array([not os.path.exists(p) for p in paths])
    return np.concatenate(out), missing


def main():
    ap = argparse.ArgumentParser(description="Stage 5: crop pipeline + full-frame ConvNeXt mix")
    ap.add_argument("--run", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--full_ckpt", required=True)
    ap.add_argument("--csv", default="data/subset.csv")
    ap.add_argument("--local", default="/kaggle/temp/crops_frames")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    log = cc.Logger(os.path.join(args.run, "stage5_log.txt"))
    log(f"\n######## Stage 5 ensemble {time.strftime('%Y-%m-%d %H:%M')} ########\n{json.dumps(vars(args))}")
    C = cc.CLASSES; C2I = {c: i for i, c in enumerate(C)}
    cap = load_capstone(os.getcwd())
    sub = pd.read_csv(args.csv).drop_duplicates("capture_id").set_index("capture_id")

    pipe = pipeline_event_probs(args, log)
    res = {}
    full = {}
    for s in ["val", "test"]:
        ev = pipe[s]
        ev = ev.join(sub[["url", "split"]].rename(columns={"split": "official_split"}))
        pf, miss = fullframe_probs(args, cap, ev["file"].tolist(), ev["url"].tolist(), log)
        ev[[c + "_full" for c in C]] = pf
        ev["full_missing"] = miss
        full[s] = ev
    # weight on clean val events only
    v = full["val"]
    clean = v[(v["official_split"] == "val") & ~v["full_missing"]]
    log(f"val events: {len(v):,} | clean (official val cameras, never trained on by either model): {len(clean):,} "
        f"from {clean['camera_id'].nunique()} cameras")
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    def f1_at(d, w):
        p = w * d[C].values + (1 - w) * d[[c + "_full" for c in C]].values
        return cc.macro_f1(d["label"].map(C2I).values, p.argmax(1))[0]
    if len(clean) >= 300:
        scores = {float(w): round(f1_at(clean, w), 4) for w in grid}
        w_best = max(scores, key=scores.get)
        log("clean-val macro-F1 by w (w = pipeline share): " + ", ".join(f"{w}: {s}" for w, s in scores.items()))
    else:
        scores, w_best = {}, 0.5
        log("too few clean val events -> fixed w = 0.5")
    res["w"] = w_best; res["clean_val_scores"] = scores; res["clean_val_events"] = int(len(clean))
    t = full["test"]
    y = t["label"].map(C2I).values
    cams = t["camera_id"].values
    p_pipe = t[C].values.argmax(1)
    p_full = t[[c + "_full" for c in C]].values.argmax(1)
    res["test"] = {}
    for name, w in [("pipeline_seq", 1.0), ("full_frame_tta", 0.0), ("mix_w0.5", 0.5), (f"mix_w{w_best}", w_best)]:
        p = (w * t[C].values + (1 - w) * t[[c + "_full" for c in C]].values).argmax(1)
        f1, f1c, *_ = cc.macro_f1(y, p)
        lo, hi = camera_bootstrap_gain(y, p, p_full, cams)
        res["test"][name] = {"w": w, "macro_f1": round(f1, 4), "accuracy": round(float((y == p).mean()), 4),
                             "gain_vs_full_frame_CI95": [round(lo, 4), round(hi, 4)],
                             "per_class_f1": dict(zip(C, np.round(f1c, 4).tolist()))}
        log(f"TEST {name:16s} macro-F1 {f1:.4f} | acc {(y == p).mean():.4f} | vs full frame CI {lo:+.4f} .. {hi:+.4f}")
        log("     per-class F1: " + " ".join(f"{c[:6]} {v:.2f}" for c, v in zip(C, f1c)))
    p = (w_best * t[C].values + (1 - w_best) * t[[c + "_full" for c in C]].values)
    pd.DataFrame({"sequence_id": t.index, "camera_id": cams, "label": t["label"].values,
                  "pipeline": [C[i] for i in p_pipe], "full_frame": [C[i] for i in p_full],
                  "mix": [C[i] for i in p.argmax(1)], "mix_conf": p.max(1).round(4)}).to_csv(
        os.path.join(args.run, "ensemble_test.csv"), index=False)
    json.dump(res, open(os.path.join(args.run, "ensemble_results.json"), "w"), indent=2)
    log(f"Saved ensemble_results.json, ensemble_test.csv in {args.run}")


if __name__ == "__main__":
    main()
