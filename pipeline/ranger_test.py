"""Ranger SD-card tool test on real camera-trap photos.

Builds a fake "SD card" from real, full-size Snapshot Serengeti originals (EXIF intact) of 3 memory cards from 2 cameras
that no model ever trained on (official val cameras = our test cameras), runs process_camera_trap_folder() on it exactly
as a ranger would, then scores its answers against the volunteer labels of each capture.

Usage (capstone folder as cwd):
  python pipeline/ranger_test.py --run <stage3 run dir with best.pt + model_card.json> --out /kaggle/working/ranger_test
Needs: pipeline/ranger_test_manifest.csv (rel path, url, capture_id, label), env SN_MODEL (or internet for MegaDetector).

Note: LILA removed every photo with people from Snapshot Serengeti (privacy), so this set has no humans.
The human flag is tested with --manifest ranger_test_people_manifest.csv --banner 0 (LILA Seattle(ish) Camera Traps).
"""
import os, sys, time, argparse, concurrent.futures as cf
import numpy as np, pandas as pd, requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctcommon as cc
from stage4_inference import process_camera_trap_folder

ALIAS = {"blank": "empty", "dan": "human"}  # Seattle(ish) Camera Traps label their one (consenting) person "dan"


def fetch(url, path):
    if os.path.exists(path):
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(r.content)          # raw bytes: keeps the camera's EXIF time
                return True
        except Exception:
            time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="/kaggle/working/ranger_test")
    ap.add_argument("--card", default="/kaggle/temp/sdcard")
    ap.add_argument("--banner", type=float, default=cc.SERENGETI_BANNER, help="0 for cameras without an info banner")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ranger_test_manifest.csv"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = cc.Logger(os.path.join(a.out, "ranger_test_log.txt"))
    m = pd.read_csv(a.manifest)
    t0 = time.time()
    with cf.ThreadPoolExecutor(32) as ex:
        ok = list(ex.map(fetch, m["url"], [os.path.join(a.card, r) for r in m["rel"]]))
    m = m[ok]
    log(f"SD card: {len(m)} real photos, {m.capture_id.nunique()} captures, {m.rel.str.split('/').str[0].nunique()} card folders "
        f"(downloaded in {time.time() - t0:.0f} s)")

    t0 = time.time()
    ph, seq = process_camera_trap_folder(a.card, os.path.join(a.out, "ranger_photos.csv"), a.run,
                                         banner_frac=a.banner, log=log)
    secs = time.time() - t0
    log(f"tool run time: {secs:.0f} s for {len(ph)} photos ({secs / max(len(ph), 1):.2f} s/photo)")

    # ---- score against volunteer labels (one capture = one camera trigger, usually 3 photos) ----
    m = m.assign(file=m["rel"]).merge(ph[["file", "status", "seq_species", "needs_review", "sequence_id", "time_source"]],
                                      on="file", how="left")
    cap = m.groupby("capture_id").agg(label=("label", "first"), seq=("sequence_id", "first"),
                                      tool=("seq_species", lambda s: s.fillna("").mode().iloc[0]),
                                      review=("needs_review", "max"),
                                      tool_human=("status", lambda s: s.fillna("").str.contains("human").any()))
    labs = cap["label"].str.lower().str.split("+").apply(lambda L: {ALIAS.get(x, x) for x in L})
    labs = labs.apply(lambda L: L - {"empty"} if len(L) > 1 else L)       # "empty+squirrel" (frame-level mix) -> squirrel
    animals = labs.apply(lambda L: L - {"empty", "human"})
    tool = cap["tool"].replace("", "empty")
    known = animals.apply(lambda A: bool(A) and A <= set(cc.CLASSES)).astype(bool)
    blank = labs.apply(lambda L: L == {"empty"}).astype(bool)
    other = animals.apply(lambda A: bool(A) and not A <= set(cc.CLASSES)).astype(bool)
    human = labs.apply(lambda L: "human" in L).astype(bool)
    cap["tool_human"] = cap["tool_human"].astype(bool)
    hit = pd.Series([t in L for t, L in zip(tool, labs)], index=cap.index, dtype=bool)
    cap["review"] = cap["review"].fillna(False).astype(bool)
    res = {
        "photos": len(m), "captures": len(cap), "tool_sequences": int(seq.shape[0]),
        "time_source": m["time_source"].value_counts().to_dict(),
        "blank_captures": int(blank.sum()), "blank_called_empty": int((blank & (tool == "empty")).sum()),
        "animal_captures_known_species": int(known.sum()), "known_correct_species": int((known & hit).sum()),
        "known_missed_as_empty": int((known & (tool == "empty")).sum()),
        "known_flagged_review": int((known & cap["review"]).sum()),
        "other_species_captures": int(other.sum()),
        "other_species_flagged_review": int((other & cap["review"]).sum()),
        "human_captures": int(human.sum()), "human_flagged": int((human & cap["tool_human"]).sum()),
        "human_flagged_review": int((human & cap["review"]).sum()),
        "no_human_captures_flagged_human": int((~human & cap["tool_human"]).sum()),
        "seconds_per_photo": round(secs / max(len(ph), 1), 2),
    }
    log("RESULT " + str(res))
    wrong = cap.assign(tool=tool).loc[(known & ~hit).to_numpy()]
    log("known-species mistakes:\n" + wrong[["label", "tool", "review"]].to_string())
    log("other species (not in the 10 classes):\n" + cap.assign(tool=tool).loc[other.to_numpy()][["label", "tool", "review"]].to_string())
    log("blank captures called animal:\n" + cap.assign(tool=tool).loc[(blank & (tool != "empty")).to_numpy()][["label", "tool", "review"]].to_string())
    log("person in photo but not flagged:\n" + cap.loc[(human & ~cap["tool_human"]).to_numpy()][["label", "tool", "review"]].to_string())
    log("flagged human, no person labelled:\n" + cap.loc[(~human & cap["tool_human"]).to_numpy()][["label", "tool", "review"]].to_string())
    cap.assign(tool=tool).to_csv(os.path.join(a.out, "ranger_test_by_capture.csv"))


if __name__ == "__main__":
    main()
