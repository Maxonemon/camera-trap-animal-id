# Pilot on a sample (no training): A full photo vs C1 MD-gated vs D1/D2 SpeciesNet. CPU only.
import importlib.util, sys, os, json, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
spec = importlib.util.spec_from_file_location("ts", "/tmp/cap/two_stage/two_stage.py"); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
spec = importlib.util.spec_from_file_location("capcode", "/tmp/cap/code.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
T.CHUNK = 110
work, scratch = "/tmp/pilot/work", "/tmp/pilot/scratch"; os.makedirs(work, exist_ok=True); os.makedirs(scratch, exist_ok=True)
log = T.Logger(f"{work}/log.txt")
sub = pd.read_csv("/tmp/cap/data/subset.csv")
test = sub[sub.split == "test"].groupby("label").sample(n=50, random_state=42)
val = sub[sub.split == "val"].groupby("label").sample(n=20, random_state=42)
s = pd.concat([test, val]).reset_index(drop=True)
small = "/tmp/cap/data/photos_pilot"; os.makedirs(small, exist_ok=True)
with ThreadPoolExecutor(16) as p: ok = list(p.map(C.download_photo, s.url, [f"{small}/{f}" for f in s.file]))
s = s[np.array(ok)].reset_index(drop=True)
dets, _ = T.detect_all(s, work, scratch, log)
d = s.merge(dets, on="file"); d = d[d.downloaded == True]
d["y"] = d.label.map(T.CLASSES.index)
t = pd.read_csv("/tmp/cap/data/SnapshotSerengeti_v2_1_annotations.csv", usecols=["capture_id", "capture_time_local"]).drop_duplicates("capture_id")
d = d.merge(t, on="capture_id", how="left"); h = pd.to_datetime(d.capture_time_local, format="%H:%M:%S", errors="coerce").dt.hour
d["night"] = (h >= 19) | (h < 7)
d.to_csv(f"{work}/pilot_photos.csv", index=False)
v, te = d[d.split == "val"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
fv = T.full_photo_probs(v, small, "cpu", 4, log); ft = T.full_photo_probs(te, small, "cpu", 4, log)
np.save(f"{work}/full_val.npy", fv); np.save(f"{work}/full_test.npy", ft)
print("DONE")
