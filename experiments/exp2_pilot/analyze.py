import importlib.util, numpy as np, pandas as pd, json
spec = importlib.util.spec_from_file_location("ts", "/mnt/project-files/capstone/experiments/exp2_two_stage.py"); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
w = "/tmp/pilot/work"; d = pd.read_csv(f"{w}/pilot_photos.csv")
v, te = d[d.split == "val"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
fv, ft = np.load(f"{w}/full_val.npy"), np.load(f"{w}/full_test.npy")
grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
fav, fat = T.full_animals(fv), T.full_animals(ft)
fval = [T.scores(v.y, T.decide(v.max_conf.values, fav, t))["macro_f1"] for t in grid]
t = grid[int(np.argmax(fval))]
rng = np.random.default_rng(0)
P = {"A": ft.argmax(1), "C1": T.decide(te.max_conf.values, fat, t),
     "D1": np.array([T.CLASSES.index(c) if c else -1 for c in (T.speciesnet_to_class(l) for l in te.sn_label)]),
     "D2": te.apply(T.speciesnet_closed, axis=1).values}
y = te.y.values
for k, p in P.items():
    r = T.scores(y, p, te.night.values)
    bs = [T.scores(y[i], p[i])["macro_f1"] for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
    print(f"{k}: macroF1 {r['macro_f1']:.3f} [{np.percentile(bs,2.5):.3f}-{np.percentile(bs,97.5):.3f}] acc {r['acc']:.3f} animals_found {r['animals_found']:.3f} empty P/R {r['empty_precision']:.2f}/{r['empty_recall']:.2f} day {r['day_acc']:.3f} night {r['night_acc']:.3f}")
    print("   recall", r["recall"])
for a, b in [("C1", "A"), ("D2", "A"), ("D1", "A")]:
    diffs = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y)); diffs.append(T.scores(y[i], P[a][i])["macro_f1"] - T.scores(y[i], P[b][i])["macro_f1"])
    print(f"{a}-{b}: {np.mean(diffs):+.3f} 95% [{np.percentile(diffs,2.5):+.3f}, {np.percentile(diffs,97.5):+.3f}]")
print("C1 threshold chosen on val:", t, "val f1 per t", dict(zip(grid, np.round(fval, 3))))
for s, g in [("val", v), ("test", te)]:
    for th in [0.1, 0.2, 0.3, 0.5]:
        a = g.label != "empty"; pr = g.max_conf >= th
        print(s, th, "animals found %.3f empties kept %.3f" % (pr[a].mean(), (~pr[~a]).mean()))
print("D1 outside:", te.sn_label[P["D1"] < 0].astype(str).str.split(";").str[-1].value_counts().head(8).to_dict())
print("n test", len(te), "night", te.night.sum(), "n val", len(v))
# where does A fail but C1 fix and vice versa
print(pd.crosstab(te.label, [P["A"] == y, P["C1"] == y]))
