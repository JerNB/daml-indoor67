"""Stage B scoring: accuracy of each inference variant, single models and 4-model ensemble,
with paired rescued/lost counts against the current preprocessing ("base").
Run after b_infer_views.py:  DATA_ROOT=data python analysis/b_eval.py
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from common import data_root

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=0); args = ap.parse_args()
root = data_root()
MEMBERS = (["loc_l22k", "loc_vitb21k_lr3e5", "loc_swinb22k", "loc_b22k_sm005"] if args.fold == 0 else
           [f"c_{m}_f{args.fold}" for m in ["l22k", "vit", "swin", "b22k"]])
VARIANTS = [v for v in ["base", "E01", "E02", "E03", "E04", "E04c"]
            if all(__import__("os").path.exists(f"analysis/out/b_probs/{m}__{v}.npz") for m in MEMBERS)]
FWD = {"base": 2, "E01": 2, "E02": 2, "E03": 6, "E04": 2, "E04c": 4}   # forward passes per image (incl. flips)
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
lab = pd.read_csv(root / "train.csv").set_index("id")["label"].map({c: i for i, c in enumerate(classes)})


def load(m, v):
    z = np.load(f"analysis/out/b_probs/{m}__{v}.npz", allow_pickle=True)   # our own files; ids saved as object
    return z["ids"].astype(str), z["probs"]


ids, _ = load(MEMBERS[0], "base")
y = lab.loc[ids].values
P = {(m, v): load(m, v)[1] for m in MEMBERS for v in VARIANTS}
for k, (i2, _) in {(m, v): load(m, v) for m in MEMBERS for v in VARIANTS}.items():
    assert np.array_equal(i2, ids), k

# sanity: "base" must reproduce the saved *_tta_val.npz used in stage A
for m in MEMBERS:
    old = np.load(f"results/probs/{m}_tta_val.npz")["probs"].astype(np.float32)
    agree = (old.argmax(1) == P[(m, "base")].argmax(1)).mean()
    print(f"base vs saved {m}_tta: argmax agreement {agree:.4f}, max |dp| {np.abs(old - P[(m, 'base')]).max():.3f}")

rows = []
for v in VARIANTS:
    r = {"variant": v, "fwd_per_img": FWD[v]}
    for m in MEMBERS:
        r[m] = (P[(m, v)].argmax(1) == y).mean()
    ens = sum(P[(m, v)] for m in MEMBERS) / 4
    base_ens = sum(P[(m, "base")] for m in MEMBERS) / 4
    ok, ok0 = ens.argmax(1) == y, base_ens.argmax(1) == y
    okL, okL0 = P[(MEMBERS[0], v)].argmax(1) == y, P[(MEMBERS[0], "base")].argmax(1) == y
    r.update(ens4=ok.mean(), ens_rescued=int((ok & ~ok0).sum()), ens_lost=int((~ok & ok0).sum()),
             L_rescued=int((okL & ~okL0).sum()), L_lost=int((~okL & okL0).sum()))
    rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False))
t.to_csv(f"analysis/out/b_results_fold{args.fold}.csv", index=False)
