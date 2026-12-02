"""Stage C scoring across folds 0-2 (flip-TTA probabilities of best-epoch weights).

Baseline member names per fold:
  fold 0: loc_l22k_tta, loc_vitb21k_lr3e5_tta, loc_swinb22k_tta, loc_b22k_sm005_tta  (original runs)
  fold k: c_l22k_fk_tta, c_vit_fk_tta, c_swin_fk_tta, c_b22k_fk_tta                    (queue4)
Comparisons are paired on the same images: `+a/-b` = images the variant gets right/wrong that the
reference got wrong/right. Pooled accuracy = total correct / total images over the folds present.
Run:  DATA_ROOT=data python analysis/c_eval.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from common import data_root

root = data_root()
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
lab = pd.read_csv(root / "train.csv").set_index("id")["label"].map({c: i for i, c in enumerate(classes)})
PR = Path("results/probs")


def name(member, k, suffix="_tta"):
    f0 = {"L": "loc_l22k", "ViT": "loc_vitb21k_lr3e5", "Swin": "loc_swinb22k", "B": "loc_b22k_sm005"}
    fk = {"L": "c_l22k", "ViT": "c_vit", "Swin": "c_swin", "B": "c_b22k"}
    return f"{f0[member]}{suffix}" if k == 0 and not suffix.startswith("_ema") else f"{fk[member]}_f{k}{suffix}"


def load(n):
    p = PR / f"{n}_val.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["ids"], z["probs"].astype(np.float32)


def correct(ids, probs):
    return probs.argmax(1) == lab.loc[ids].values


rows = []
def add(what, fold, ok, ref=None):
    r = {"what": what, "fold": fold, "n": len(ok), "correct": int(ok.sum()), "acc": ok.mean()}
    if ref is not None:
        r.update(plus=int((ok & ~ref).sum()), minus=int((~ok & ref).sum()))
    rows.append(r)


for k in [0, 1, 2]:
    got = {m: load(name(m, k)) for m in ["L", "ViT", "Swin", "B"]}
    for m, g in got.items():
        if g is not None:
            add(f"{m}", k, correct(*g))
    have = {m: g for m, g in got.items() if g is not None}
    if len(have) == 4:
        ids = have["L"][0]
        assert all(np.array_equal(g[0], ids) for g in have.values())
        ens = sum(g[1] for g in have.values()) / 4
        okL = correct(*have["L"])
        add("ens4", k, correct(ids, ens), okL)                      # paired vs Large alone
        lb = (have["L"][1] + have["B"][1]) / 2
        add("ens_L+B", k, correct(ids, lb), okL)
    # EMA (fold 0 EMA only exists for the c_*_f0 reruns)
    for m, fk in [("L", "c_l22k"), ("B", "c_b22k"), ("ViT", "c_vit"), ("Swin", "c_swin")]:
        n0, ne = f"{fk}_f{k}_tta", f"{fk}_f{k}_ema_tta"
        a, b = load(n0), load(ne)
        if a is not None and b is not None:
            add(f"{m}_ema (vs same run)", k, correct(*b), correct(*a))
    # ablations vs that fold's baseline member
    for tag, base_m in [("e05_b22k_nowd", "B"), ("e06_vit_llrd08", "ViT")]:
        g, ref = load(f"{tag}_f{k}_tta"), got[base_m]
        if g is not None and ref is not None:
            assert np.array_equal(g[0], ref[0])
            add(tag, k, correct(*g), correct(*ref))
    # fold-0 reruns of the baseline config = rerun noise on the same split
    for m, fk in [("L", "c_l22k"), ("B", "c_b22k")]:
        if k == 0:
            g, ref = load(f"{fk}_f0_tta"), got[m]
            if g is not None:
                add(f"{m}_rerun (vs original)", 0, correct(*g), correct(*ref))

t = pd.DataFrame(rows)
pooled = t.groupby("what").agg(folds=("fold", lambda s: ",".join(map(str, s))), n=("n", "sum"),
                               correct=("correct", "sum"),
                               plus=("plus", "sum") if "plus" in t else ("n", "size"),
                               minus=("minus", "sum") if "minus" in t else ("n", "size"))
pooled["pooled_acc"] = pooled.correct / pooled.n
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False))
print("\npooled over available folds:")
print(pooled.round(4).to_string())
t.to_csv("analysis/out/c_per_fold.csv", index=False)
pooled.to_csv("analysis/out/c_pooled.csv")
