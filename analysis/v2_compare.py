"""ConvNeXt V2-L vs ConvNeXt-L (current final model), paired on folds 0-2.
Both use identical training settings; compared with centre-crop+flip ("base") and 3-crop ("E03") inference.

Decision rule, fixed BEFORE seeing results: switch to V2-L only if, with E03 inference,
it is better pooled over the 3 folds AND better on at least 2 of 3 folds. Exit code 0 = switch, 1 = keep L.
Run:  DATA_ROOT=data python analysis/v2_compare.py
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, "src")
from common import data_root

root = data_root()
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
lab = pd.read_csv(root / "train.csv").set_index("id")["label"].map({c: i for i, c in enumerate(classes)})
L = {0: "loc_l22k", 1: "c_l22k_f1", 2: "c_l22k_f2"}


def ok(name, v):
    z = np.load(f"analysis/out/b_probs/{name}__{v}.npz", allow_pickle=True)
    ids = z["ids"].astype(str)
    return ids, z["probs"].argmax(1) == lab.loc[ids].values


rows, wins, pooled = [], 0, {}
for k in [0, 1, 2]:
    for v in ["base", "E03"]:
        i1, a = ok(L[k], v)
        i2, b = ok(f"v2l_f{k}", v)
        assert np.array_equal(i1, i2)
        rows.append(dict(fold=k, view=v, L=a.mean(), V2L=b.mean(), v2_plus=int((b & ~a).sum()), v2_minus=int((a & ~b).sum())))
        pooled.setdefault(v, []).append((a, b))
        if v == "E03" and b.sum() > a.sum():
            wins += 1
t = pd.DataFrame(rows)
print(t.round(4).to_string(index=False))
for v, pairs in pooled.items():
    a = np.concatenate([p[0] for p in pairs]); b = np.concatenate([p[1] for p in pairs])
    pl, mi = int((b & ~a).sum()), int((a & ~b).sum())
    print(f"pooled {v}: L {a.mean():.4f}  V2L {b.mean():.4f}  V2 +{pl}/-{mi}  sign-test p={binomtest(pl, pl + mi).pvalue if pl + mi else 1:.3f}")
a = np.concatenate([p[0] for p in pooled["E03"]]); b = np.concatenate([p[1] for p in pooled["E03"]])
switch = b.sum() > a.sum() and wins >= 2
print(f"E03 folds won by V2L: {wins}/3 -> {'SWITCH to V2-L' if switch else 'KEEP ConvNeXt-L'}")
t.to_csv("analysis/out/v2_compare.csv", index=False)
sys.exit(0 if switch else 1)
