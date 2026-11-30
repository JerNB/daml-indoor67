"""Ensemble several fine-tuned models by averaging their class probabilities.

Each member must first save its probabilities with
  python src/finetune.py ... --eval_ckpt <weights.pt> --tta --save_probs --name <member>
which writes results/probs/<member>_val.npz (fold 0) and <member>_test.npz.

Examples:
  # equal-weight average of three fold-0 models: shows val accuracy, writes a submission
  python src/ensemble.py --members ev_22k_288_tta kevin_22k_lr2e3 cheney_22k_sm005 --name ens3
  # pick members on fold-0 validation, but predict the test set with their full-data versions
  python src/ensemble.py --members A B --test_members A_full B_full --name ens_full
"""
import argparse, itertools, json, time
from pathlib import Path

import numpy as np
import pandas as pd

from common import data_root, who

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", required=True, help="names whose _val.npz decide the ensemble")
ap.add_argument("--weights", nargs="+", type=float, help="one weight per member (default: all equal)")
ap.add_argument("--test_members", nargs="+", help="use these _test.npz files instead (e.g. full-data runs)")
ap.add_argument("--greedy", action="store_true",
                help="also try greedy selection on val (optimistic: tuned on the same images it is scored on)")
ap.add_argument("--name", default="ensemble")
a = ap.parse_args()

root = data_root()
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
cls2idx = {c: i for i, c in enumerate(classes)}
labels = pd.read_csv(root / "train.csv").set_index("id")["label"].map(cls2idx)


def load(name, split):
    z = np.load(f"results/probs/{name}_{split}.npz")
    return z["ids"], z["probs"].astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Validation: every member must have scored exactly the same images
# ---------------------------------------------------------------------------
ids0, _ = load(a.members[0], "val")
P = {}
for m in a.members:
    ids, p = load(m, "val")
    assert np.array_equal(ids, ids0), f"{m}: different validation images -- same fold/split?"
    P[m] = p
y = labels.loc[ids0].values
acc = lambda p: float((p.argmax(1) == y).mean())
right = {m: P[m].argmax(1) == y for m in a.members}

print(f"{len(y)} validation images\n\nsingle models:")
for m in a.members:
    print(f"  {acc(P[m]):.4f}  {m}")

# Ensembles only help when members make DIFFERENT mistakes.
print("\npairs: both wrong / either wrong  (low ratio = complementary mistakes = good for ensembling)")
for m1, m2 in itertools.combinations(a.members, 2):
    both, either = (~right[m1] & ~right[m2]).sum(), (~right[m1] | ~right[m2]).sum()
    print(f"  {both:3d} / {either:3d} = {both / either:.2f}   {m1} + {m2}")
oracle = float(np.any(np.stack(list(right.values())), axis=0).mean())
print(f"\nceiling (at least one member right): {oracle:.4f}")

w = np.array(a.weights if a.weights else [1.0] * len(a.members))
assert len(w) == len(a.members), "need one weight per member"
w = w / w.sum()
ens_val = sum(wi * P[m] for wi, m in zip(w, a.members))
ens_acc = acc(ens_val)
print(f"ensemble ({', '.join(f'{x:.2f}' for x in w)}): {ens_acc:.4f}")

if a.greedy:
    # Caruana-style: repeatedly add (with replacement) whichever member raises val accuracy most.
    picked, cur = [], np.zeros_like(ens_val)
    for _ in range(3 * len(a.members)):
        best = max(a.members, key=lambda m: acc((cur * len(picked) + P[m]) / (len(picked) + 1)))
        picked.append(best)
        cur = (cur * (len(picked) - 1) + P[best]) / len(picked)
    counts = {m: picked.count(m) for m in a.members}
    print(f"greedy on val: {acc(cur):.4f}  counts {counts}  <- optimistic, prefer equal weights unless clearly better")

# ---------------------------------------------------------------------------
# 2. Test: average the same way, write a Kaggle submission
# ---------------------------------------------------------------------------
tm = a.test_members or a.members
assert len(tm) == len(a.members), "--test_members must list one name per member, same order"
sample = pd.read_csv(root / "sample_submission.csv")
ens_test = 0
for wi, m in zip(w, tm):
    ids, p = load(m, "test")
    assert np.array_equal(ids, sample["id"].values), f"{m}: test ids do not match sample_submission"
    ens_test = ens_test + wi * p
sub = pd.DataFrame({"id": sample["id"], "label": [classes[i] for i in ens_test.argmax(1)]})
assert len(sub) == len(sample) and sub["id"].is_unique and sub["label"].isin(classes).all()
Path("submissions").mkdir(exist_ok=True)
out = f"submissions/{time.strftime('%Y%m%d-%H%M')}_{a.name}.csv"
sub.to_csv(out, index=False)
print("\nwrote", out)

stamp = time.strftime("%Y%m%d-%H%M%S")
rec = dict(name=a.name, user=who(), model="ensemble", fold=0, val_acc=ens_acc, members=a.members,
           weights=w.round(4).tolist(), test_members=tm, oracle=oracle, submission=out, time=stamp)
Path("results/runs").mkdir(parents=True, exist_ok=True)
fn = f"results/runs/{stamp}_{who()}_{a.name}.json"
json.dump(rec, open(fn, "w"), indent=1)
print("saved", fn)
