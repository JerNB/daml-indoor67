"""Stage A: reproduce the 4-model fold-0 baseline and list every error.

Read-only: uses results/probs/*_val.npz, never touches the originals.
Outputs (analysis/out/):
  a1_env.json        versions, hashes, integrity checks
  a2_errors.csv      one row per ensemble error (truth, top-2, members' answers, aspect ratio)
  a2_rescued_lost.csv  images the ensemble gets right/wrong vs Large+TTA alone
  a2_confusion.csv   most frequent (truth -> predicted) pairs with class support
  a2_errors.html     thumbnails: original image + the center crop the model actually saw
Run:  DATA_ROOT=data python analysis/a_baseline_errors.py
"""
import hashlib, json, os, platform, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "src")
from common import data_root

MEMBERS = ["loc_l22k_tta", "loc_vitb21k_lr3e5_tta", "loc_swinb22k_tta", "loc_b22k_sm005_tta"]
SHORT = ["L", "ViT", "Swin", "B"]
OUT = Path("analysis/out"); OUT.mkdir(parents=True, exist_ok=True)
root = data_root()


def sha(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if n:                      # checkpoints are big: hash first n bytes + size (fingerprint, not full hash)
            h.update(f.read(n)); h.update(str(os.path.getsize(path)).encode())
        else:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- A1: environment + integrity
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
cls2idx = {c: i for i, c in enumerate(classes)}
train = pd.read_csv(root / "train.csv").merge(pd.read_csv("splits/folds.csv"), on="id")
fold_of = train.set_index("id")["fold"]
label_of = train.set_index("id")["label"]

env = {}
try:
    import torch, timm, torchvision
    env.update(torch=torch.__version__, cuda=torch.version.cuda, timm=timm.__version__,
               torchvision=torchvision.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except ImportError:
    pass
env.update(python=platform.python_version(), numpy=np.__version__,
           git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           git_dirty=subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines(),
           sha_folds=sha("splits/folds.csv"), sha_classes=sha(root / "classes.csv"), sha_train=sha(root / "train.csv"),
           ckpt_fingerprint={p.name: sha(p, 1 << 20) for p in sorted((root / "checkpoints").glob("*.pt"))})

P, checks = {}, {}
ids0 = None
for m in MEMBERS:
    z = np.load(f"results/probs/{m}_val.npz")
    ids, p = z["ids"], z["probs"].astype(np.float32)
    ids0 = ids if ids0 is None else ids0
    rs = p.sum(1)
    checks[m] = dict(n=len(ids), unique=bool(len(set(ids)) == len(ids)), same_order=bool(np.array_equal(ids, ids0)),
                     n_classes=p.shape[1], finite=bool(np.isfinite(p).all()),
                     rowsum_min=float(rs.min()), rowsum_max=float(rs.max()),
                     all_fold0=bool((fold_of.loc[ids] == 0).all()),     # val images were held out of training
                     model=str(z["model"]), fold=int(z["fold"]), tta=bool(z["tta"]))
    P[m] = p
assert all(c["same_order"] and c["unique"] and c["all_fold0"] for c in checks.values())
y = label_of.loc[ids0].map(cls2idx).values
env["checks"] = checks

ens = sum(P.values()) / len(P)
pred = ens.argmax(1)
right = {m: P[m].argmax(1) == y for m in MEMBERS}
ens_right = pred == y
env["ensemble_correct"] = f"{int(ens_right.sum())}/{len(y)} = {ens_right.mean():.6f}"
env["singles"] = {m: round(float(right[m].mean()), 6) for m in MEMBERS}
json.dump(env, open(OUT / "a1_env.json", "w"), indent=1)
print(json.dumps({k: env[k] for k in ["ensemble_correct", "singles", "git_commit", "sha_folds"]}, indent=1))

# ---------------------------------------------------------------- A2: error table
any_member = np.any([right[m] for m in MEMBERS], axis=0)
top2 = np.argsort(-ens, 1)[:, :2]
rows = []
for i in np.where(~ens_right)[0]:
    img = Image.open(root / "images" / "train" / f"{ids0[i]}.jpg") if (root / "images/train" / f"{ids0[i]}.jpg").exists() else None
    fp = train.set_index("id").loc[ids0[i], "file_path"]
    w, h = Image.open(root / "images" / fp).size
    r = dict(id=ids0[i], file_path=fp, truth=classes[y[i]], pred=classes[top2[i, 0]], pred_p=round(float(ens[i, top2[i, 0]]), 3),
             second=classes[top2[i, 1]], second_p=round(float(ens[i, top2[i, 1]]), 3),
             truth_p=round(float(ens[i, y[i]]), 3), truth_in_top2=bool(top2[i, 1] == y[i]),
             group="member_right_ensemble_wrong" if any_member[i] else "all_members_wrong",
             width=w, height=h, aspect=round(w / h, 2))
    for m, s in zip(MEMBERS, SHORT):
        r[f"{s}_pred"] = classes[P[m][i].argmax()]
        r[f"{s}_conf"] = round(float(P[m][i].max()), 3)
    rows.append(r)
err = pd.DataFrame(rows).sort_values(["group", "truth"])
err.to_csv(OUT / "a2_errors.csv", index=False)

L = right["loc_l22k_tta"]
rl = pd.DataFrame({"id": ids0, "truth": [classes[k] for k in y], "ens_pred": [classes[k] for k in pred],
                   "L_pred": [classes[k] for k in P["loc_l22k_tta"].argmax(1)]})
rl["change"] = np.where(ens_right & ~L, "rescued", np.where(~ens_right & L, "lost", ""))
rl[rl.change != ""].to_csv(OUT / "a2_rescued_lost.csv", index=False)

support = pd.Series(y).map(lambda k: classes[k]).value_counts()
conf = err.groupby(["truth", "pred"]).size().rename("n").reset_index().sort_values("n", ascending=False)
conf["truth_support_fold0"] = conf["truth"].map(support)
conf.to_csv(OUT / "a2_confusion.csv", index=False)

# summary numbers
print(f"errors {len(err)}: member-right/ensemble-wrong {int((err.group=='member_right_ensemble_wrong').sum())}, "
      f"all-wrong {int((err.group=='all_members_wrong').sum())}, truth in top-2 {int(err.truth_in_top2.sum())}")
print(f"vs Large+TTA: rescued {int((ens_right & ~L).sum())}, lost {int((~ens_right & L).sum())}")
print(f"all members wrong but ensemble right: {int((ens_right & ~any_member).sum())}")
print("aspect ratio: errors median", err.aspect.median(), "| all fold0 median",
      np.median([Image.open(root / 'images' / fp).size[0] / Image.open(root / 'images' / fp).size[1]
                 for fp in train.set_index('id').loc[ids0, 'file_path']]).round(2))
print(conf.head(12).to_string(index=False))

# ---------------------------------------------------------------- thumbnails (original + 288 center crop as the model saw it)
th = OUT / "thumbs"; th.mkdir(exist_ok=True)
cards = []
for r in err.itertuples():
    im = Image.open(root / "images" / r.file_path).convert("RGB")
    a = im.copy(); a.thumbnail((240, 240)); a.save(th / f"{r.id}_orig.jpg", quality=80)
    s = int(288 / 0.875); w, h = im.size; k = s / min(w, h)
    rs = im.resize((round(w * k), round(h * k)))
    l, t = (rs.width - 288) // 2, (rs.height - 288) // 2
    c = rs.crop((l, t, l + 288, t + 288)); c.thumbnail((160, 160)); c.save(th / f"{r.id}_crop.jpg", quality=80)
    members = " ".join(f"{s}:{getattr(r, s + '_pred')}({getattr(r, s + '_conf'):.2f})" for s in SHORT)
    cards.append(f'<div class="c {r.group}"><img src="thumbs/{r.id}_orig.jpg"><img src="thumbs/{r.id}_crop.jpg">'
                 f'<p><b>{r.truth}</b> &rarr; {r.pred} ({r.pred_p}) | 2nd {r.second} ({r.second_p}) | truth p {r.truth_p}'
                 f'<br>{r.id} &middot; {r.width}x{r.height} &middot; {r.group}<br><small>{members}</small></p></div>')
html = ("<!doctype html><meta charset=utf-8><title>Fold-0 ensemble errors</title><style>"
        "body{font:13px system-ui;margin:16px;background:#fafafa}.c{display:inline-block;width:420px;margin:6px;padding:6px;"
        "background:#fff;border:1px solid #ddd;vertical-align:top}.c img{max-height:160px;margin-right:4px}"
        ".member_right_ensemble_wrong{border-left:4px solid #e0a000}.all_members_wrong{border-left:4px solid #c33}</style>"
        f"<h1>{len(err)} fold-0 errors of the 4-model ensemble</h1><p>left: original; right: 288 center crop the model saw. "
        "Orange = at least one member right; red = all members wrong.</p>" + "".join(cards))
(OUT / "a2_errors.html").write_text(html, encoding="utf-8")
print("wrote", OUT)
