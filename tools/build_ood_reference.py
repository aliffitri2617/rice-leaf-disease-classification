"""
Build the reference file for PadiScan's "not a rice leaf" guard.

For every TRAIN image it takes the model's penultimate features, averages them per class
(class centroids), then measures how far the unseen VAL images are from the nearest centroid.
The 99th percentile of those validation distances becomes the cut-off: anything farther
away than that is treated as "not a rice leaf". The test set is not used.

Run from the repo root (Python 3.11 env with TensorFlow):
    py -3.11 tools/build_ood_reference.py --data-root "C:/Users/kechi/Downloads/RiceLeafDisease-BD5"

--data-root is the folder that CONTAINS RiceLeafBD/ (the CSVs store paths as data/RiceLeafBD/...).
Output: models/ood_reference.npz (a few KB).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--data-root", default=str(ROOT), help="folder that contains RiceLeafBD/")
p.add_argument("--model", default=str(ROOT / "models" / "bd5_effb0_300_best.keras"))
p.add_argument("--img-size", type=int, default=300)
p.add_argument("--percentile", type=float, default=99.0)
args = p.parse_args()

model = tf.keras.models.load_model(args.model, compile=False)
layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]


def features(batch):
    h = tf.convert_to_tensor(batch)
    for l in layers[:-1]:                      # everything except the final classifier
        h = l(h, training=False)
    if len(h.shape) == 4:
        h = tf.reduce_mean(h, axis=(1, 2))
    f = h.numpy().astype(np.float32)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def resolve(path):
    rel = Path(path)
    if rel.parts and rel.parts[0] == "data":
        rel = Path(*rel.parts[1:])
    return Path(args.data_root) / rel


def embed(csv_name, bs=16):
    df = pd.read_csv(ROOT / "data_splits" / csv_name)
    feats, labels, missing = [], [], 0
    for i in range(0, len(df), bs):
        chunk = df.iloc[i:i + bs]
        imgs, labs = [], []
        for _, r in chunk.iterrows():
            fp = resolve(r["image_path"])
            if not fp.exists():
                missing += 1
                continue
            im = ImageOps.exif_transpose(Image.open(fp)).convert("RGB").resize((args.img_size, args.img_size))
            imgs.append(np.asarray(im, dtype=np.float32))
            labs.append(r["class_name"])
        if imgs:
            feats.append(features(np.stack(imgs)))
            labels += labs
        print(f"\r{csv_name}: {min(i + bs, len(df))}/{len(df)}", end="")
    print(f"  (missing files: {missing})")
    if not feats:
        raise SystemExit(f"No images found — check --data-root (looked for e.g. {resolve(df.iloc[0]['image_path'])})")
    return np.concatenate(feats), np.array(labels)


tr_f, tr_y = embed("train.csv")
classes = sorted(set(tr_y))
cent = np.stack([tr_f[tr_y == c].mean(0) for c in classes])
cent /= np.linalg.norm(cent, axis=1, keepdims=True)

va_f, _ = embed("val.csv")
d_val = np.min(1 - va_f @ cent.T, axis=1)
d_tr = np.min(1 - tr_f @ cent.T, axis=1)
thr = float(np.percentile(d_val, args.percentile))

print(f"\nTrain distance: median {np.median(d_tr):.4f} | max {d_tr.max():.4f}")
print(f"Val distance:   median {np.median(d_val):.4f} | p{args.percentile:.0f} {thr:.4f} | max {d_val.max():.4f}")
print(f"Threshold set to {thr:.4f} -> about {100 - args.percentile:.0f}% of real val leaves would be flagged.")

out = ROOT / "models" / "ood_reference.npz"
np.savez(out, centroids=cent.astype(np.float32), threshold=thr, classes=np.array(classes))
print(f"Saved {out}")
