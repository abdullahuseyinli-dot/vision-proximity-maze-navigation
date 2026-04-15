#!/usr/bin/env python3
"""
tools/eval_model_metrics.py

Evaluate a saved teleop model (.h5/.keras) on a teleop CSV and generate:
- Overall accuracy and per-class metrics
- Confusion matrix (PNG + CSV)
- ROC curves per class
- Precision–Recall curves per class
- Probability calibration / confidence histogram

Usage (from project root):

  python ".\\tools\\eval_model_metrics.py" ^
    --model ".\\snapshots\\model_20251116_104756\\model.h5" ^
    --csv ".\\labels_cam128_final3.csv" ^
    --images-root ".\\data_cam128_final3" ^
    --img-size 128 ^
    --batch 256
"""

import argparse, json, csv
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras


import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
)



ROOT = Path(__file__).resolve().parents[1]

ACTION_CANON = ["forward", "left", "right"]
ACTION_SYNONYMS = {
    "f": "forward",
    "0": "forward",
    "straight": "forward",
    "ahead": "forward",
    "forward": "forward",
    "fwd": "forward",
    "l": "left",
    "1": "left",
    "left": "left",
    "r": "right",
    "2": "right",
    "right": "right",
}

IMG_COL_CAND = [
    "relpath", "image", "img", "img_path", "image_path",
    "path", "filepath", "file", "filename", "file_path"
]
ACT_COL_CAND = ["action", "label", "class", "cmd", "direction", "move", "steer", "y"]
SONAR_GROUPS = [
    ["r_front_kf", "r_fl_kf", "r_fr_kf", "r_left_kf", "r_right_kf"],  
    ["r_front_raw", "r_fl_raw", "r_fr_raw", "r_left_raw", "r_right_raw"],
]



def parse_args():
    ap = argparse.ArgumentParser("Evaluate saved teleop model and dump metrics/plots")
    ap.add_argument("--model", required=True, help="Path to .h5 / .keras model")
    ap.add_argument("--csv", required=True, help="Teleop labels CSV")
    ap.add_argument("--images-root", required=True,
                    help="Root folder for images (e.g., ./data_cam128_final3)")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--sonar-max", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional max number of rows to eval (0 = all)")
    ap.add_argument("--outdir", type=str, default="",
                    help="Where to write metrics/plots (default: <model_folder>/eval_metrics)")
    return ap.parse_args()



def canon(a):
    s = str(a).strip().lower()
    return ACTION_SYNONYMS.get(s, s)


def to_lower_map(cols):
    return {c.lower(): c for c in cols}


def pick_cols(df):
    low = to_lower_map(df.columns)
    img = next(c for c in IMG_COL_CAND if c in low)
    act = next(c for c in ACT_COL_CAND if c in low)
    sonar = []
    for g in SONAR_GROUPS:
        if all(c in low for c in g):
            sonar = [low[c] for c in g]
            break
    return low[img], low[act], sonar


def resolve_path(rel_or_abs: str, images_root: Path) -> Path | None:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    trials = [
        images_root / p,
        images_root / "data" / p,
        ROOT / p,
        ROOT / "data" / p,
        ROOT / "teleop" / "data" / p,
        ROOT / "teleop" / p,
        ROOT / "teleop" / "data_cam128" / p,
        ROOT / "data_cam128" / p,
    ]
    for t in trials:
        if t.exists():
            return t
    return None


def smart_crop_resize(rgb, out_size: int):
    """
    Match the training / autopilot cropping:
    - Strip top black band.
    - Keep main bottom region.
    """
    import cv2
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    row_mean = gray.mean(axis=1)
    thr = max(18.0, 0.20 * float(gray.mean()))
    top_idx = int(np.argmax(row_mean > thr))
    if row_mean[top_idx] <= thr:
        top_idx = 0
    bottom_idx = h - int(np.argmax((row_mean[::-1] > thr)))
    if bottom_idx <= top_idx:
        top_idx, bottom_idx = 0, h
    cap = int(0.35 * h)
    top_idx = min(top_idx, cap)
    bottom_idx = max(bottom_idx, h - cap)
    roi = rgb[top_idx:bottom_idx, :, :]

    h2, w2 = roi.shape[:2]
    if max(h2, w2) / max(1, min(h2, w2)) > 1.15:
        roi = roi[int(h2 * 0.30):, :]

    return cv2.resize(roi, (out_size, out_size), interpolation=cv2.INTER_AREA)


def load_rows(csv_path: Path, images_root: Path, sonar_max: float):
    """
    Robust reader for CSV with image paths, labels, and sonar.
    Matches your training script behaviour, including sonar normalization.
    """
    rows, missing = [], 0

    
    try:
        df_head = pd.read_csv(csv_path, nrows=1)
    except Exception:
        df_head = pd.read_csv(csv_path, nrows=1, engine="python")

    img_col, act_col, sonar_cols = pick_cols(df_head)

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lowmap = { (c or "").strip().lower(): (c or "").strip()
                   for c in (reader.fieldnames or []) }
        img_key = lowmap.get(img_col.lower(), img_col)
        act_key = lowmap.get(act_col.lower(), act_col)
        sonar_keys = [lowmap.get(c.lower(), c) for c in sonar_cols]

        for r in reader:
            a = canon(r.get(act_key, ""))
            if a not in ACTION_CANON:
                continue

            rel = str(r.get(img_key, "")).strip()
            ip = resolve_path(rel, images_root)
            if ip is None:
                missing += 1
                continue

            sonar = None
            if sonar_keys:
                vals = []
                for c in sonar_keys:
                    v = r.get(c, "")
                    try:
                        v = float(v)
                    except Exception:
                        v = np.nan
                    if not np.isfinite(v):
                        v = sonar_max
                    vals.append(max(0.0, min(sonar_max, v)) / sonar_max)
                sonar = vals

            rows.append((str(ip), a, sonar))

    if missing:
        print(f"[WARN] Skipped {missing} rows due to missing images.")
    has_sonar = any(rr[2] is not None for rr in rows)
    return rows, has_sonar


def load_image_rgb(path, out_size):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return smart_crop_resize(img, out_size)




def make_eval_dataset(rows, img_size, batch):
    def gen():
        for p, a, s in rows:
            img = load_image_rgb(p, img_size).astype(np.uint8)
            y = ACTION_CANON.index(a)
            if s is None:
                sonar = np.zeros(5, np.float32)
            else:
                sonar = np.array(s, np.float32)
            yield (img, sonar), y

    sig = (
        (
            tf.TensorSpec((img_size, img_size, 3), tf.uint8),
            tf.TensorSpec((5,), tf.float32),
        ),
        tf.TensorSpec((), tf.int32),
    )

    AUT = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)

    def map_eval(x, y):
        img, sonar = x
        img = tf.cast(img, tf.float32)
        img = tf.keras.applications.mobilenet_v3.preprocess_input(img)
        return (img, sonar), y

    ds = (ds.batch(batch)
            .map(map_eval, num_parallel_calls=AUT)
            .prefetch(AUT))
    return ds




def plot_confusion_matrix(cm, classes, out_png):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_roc_curves(y_true, y_prob, classes, out_png):
    y_true_oh = keras.utils.to_categorical(y_true, num_classes=len(classes))
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{c} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_pr_curves(y_true, y_prob, classes, out_png):
    y_true_oh = keras.utils.to_categorical(y_true, num_classes=len(classes))
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, c in enumerate(classes):
        precision, recall, _ = precision_recall_curve(y_true_oh[:, i], y_prob[:, i])
        ax.plot(recall, precision, label=c)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confidence_hist(y_true, y_prob, out_png):
    y_pred = np.argmax(y_prob, axis=1)
    conf = y_prob[np.arange(len(y_pred)), y_pred]
    correct = (y_pred == y_true)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(conf[correct], bins=20, alpha=0.7, label="Correct")
    ax.hist(conf[~correct], bins=20, alpha=0.7, label="Incorrect")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Confidence Histogram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)




def main():
    a = parse_args()

    model_path = Path(a.model)
    csv_path = Path(a.csv)
    images_root = Path(a.images_root)

    if a.outdir:
        outdir = Path(a.outdir)
    else:
        outdir = model_path.parent / "eval_metrics"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] model      : {model_path}")
    print(f"[INFO] csv        : {csv_path}")
    print(f"[INFO] images-root: {images_root}")
    print(f"[INFO] outdir     : {outdir}")

    
    rows, has_sonar = load_rows(csv_path, images_root, sonar_max=a.sonar_max)
    if a.limit and a.limit > 0:
        rows = rows[:a.limit]
    if not rows:
        raise RuntimeError("No usable rows found in CSV.")

    print(f"[INFO] usable rows: {len(rows)} | sonar used: {has_sonar}")

    
    ds_eval = make_eval_dataset(rows, a.img_size, a.batch)

    
    print("[INFO] Loading model...")
    model = keras.models.load_model(str(model_path), compile=False)
    print("[INFO] Model loaded.")

    
    y_true_list, y_prob_list = [], []
    for (img_b, sonar_b), y_b in ds_eval:
        probs = model([img_b, sonar_b], training=False)  
        y_true_list.append(y_b.numpy())
        y_prob_list.append(probs.numpy())  

    y_true = np.concatenate(y_true_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    
    overall_acc = float((y_true == y_pred).mean())
    print(f"[INFO] Overall accuracy: {overall_acc:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=ACTION_CANON,
        output_dict=True,
        zero_division=0,
    )

    
    metrics = {
        "overall_accuracy": overall_acc,
        "num_samples": int(len(y_true)),
        "class_report": report,
        "class_counts_true": {
            ACTION_CANON[i]: int(np.sum(y_true == i)) for i in range(3)
        },
        "class_counts_pred": {
            ACTION_CANON[i]: int(np.sum(y_pred == i)) for i in range(3)
        },
    }
    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Wrote metrics.json")

    
    cm_df = pd.DataFrame(cm, index=ACTION_CANON, columns=ACTION_CANON)
    cm_df.to_csv(outdir / "confusion_matrix.csv")
    print(f"[INFO] Wrote confusion_matrix.csv")

    
    plot_confusion_matrix(cm, ACTION_CANON, outdir / "confusion_matrix.png")
    print("[INFO] Wrote confusion_matrix.png")

    plot_roc_curves(y_true, y_prob, ACTION_CANON, outdir / "roc_curves.png")
    print("[INFO] Wrote roc_curves.png")

    plot_pr_curves(y_true, y_prob, ACTION_CANON, outdir / "pr_curves.png")
    print("[INFO] Wrote pr_curves.png")

    plot_confidence_hist(y_true, y_prob, outdir / "confidence_hist.png")
    print("[INFO] Wrote confidence_hist.png")

    print("[DONE] Evaluation complete.")


if __name__ == "__main__":
    main()

