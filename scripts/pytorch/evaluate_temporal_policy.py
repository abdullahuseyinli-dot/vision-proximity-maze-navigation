#!/usr/bin/env python3
"""
tools/eval_temporal_torch.py

Evaluate a saved MariFlow temporal PyTorch model on a teleop CSV and generate:
- Overall accuracy + per-class metrics
- Confusion matrix (PNG + CSV)
- ROC curves per class
- Precision–Recall curves per class
- Confidence histogram
- Approximate Expected Calibration Error (ECE)

Usage (from project root "maze"):

  python ".\\tools\\eval_temporal_torch.py" ^
    --model ".\\model_marflow_torch\\best.pt" ^
    --labelmap ".\\model_marflow_torch\\labelmap.json" ^
    --norm ".\\model_marflow_torch\\normalization_marflow_torch.json" ^
    --csv ".\\labels_cam128_final2.csv" ^
    --images-root ".\\data_cam128_final2" ^
    --batch 64 ^
    --amp
"""

import argparse, json, csv
from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import cv2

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

# ---------------------------------------------------------------------
# Paths / constants (aligned with training/autopilot)
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

SYN = {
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


def canon_action(a: str) -> str:
    s = str(a).strip().lower()
    return SYN.get(s, s)


def parse_args():
    ap = argparse.ArgumentParser("Evaluate MariFlow temporal PyTorch model on a teleop CSV")
    ap.add_argument("--model", required=True, help="Path to .pt model (state_dict)")
    ap.add_argument("--labelmap", default="", help="Path to labelmap.json (optional)")
    ap.add_argument("--norm", "--normalization", dest="norm", default="",
                    help="Path to normalization_marflow_torch.json (optional)")
    ap.add_argument("--csv", required=True, help="Teleop labels CSV (original/combined etc.)")
    ap.add_argument("--images-root", required=True,
                    help="Root folder for images (e.g., ./data_cam128_final2)")
    ap.add_argument("--img-size", type=int, default=0,
                    help="Override image size (default: from norm JSON)")
    ap.add_argument("--T", type=int, default=0,
                    help="Override sequence length (default: from norm JSON)")
    ap.add_argument("--stride", type=int, default=2,
                    help="Frame stride between consecutive sequences")
    ap.add_argument("--max-gap", type=float, default=0.8,
                    help="Max time gap (sec) allowed inside a sequence; larger => new buffer")
    ap.add_argument("--label-offset", type=int, default=1,
                    help="How many frames AFTER last input frame label is taken from (0/1)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--sonar-max", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional max number of sequences to evaluate (0 = all)")
    ap.add_argument("--amp", action="store_true",
                    help="Use mixed precision on CUDA")
    ap.add_argument("--outdir", type=str, default="",
                    help="Where to write metrics/plots "
                         "(default: <model_folder>/eval_temporal_metrics)")
    return ap.parse_args()


# ---------------------------------------------------------------------
# Image / sonar preprocessing (mirrors training)
# ---------------------------------------------------------------------

def smart_crop_resize(rgb, out_size: int):
    """
    Same crop as training/autopilot:
    - Strip top black band / empty area
    - Possibly remove some of top if aspect ratio is weird
    - Resize to square out_size x out_size
    """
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


def normalize_sonar_list(vals, sonar_max: float):
    out = []
    for v in vals:
        try:
            v = float(v)
        except Exception:
            v = sonar_max
        if not np.isfinite(v):
            v = sonar_max
        v = max(0.0, min(sonar_max, v))
        out.append(v / sonar_max)
    return out


def resolve_path(rel_or_abs: str, images_root: Path) -> Path | None:
    rel_or_abs = rel_or_abs.replace("\\", "/")
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    trials = [
        images_root / p,
        ROOT / p,
    ]
    for t in trials:
        if t.exists():
            return t
    return None


def load_rows(csv_path: Path, img_root: Path, sonar_max: float):
    """
    CSV → list of (t, img_full_path, action_str, sonar[5])
    sonar is normalized to [0,1] if columns present; else zeros later.
    """
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return rows
        low = {(c or "").lower(): (c or "") for c in reader.fieldnames}
        key_t   = low.get("t", "t")
        key_img = low.get("relpath", "relpath")
        key_act = low.get("action", "action")

        kf_keys = [low.get(k) for k in
                   ["r_front_kf", "r_fl_kf", "r_fr_kf", "r_left_kf", "r_right_kf"]
                   if low.get(k)]
        raw_keys = [low.get(k) for k in
                    ["r_front_raw", "r_fl_raw", "r_fr_raw", "r_left_raw", "r_right_raw"]
                    if low.get(k)]
        use_kf = (len(kf_keys) == 5)
        src_keys = kf_keys if use_kf else raw_keys

        for r in reader:
            try:
                t = float(r.get(key_t, "0"))
            except Exception:
                t = 0.0

            act = canon_action(r.get(key_act, ""))
            

            rel = str(r.get(key_img, "")).strip()
            p = resolve_path(rel, img_root)
            if p is None:
                continue

            sonar = []
            if len(src_keys) == 5:
                vals = [r.get(c, "") for c in src_keys]
                sonar = normalize_sonar_list(vals, sonar_max=sonar_max)

            rows.append((t, str(p), act, sonar))
    rows.sort(key=lambda x: x[0])
    return rows


def build_sequences(rows, T, stride, max_gap, label_offset):
    """
    Build sequences of length T with label label_offset steps AFTER last frame.

    rows: list of (t, path, action, sonar_list)
    Returns: list of (paths[T], sonar[T,5], label_action_str)
    """
    seqs = []
    buf = []
    last_t = None
    for (t, p, a, s) in rows:
        if last_t is not None and (t - last_t) > max_gap:
            buf.clear()
        buf.append((t, p, a, s))
        last_t = t

        while len(buf) >= (T + label_offset):
            win   = buf[-(T + label_offset):]
            x_win = win[:T]
            y_row = win[-1]

            imgs = [w[1] for w in x_win]
            sns  = [w[3] if w[3] else [0, 0, 0, 0, 0] for w in x_win]
            y_act = y_row[2]

            seqs.append((imgs, np.asarray(sns, np.float32), y_act))

            if stride <= 0:
                break
            if len(buf) >= stride:
                buf = buf[stride:]
            else:
                break
    return seqs


# ---------------------------------------------------------------------
# Dataset for evaluation
# ---------------------------------------------------------------------

class EvalSequenceDataset(Dataset):
    def __init__(self, seqs, labelmap, img_size):
        """
        seqs: list of (paths[T], sonar[T,5], action_str)
        labelmap: dict {class_name -> index}
        """
        self.seqs = seqs
        self.labelmap = labelmap
        self.img_size = img_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self.std  = np.array(IMAGENET_STD,  dtype=np.float32).reshape(3, 1, 1)

    def __len__(self):
        return len(self.seqs)

    def _load_img(self, path):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = smart_crop_resize(rgb, self.img_size)
        return rgb

    def _to_tensor(self, rgb):
        img = rgb.astype(np.float32) / 255.0
        chw = np.transpose(img, (2, 0, 1))
        chw = (chw - self.mean) / self.std
        return torch.from_numpy(chw)

    def __getitem__(self, idx):
        paths, sonar_np, act_str = self.seqs[idx]

        imgs = []
        for p in paths:
            rgb = self._load_img(p)
            imgs.append(self._to_tensor(rgb))

        imgs  = torch.stack(imgs, dim=0)  # [T,3,H,W]
        sonar = torch.from_numpy(sonar_np.astype(np.float32))  # [T,5]

        canon = canon_action(act_str)
        if canon not in self.labelmap:
            
            y = 0
        else:
            y = int(self.labelmap[canon])
        label = torch.tensor(y, dtype=torch.long)
        return imgs, sonar, label


# ---------------------------------------------------------------------
# Model (same as training/autopilot)
# ---------------------------------------------------------------------

try:
    from torchvision.models import MobileNet_V3_Small_Weights
except Exception:
    MobileNet_V3_Small_Weights = None


class MariFlowNet(nn.Module):
    def __init__(self, img_size, T, freeze_backbone: bool = False):
        super().__init__()
        try:
            if MobileNet_V3_Small_Weights is not None:
                weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
                mbv3 = models.mobilenet_v3_small(weights=weights)
            else:
                mbv3 = models.mobilenet_v3_small(pretrained=True)
        except TypeError:
            mbv3 = models.mobilenet_v3_small(pretrained=True)

        self.backbone = mbv3.features
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = mbv3.classifier[0].in_features

        self.sonar_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(inplace=True),
            nn.LayerNorm(32),
        )

        self.temporal_dropout = nn.Dropout(0.10)
        self.rnn = nn.LSTM(
            input_size=feat_dim + 32,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.head = nn.Sequential(
            nn.Linear(128 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 3),
        )

    def forward(self, img_seq, sonar_seq):
        """
        img_seq: [B,T,3,H,W]
        sonar_seq: [B,T,5]
        """
        B, T, C, H, W = img_seq.shape
        x = img_seq.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.pool(feats).view(B, T, -1)

        sonar = sonar_seq.view(B * T, 5)
        sonar = self.sonar_mlp(sonar).view(B, T, -1)

        x_cat = torch.cat([feats, sonar], dim=-1)
        x_cat = self.temporal_dropout(x_cat)
        rnn_out, _ = self.rnn(x_cat)
        last = rnn_out[:, -1, :]
        logits = self.head(last)
        return logits


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------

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
    from tensorflow import keras as tfkeras  # only for one-hot, lightweight

    y_true_oh = tfkeras.utils.to_categorical(y_true, num_classes=len(classes))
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
    from tensorflow import keras as tfkeras  # only for one-hot

    y_true_oh = tfkeras.utils.to_categorical(y_true, num_classes=len(classes))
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


def expected_calibration_error(y_true, y_prob, n_bins=15):
    """
    Simple ECE: bin confidences of predicted class and integrate |acc - conf|.
    """
    y_pred = np.argmax(y_prob, axis=1)
    conf = y_prob[np.arange(len(y_pred)), y_pred]
    correct = (y_pred == y_true).astype(np.float32)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc_bin = correct[mask].mean()
        conf_bin = conf[mask].mean()
        weight = mask.mean()
        ece += np.abs(acc_bin - conf_bin) * weight
    return float(ece)


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------

def main():
    args = parse_args()

    model_path = Path(args.model)
    csv_path   = Path(args.csv)
    img_root   = Path(args.images_root)

    # Determine outdir
    if args.outdir:
        outdir = Path(args.outdir)
    else:
        outdir = model_path.parent / "eval_temporal_metrics"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] model      : {model_path}")
    print(f"[INFO] csv        : {csv_path}")
    print(f"[INFO] images-root: {img_root}")
    print(f"[INFO] outdir     : {outdir}")

    
    norm_path = None
    if args.norm:
        norm_path = Path(args.norm)
    else:
        
        cand = [
            model_path.with_name("normalization_marflow_torch.json"),
            model_path.with_name("normalization.json"),
        ]
        for p in cand:
            if p.exists():
                norm_path = p
                break

    norm_meta = {}
    if norm_path and norm_path.exists():
        try:
            norm_meta = json.load(open(norm_path, "r"))
            print(f"[INFO] Loaded normalization meta from {norm_path.name}")
        except Exception as e:
            print(f"[WARN] Could not parse {norm_path}: {e}")

    
    labelmap_path = None
    if args.labelmap:
        labelmap_path = Path(args.labelmap)
    else:
        cand = [
            model_path.with_name("labelmap.json"),
            ROOT / "model_marflow_torch" / "labelmap.json",
        ]
        for p in cand:
            if p.exists():
                labelmap_path = p
                break

    if labelmap_path and labelmap_path.exists():
        labelmap = json.load(open(labelmap_path, "r"))
        print(f"[INFO] Loaded labelmap from {labelmap_path}")
    else:
        
        if "labelmap" in norm_meta:
            labelmap = norm_meta["labelmap"]
            print(f"[INFO] Using labelmap from normalization meta")
        else:
            
            labelmap = {"forward": 0, "left": 1, "right": 2}
            print(f"[WARN] No labelmap found; using default {{forward:0,left:1,right:2}}")

    
    inv = {v: k for k, v in labelmap.items()}
    num_classes = len(inv)
    classes = [inv[i] for i in range(num_classes)]
    print(f"[INFO] classes: {classes}")

    
    T = args.T or int(norm_meta.get("T", 8))
    img_size = args.img_size or int(norm_meta.get("image_size", [128, 128])[0])
    print(f"[INFO] Using T={T}, img_size={img_size}")

    
    rows = load_rows(csv_path, img_root, sonar_max=args.sonar_max)
    if not rows:
        raise RuntimeError(f"No usable rows found in {csv_path}")

    print(f"[INFO] loaded {len(rows)} raw rows from CSV")

    seqs = build_sequences(
        rows,
        T=T,
        stride=args.stride,
        max_gap=args.max_gap,
        label_offset=args.label_offset,
    )
    print(f"[INFO] built {len(seqs)} sequences.")

    if args.limit and args.limit > 0:
        seqs = seqs[:args.limit]
        print(f"[INFO] limiting to first {len(seqs)} sequences for eval.")

    if len(seqs) == 0:
        raise RuntimeError("No sequences built; check T/stride/max-gap/label-offset settings.")

    
    ds = EvalSequenceDataset(seqs, labelmap=labelmap, img_size=img_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0 if device.type == "cpu" else 4
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=num_workers, pin_memory=(device.type == "cuda"))

    print(f"[INFO] device: {device}")

    
    model = MariFlowNet(img_size=img_size, T=T, freeze_backbone=False).to(device)
    sd = torch.load(model_path, map_location=device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    use_amp = bool(args.amp and device.type == "cuda")
    if use_amp:
        print("[INFO] AMP (mixed precision) enabled for evaluation.")

    
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for imgs, sonar, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            sonar  = sonar.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(imgs, sonar)
                probs  = torch.softmax(logits, dim=1)

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    
    overall_acc = float((y_true == y_pred).mean())
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    ece = expected_calibration_error(y_true, y_prob, n_bins=15)

    
    class_counts_true = {classes[i]: int(np.sum(y_true == i)) for i in range(num_classes)}
    class_counts_pred = {classes[i]: int(np.sum(y_pred == i)) for i in range(num_classes)}

    print(f"[INFO] Overall accuracy: {overall_acc:.4f}")
    print(f"[INFO] ECE (approx): {ece:.4f}")
    print("[INFO] Per-class metrics:")
    for i, c in enumerate(classes):
        cstat = report.get(c, {})
        print(f"  {c:8s}  prec={cstat.get('precision', 0):.3f}  "
              f"rec={cstat.get('recall', 0):.3f}  f1={cstat.get('f1-score', 0):.3f}")

    
    metrics = {
        "overall_accuracy": overall_acc,
        "num_sequences": int(len(y_true)),
        "classes": classes,
        "class_report": report,
        "class_counts_true": class_counts_true,
        "class_counts_pred": class_counts_pred,
        "ece": ece,
    }
    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Wrote {outdir / 'metrics.json'}")

    
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(outdir / "confusion_matrix.csv")
    print(f"[INFO] Wrote {outdir / 'confusion_matrix.csv'}")

    
    plot_confusion_matrix(cm, classes, outdir / "confusion_matrix.png")
    print(f"[INFO] Wrote confusion_matrix.png")

    try:
        plot_roc_curves(y_true, y_prob, classes, outdir / "roc_curves.png")
        print(f"[INFO] Wrote roc_curves.png")

        plot_pr_curves(y_true, y_prob, classes, outdir / "pr_curves.png")
        print(f"[INFO] Wrote pr_curves.png")
    except Exception as e:
        print(f"[WARN] Could not generate ROC/PR curves: {e}")

    plot_confidence_hist(y_true, y_prob, outdir / "confidence_hist.png")
    print(f"[INFO] Wrote confidence_hist.png")

    print("[DONE] Temporal evaluation complete.")


if __name__ == "__main__":
    main()
