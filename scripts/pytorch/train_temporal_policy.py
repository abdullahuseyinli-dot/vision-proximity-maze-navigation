"""Train the temporal image-and-sonar navigation policy."""

import os, json, argparse, csv, math, random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from torchvision import models
import cv2




ROOT = Path(__file__).resolve().parents[2]
TELEOP_DIR = ROOT / "data" / "teleop"


CSV_PREFERRED = [
    TELEOP_DIR / "labels_cam128_final2.csv",
]


IMG_ROOT_PREFERRED = [
    TELEOP_DIR / "data_cam128_final2",
]

ACTIONS = ["forward", "left", "right"]
SYN = {"f": "forward", "l": "left", "r": "right",
       "0": "forward", "1": "left", "2": "right"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

try:
    from torchvision.models import MobileNet_V3_Small_Weights
except Exception:
    MobileNet_V3_Small_Weights = None


def canon(a):
    s = str(a).strip().lower()
    return SYN.get(s, s)


def normalize_rel_path(rel_or_abs: str) -> str:
    return rel_or_abs.replace("\\", "/")


def resolve_path(rel_or_abs: str, images_root: Path):
    rel_or_abs = normalize_rel_path(rel_or_abs)
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    trials = [images_root / p, ROOT / p]
    for t in trials:
        if t.exists():
            return t
    return None




def smart_crop_resize(rgb, out_size: int):
    """Canonical crop used for BOTH training and autopilot."""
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
    """Convert list of raw/KF sonar values (meters) to [0,1] with clipping."""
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


def load_rows(csv_path: Path, img_root: Path, sonar_max: float):
    """
    CSV → list of (t, img_path, action, sonar[5])
    Uses KF sonar if present, otherwise raw. Normalizes to [0,1].
    """
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        low = {(c or "").lower(): (c or "") for c in (reader.fieldnames or [])}
        key_t   = low.get("t", "t")
        key_img = low.get("relpath", "relpath")
        key_act = low.get("action", "action")

        for row in reader:
            try:
                t = float(row.get(key_t, "0"))
            except Exception:
                t = 0.0

            act = canon(row.get(key_act, ""))
            if act not in ACTIONS:
                continue

            rp = str(row.get(key_img, "")).strip()
            p  = resolve_path(rp, img_root)
            if p is None:
                continue

            
            sonar = []
            kf_keys = [low.get(k) for k in
                       ["r_front_kf", "r_fl_kf", "r_fr_kf", "r_left_kf", "r_right_kf"]
                       if low.get(k)]
            raw_keys = [low.get(k) for k in
                        ["r_front_raw", "r_fl_raw", "r_fr_raw", "r_left_raw", "r_right_raw"]
                        if low.get(k)]
            if len(kf_keys) == 5:
                src = kf_keys
            else:
                src = raw_keys
            if len(src) == 5:
                vals = [row.get(c, "") for c in src]
                sonar = normalize_sonar_list(vals, sonar_max=sonar_max)

            rows.append((t, str(p), act, sonar))

    rows.sort(key=lambda x: x[0])
    return rows


def split_rows_into_runs_by_time_gap(rows, gap_seconds: float):
    """
    Given flat rows [(t, path, action, sonar), ...] sorted by t,
    split into pseudo-runs whenever the time gap exceeds `gap_seconds`.
    Used for legacy single-CSV datasets like labels_cam128_final2.csv.
    """
    if not rows:
        return []

    runs = []
    current = [rows[0]]
    last_t = rows[0][0]

    for row in rows[1:]:
        t = row[0]
        if (t - last_t) > gap_seconds and current:
            runs.append(current)
            current = []
        current.append(row)
        last_t = t

    if current:
        runs.append(current)

    return runs


def build_sequences(rows, T, stride, max_gap, label_offset):
    """
    Build sequences of length T with a label label_offset steps AFTER the last frame.

    For label_offset = 0:
        frames: t_{k-T+1} .. t_k, label: action at t_k
    For label_offset = 1:
        frames: t_{k-T+1} .. t_k, label: action at t_{k+1}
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
            y    = ACTIONS.index(canon(y_row[2]))

            seqs.append((imgs, np.asarray(sns, np.float32), y))

            if stride <= 0:
                break
            if len(buf) >= stride:
                buf = buf[stride:]
            else:
                break

    return seqs




class SequenceDataset(Dataset):
    def __init__(self, seqs, indices, img_size, training, flip_prob,
                 mean, std):
        self.seqs = seqs
        self.indices = list(indices)
        self.img_size = img_size
        self.training = training
        self.flip_prob = float(flip_prob if training else 0.0)
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std  = np.array(std,  dtype=np.float32).reshape(3, 1, 1)

    def __len__(self):
        return len(self.indices)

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
        seq_idx = self.indices[idx]
        paths, sonar_np, y = self.seqs[seq_idx]

        imgs = []
        for p in paths:
            rgb = self._load_img(p)
            imgs.append(self._to_tensor(rgb))

        imgs  = torch.stack(imgs, dim=0)                 
        sonar = torch.from_numpy(sonar_np.astype(np.float32))  
        label = torch.tensor(y, dtype=torch.long)

        
        if self.flip_prob > 0.0 and random.random() < self.flip_prob:
            imgs  = torch.flip(imgs, dims=[3])           
            sonar = sonar[:, [0, 2, 1, 4, 3]]            
            if label == 1:
                label = torch.tensor(2)
            elif label == 2:
                label = torch.tensor(1)

        return imgs, sonar, label


def make_dataloaders(all_seqs_with_runs, img_size, batch, seed,
                     flip_prob, num_workers, device, val_run_names=None):
    """
    all_seqs_with_runs: list of (run_id, paths, sonar, y)
    val_run_names: optional list of run_id strings to hold out for validation.
    """
    rng = np.random.default_rng(seed)

    run_ids   = [r for (r, _, _, _) in all_seqs_with_runs]
    uniq_runs = sorted(set(run_ids))

    
    seqs = [(paths, sonar, y) for (_, paths, sonar, y) in all_seqs_with_runs]

    
    if val_run_names:
        val_runs = set(val_run_names)
        train_idx = [i for i, r in enumerate(run_ids) if r not in val_runs]
        val_idx   = [i for i, r in enumerate(run_ids) if r in val_runs]
        if len(val_idx) == 0:
            print(f"[WARN] --val-runs={val_run_names} produced 0 val sequences; "
                  "falling back to random run-level split.")
            val_run_names = None

    if not val_run_names:
        if len(uniq_runs) >= 2:
            n_val_runs = max(1, int(0.2 * len(uniq_runs)))
            val_runs = set(rng.choice(uniq_runs, size=n_val_runs, replace=False).tolist())
            train_idx = [i for i, r in enumerate(run_ids) if r not in val_runs]
            val_idx   = [i for i, r in enumerate(run_ids) if r in val_runs]
            print(f"[INFO] run-level split: val runs = {sorted(val_runs)}")
        else:
            
            idx_by_cls = {i: [k for k, (_, _, y) in enumerate(seqs) if y == i]
                          for i in range(3)}
            validx = set()
            for i in range(3):
                arr = idx_by_cls[i]
                if not arr:
                    continue
                n = max(1, int(0.2 * len(arr)))
                validx |= set(rng.choice(arr, size=n, replace=False).tolist())
            train_idx = [i for i in range(len(seqs)) if i not in validx]
            val_idx   = list(validx)
            print("[INFO] only one run; using stratified sequence-level split.")

    counts = np.bincount([y for (_, _, y) in seqs], minlength=3)
    print(f"[INFO] sequences per class → F:{counts[0]} L:{counts[1]} R:{counts[2]}")
    print(f"[INFO] train sequences: {len(train_idx)} | val sequences: {len(val_idx)}")

    num_workers = max(0, int(num_workers))
    pin_memory  = (device.type == "cuda")

    train_ds = SequenceDataset(seqs, train_idx, img_size,
                               training=True, flip_prob=flip_prob,
                               mean=IMAGENET_MEAN, std=IMAGENET_STD)
    val_ds   = SequenceDataset(seqs, val_idx, img_size,
                               training=False, flip_prob=0.0,
                               mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=batch, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, counts




class MariFlowNet(nn.Module):
    def __init__(self, img_size, T, freeze_backbone: bool = True):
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

        self.pool     = nn.AdaptiveAvgPool2d((1, 1))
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


def effective_weights(counts, beta=0.999):
    counts = counts.astype(np.float32)
    eff = 1.0 - np.power(beta, np.maximum(counts, 1.0))
    w = (1.0 - beta) / np.maximum(eff, 1e-8)
    w = w / np.sum(w) * len(counts)
    return w


def train_one_epoch(model, loader, criterion, optimizer,
                    device, scaler, use_amp, epoch, max_grad_norm=5.0):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, sonar, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        sonar  = sonar.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(imgs, sonar)
            loss   = criterion(logits, labels)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None:
                clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    epoch_loss = running_loss / max(1, total)
    epoch_acc  = correct / max(1, total)
    print(f"[TRAIN] epoch {epoch} | loss {epoch_loss:.4f} | acc {epoch_acc:.4f}")
    return epoch_loss, epoch_acc


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device, use_amp, epoch):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    n_cls = 3
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for imgs, sonar, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        sonar  = sonar.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(imgs, sonar)
            loss   = criterion(logits, labels)
        running_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        for t, p in zip(labels.view(-1), preds.view(-1)):
            cm[int(t), int(p)] += 1

    epoch_loss = running_loss / max(1, total)
    epoch_acc  = correct / max(1, total)

    per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    print(f"[VAL]   epoch {epoch} | loss {epoch_loss:.4f} | acc {epoch_acc:.4f}")
    print(f"[VAL]   per-class acc → F:{per_class_acc[0]:.3f} "
          f"L:{per_class_acc[1]:.3f} R:{per_class_acc[2]:.3f}")
    return epoch_loss, epoch_acc, cm




def parse_args():
    ap = argparse.ArgumentParser("MariFlow-style temporal trainer (PyTorch, legacy single-CSV)")
    ap.add_argument("--csv", type=Path, default=None, help="Teleoperation labels CSV.")
    ap.add_argument("--images-root", type=Path, default=None, help="Root directory for captured images.")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--epochs",   type=int, default=20)
    ap.add_argument("--batch",    type=int, default=32)
    ap.add_argument("--seed",     type=int, default=1337)
    ap.add_argument("--sonar-max",   type=float, default=3.0)
    ap.add_argument("--flip-prob",   type=float, default=0.25)
    ap.add_argument("--T",           type=int,   default=8)
    ap.add_argument("--stride",      type=int,   default=2,
                    help="Frame stride between consecutive sequences (2 reduces overlap).")
    ap.add_argument("--max-gap",     type=float, default=0.8)
    ap.add_argument("--label-offset",type=int,   default=1,
                    help="How many frames AFTER the last input frame the label is taken from.")
    ap.add_argument("--amp", action="store_true",
                    help="Use mixed precision (CUDA only).")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="Freeze MobileNet backbone (recommended for small datasets).")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--val-runs", nargs="*", default=[],
                    help="Optional list of inferred run ids (run_000, run_001, ...) to hold out for validation.")
    ap.add_argument("--legacy-run-gap", type=float, default=5.0,
                    help="For labels_cam128_final2.csv: start a new run when Δt (s) > this.")
    return ap.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    use_amp = bool(args.amp and device.type == "cuda")
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    if use_amp:
        print("[INFO] AMP (mixed precision) enabled.")
    elif args.amp:
        print("[WARN] --amp requested but CUDA not available; running in float32.")

    
    csv_path = args.csv or next((p for p in CSV_PREFERRED if p.exists()), None)
    if csv_path is None or not csv_path.is_file():
        raise FileNotFoundError(f"Could not find labels_cam128_final2.csv in any of: {CSV_PREFERRED}")

    img_root = args.images_root or next((p for p in IMG_ROOT_PREFERRED if p.exists()), None)
    if args.images_root is not None and not args.images_root.is_dir():
        raise FileNotFoundError(f"Image root does not exist: {args.images_root}")
    if img_root is None:
        img_root = csv_path.parent  
        print(f"[WARN] data_cam128_final2 not found, falling back to {img_root}")

    print(f"[INFO] using CSV: {csv_path}")
    print(f"[INFO] using images root: {img_root}")

    rows = load_rows(csv_path, img_root, sonar_max=args.sonar_max)
    if not rows:
        raise RuntimeError(f"CSV {csv_path} produced 0 usable rows.")

    
    run_chunks = split_rows_into_runs_by_time_gap(rows, gap_seconds=args.legacy_run_gap)
    all_runs = []
    for i, chunk in enumerate(run_chunks):
        run_id = f"run_{i:03d}"
        all_runs.append((run_id, chunk, img_root))
        print(f"[INFO] inferred run {run_id}: {len(chunk)} frames")

    print(f"[INFO] inferred {len(all_runs)} runs from {csv_path.name} (gap > {args.legacy_run_gap:.2f}s)")

    
    all_seqs_with_runs = []
    for run_id, rows_run, _img_root in all_runs:
        seqs_run = build_sequences(
            rows_run, T=args.T, stride=args.stride,
            max_gap=args.max_gap, label_offset=args.label_offset
        )
        print(f"[INFO] run {run_id}: {len(seqs_run)} sequences.")
        for (paths, sonar, y) in seqs_run:
            all_seqs_with_runs.append((run_id, paths, sonar, y))

    if len(all_seqs_with_runs) < 50:
        raise RuntimeError(f"Not enough sequences ({len(all_seqs_with_runs)}). "
                           f"Drive more or lower --T / increase --max-gap.")

    val_run_names = args.val_runs if args.val_runs else None

    train_loader, val_loader, counts = make_dataloaders(
        all_seqs_with_runs,
        img_size=args.img_size,
        batch=args.batch,
        seed=args.seed,
        flip_prob=args.flip_prob,
        num_workers=args.num_workers,
        device=device,
        val_run_names=val_run_names,
    )

    model = MariFlowNet(img_size=args.img_size, T=args.T,
                        freeze_backbone=args.freeze_backbone).to(device)

    cw_np = effective_weights(counts)
    class_weights = torch.tensor(cw_np, dtype=torch.float32, device=device)
    print(f"[INFO] class weights: {class_weights.tolist()}")

    try:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=0.05,
        ).to(device)
    except TypeError:
        criterion = nn.CrossEntropyLoss(weight=class_weights).to(device)
        print("[WARN] PyTorch version has no label_smoothing; using plain CE.")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    out_dir = ROOT / "checkpoints" / "pytorch"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path  = out_dir / "best.pt"
    final_path = out_dir / "model_final.pt"

    best_metric = 0.0
    best_epoch   = 0
    patience     = 6
    no_improve   = 0

    print("[INFO] Training temporal policy (PyTorch)…")
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, criterion,
                        optimizer, device, scaler, use_amp, epoch)
        _, val_acc, cm = eval_one_epoch(model, val_loader, criterion,
                                        device, use_amp, epoch)

        per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
        bal_acc = float(per_class_acc.mean())
        print(f"[VAL]   balanced acc (macro) = {bal_acc:.4f}")

        metric = bal_acc
        if metric > best_metric:
            best_metric = metric
            best_epoch  = epoch
            no_improve  = 0
            torch.save(model.state_dict(), best_path)
            print(f"[INFO] New best model at epoch {epoch} "
                  f"(balanced acc {best_metric:.4f}) → {best_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[INFO] Early stopping after {epoch} epochs "
                      f"(best balanced acc {best_metric:.4f} at epoch {best_epoch})")
                break

    torch.save(model.state_dict(), final_path)

    meta = {
        "labelmap": {"forward": 0, "left": 1, "right": 2},
        "image_size": [args.img_size, args.img_size],
        "T": int(args.T),
        "backbone": "torchvision.mobilenet_v3_small",
        "note": "PyTorch MariFlow temporal policy (legacy single-CSV, run-split by time gap)",
    }
    (out_dir / "labelmap.json").write_text(json.dumps(meta["labelmap"]))
    (out_dir / "normalization.json").write_text(json.dumps(meta))

    print(f"[DONE] best model:  {best_path}")
    print(f"[DONE] final model: {final_path}")


if __name__ == "__main__":
    main()
