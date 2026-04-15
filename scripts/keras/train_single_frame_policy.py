# training/train_supervised_from_teleop.py
# Supervised trainer (image + sonar) with robust paths, class balancing,
# checkpoints, graceful KeyboardInterrupt save, deeper fine-tune controls,
# and augmentation-before-preprocess + stratified validation split.
#
# Updated:
# - Looks for new teleop outputs: labels_cam128.csv and preview_full variant
# - Smarter images-root default: also considers data_cam128 alongside data
# Existing behaviours preserved.

import os, json, argparse, csv  # FIX: add csv for tolerant row parsing
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import mixed_precision  # <- NEW: AMP import

ROOT = Path(__file__).resolve().parents[1]

CSV_PREFERRED = [
    ROOT/"labels_cam128_preview_full.csv",
    ROOT/"labels_cam128.csv",
    ROOT/"labels_preview_full.csv",
    ROOT/"labels.csv",
    ROOT/"teleop"/"labels_cam128_preview_full.csv",
    ROOT/"teleop"/"labels_cam128.csv",
    ROOT/"teleop"/"labels.csv",
]

ACTION_CANON = ["forward","left","right"]
ACTION_SYNONYMS = {
    "f":"forward","0":"forward","straight":"forward","ahead":"forward",
    "l":"left","1":"left","r":"right","2":"right"
}

IMG_COL_CAND = ["relpath","image","img","img_path","image_path","path","filepath","file","filename","file_path"]
ACT_COL_CAND = ["action","label","class","cmd","direction","move","steer","y"]
SONAR_GROUPS = [
    ["r_front_kf","r_fl_kf","r_fr_kf","r_left_kf","r_right_kf"],    # preferred
    ["r_front_raw","r_fl_raw","r_fr_raw","r_left_raw","r_right_raw"]
]

def parse_args():
    ap = argparse.ArgumentParser("Supervised trainer (balanced)")
    ap.add_argument("--csv", type=str, default="")
    ap.add_argument("--images-root", type=str, default=None,
                    help="Root containing class folders (e.g., .../teleop/data_cam128). If omitted, uses a sensible default.")
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--finetune-epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=160)   # RTX 4060 handles this at 96x96; drop at 128 if needed
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--sonar-max", type=float, default=3.0)
    ap.add_argument("--flip-prob", type=float, default=0.25, help="Label-aware LR flip prob (with sonar swap).")
    ap.add_argument("--balance", choices=["none","simple","effective"], default="effective",
                    help="none=no weights; simple=1/freq; effective=Cui et al.")
    ap.add_argument("--loss", choices=["ce","focal"], default="ce")
    ap.add_argument("--gamma", type=float, default=1.0, help="Focal gamma if --loss=focal")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    # Deeper fine-tune controls
    ap.add_argument("--unfreeze-last", type=int, default=160,
                    help="Unfreeze last N MobileNetV3 layers during fine-tune (try 120–200).")
    ap.add_argument("--ft-lr", type=float, default=1e-5, help="Fine-tune learning rate.")
    ap.add_argument("--train-bn", action="store_true",
                    help="Also train BatchNorm layers during fine-tune (default: keep BN frozen).")
    # NEW: optional mixed precision (disabled by default)
    ap.add_argument("--amp", action="store_true",
                    help="Enable mixed precision (float16 compute on supported NVIDIA GPUs).")
    return ap.parse_args()

def locate_csv(user_csv: str) -> Path:
    if user_csv:
        p = Path(user_csv)
        if not p.exists(): raise FileNotFoundError(p)
        return p
    cands = [p for p in CSV_PREFERRED if p.exists()]
    cands += [p for p in ROOT.glob("*.csv") if p not in cands]
    best,score = None,-1
    import pandas as pd
    for p in cands:
        try:
            # FIX: tolerate mixed-width files while sniffing a few rows
            try:
                df = pd.read_csv(p, nrows=5)
            except Exception:
                df = pd.read_csv(p, nrows=5, engine="python")
        except Exception:
            continue
        cols = set(c.lower() for c in df.columns)
        has_img = any(c in cols for c in IMG_COL_CAND)
        has_act = any(c in cols for c in ACT_COL_CAND)
        has_sonar = any(all(s in cols for s in g) for g in SONAR_GROUPS)
        sc = (3 if has_sonar else 0) + (1 if has_img else 0) + (1 if has_act else 0)
        if sc > score: best,score = p,sc
    if not best: raise FileNotFoundError("No suitable CSV found in project root.")
    return best

def canon(a):
    s = str(a).strip().lower()
    return ACTION_SYNONYMS.get(s, s)

def to_lower_map(cols): return {c.lower(): c for c in cols}

def pick_cols(df):
    low = to_lower_map(df.columns)
    img = next(c for c in IMG_COL_CAND if c in low)
    act = next(c for c in ACT_COL_CAND if c in low)
    sonar = []
    for g in SONAR_GROUPS:
        if all(c in low for c in g):
            sonar = [low[c] for c in g]; break
    return low[img], low[act], sonar

def default_images_root():
    # Prefer new teleop folder names if present
    cands = [
        ROOT / "teleop" / "data_cam128",
        ROOT / "data_cam128",
        ROOT / "teleop" / "data",
        ROOT / "data",
        ROOT,
    ]
    for c in cands:
        if c.exists():
            return c
    return ROOT

def resolve_path(rel_or_abs: str, images_root: Path) -> Path | None:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists(): return p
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
        if t.exists(): return t
    return None

def smart_crop_resize(rgb, out_size: int):
    """Match autopilot's cropping: strip top black band, then bottom-70% only if still rectangular."""
    import cv2, numpy as np
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    row_mean = gray.mean(axis=1)
    thr = max(18.0, 0.20 * float(gray.mean()))
    top_idx = int(np.argmax(row_mean > thr))
    if row_mean[top_idx] <= thr:  # no bright rows found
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

    import cv2 as _cv2
    return _cv2.resize(roi, (out_size, out_size), interpolation=_cv2.INTER_AREA)

def load_rows(csv_path, images_root, sonar_max):
    """
    FIX: Robust reader for mixed 18/21-column CSVs.
    Uses csv.DictReader so rows with *extra* fields (e.g., odom_x, odom_y, odom_theta)
    are simply ignored for the extra keys; required columns by name still resolve.
    """
    rows, missing = [], 0

    # Peek header via pandas (safe even on mixed files thanks to engine='python' fallback)
    try:
        df_head = pd.read_csv(csv_path, nrows=1)
    except Exception:
        df_head = pd.read_csv(csv_path, nrows=1, engine="python")

    img_col, act_col, sonar_cols = pick_cols(df_head)

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # Map lower→actual header names from the DictReader fieldnames
        lowmap = { (c or "").strip().lower(): (c or "").strip() for c in (reader.fieldnames or []) }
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
        print(f"[WARN] Skipped {missing} rows due to missing image files (path resolution).")
    has_sonar = any(rr[2] is not None for rr in rows)
    return rows, has_sonar

def load_image_rgb(path, out_size):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return smart_crop_resize(img, out_size)

def make_tf_dataset(rows, img_size, batch, seed, has_sonar, flip_prob):
    rng = np.random.default_rng(seed)

    # --- Stratified val split (per class, ~20%) ---
    idx_f = [i for i,(_,a,_) in enumerate(rows) if a == "forward"]
    idx_l = [i for i,(_,a,_) in enumerate(rows) if a == "left"]
    idx_r = [i for i,(_,a,_) in enumerate(rows) if a == "right"]
    def pick(split_list, frac=0.2):
        n = max(1, int(frac * len(split_list)))
        if len(split_list) == 0: return set()
        return set(rng.choice(split_list, size=min(n, len(split_list)), replace=False).tolist())
    valset = pick(idx_f) | pick(idx_l) | pick(idx_r)

    def gen(split):
        for i,(p,a,s) in enumerate(rows):
            is_val = (i in valset)
            if (split=="train" and is_val) or (split=="val" and not is_val): 
                continue
            img = load_image_rgb(p, img_size).astype(np.uint8)
            y = ACTION_CANON.index(a)
            sn = np.array(s if (has_sonar and s is not None) else [0,0,0,0,0], np.float32)
            yield (img, sn), y

    sig = ((tf.TensorSpec((img_size,img_size,3), tf.uint8),
            tf.TensorSpec((5,), tf.float32)),
            tf.TensorSpec((), tf.int32))
    AUTOTUNE = tf.data.AUTOTUNE
    ds_tr = tf.data.Dataset.from_generator(lambda: gen("train"), output_signature=sig)
    ds_va = tf.data.Dataset.from_generator(lambda: gen("val"),   output_signature=sig)

    # Augment BEFORE preprocess (key fix)
    aug = keras.Sequential([
        layers.RandomBrightness(0.12),
        layers.RandomContrast(0.12),
        layers.RandomZoom(0.03),
        # For rigid down-facing camera, keep tiny or off:
        # layers.RandomRotation(0.01),
        layers.GaussianNoise(0.01),
    ])

    def map_train(x, y):
        img, sonar = x
        img = tf.cast(img, tf.float32)
        img = aug(img)  # augment in linear space
        img = tf.keras.applications.mobilenet_v3.preprocess_input(img)
        # Label-aware flip; gather along axis=1 (channel axis)
        do_flip = tf.less(tf.random.uniform([]), tf.constant(flip_prob, tf.float32))
        def flipped():
            im = tf.image.flip_left_right(img)
            sn = tf.gather(sonar, [0, 2, 1, 4, 3], axis=1)
            yy = tf.where(tf.equal(y, 1), 2, tf.where(tf.equal(y, 2), 1, y))
            return im, sn, tf.cast(yy, tf.int32)
        def same():
            return img, sonar, y
        img, sonar, y = tf.cond(do_flip, flipped, same)
        return (img, sonar), y

    def map_val(x, y):
        img, sonar = x
        img = tf.cast(img, tf.float32)
        img = tf.keras.applications.mobilenet_v3.preprocess_input(img)
        return (img, sonar), y

    ds_tr = (ds_tr.shuffle(4096, seed=seed)
                 .batch(batch)
                 .map(map_train, num_parallel_calls=AUTOTUNE)
                 .prefetch(AUTOTUNE))
    ds_va = (ds_va.batch(batch)
                 .map(map_val,   num_parallel_calls=AUTOTUNE)
                 .prefetch(AUTOTUNE))

    y_all = [ACTION_CANON.index(a) for _,a,_ in rows]
    counts = np.bincount(y_all, minlength=3)
    print(f"[INFO] class counts: forward={counts[0]} left={counts[1]} right={counts[2]}")
    return ds_tr, ds_va, counts

def class_weight_simple(counts):
    total = counts.sum(); k = len(counts)
    return {i: float(total/(k*max(1,counts[i]))) for i in range(k)}

def class_weight_effective(counts, beta=0.999):
    counts = counts.astype(np.float32)
    eff = 1.0 - np.power(beta, counts)
    w = (1.0 - beta) / np.maximum(eff, 1e-8)
    w = w / np.sum(w) * len(counts)
    return {i: float(w[i]) for i in range(len(counts))}

def build_model(img_size):
    inp_img = keras.Input((img_size,img_size,3), name="image")
    inp_snr = keras.Input((5,), name="sonar")
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(img_size,img_size,3), include_top=False, weights="imagenet", alpha=0.75
    )
    base.trainable = False
    x = base(inp_img, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Concatenate()([x, inp_snr])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(3, activation="softmax", dtype="float32")(x)  # <- NEW: keep logits/probs in FP32 for AMP
    return keras.Model([inp_img, inp_snr], out), base

class WeightedFocalLoss(keras.losses.Loss):
    def __init__(self, class_weights=None, gamma=1.0, label_smoothing=0.0):
        super().__init__(); self.gamma=gamma; self.eps=1e-7; self.ls=label_smoothing
        self.cw = None
        if class_weights is not None:
            vals = [class_weights.get(i,1.0) for i in range(3)]
            self.cw = tf.constant(vals, tf.float32)
    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y1 = tf.one_hot(y_true, depth=3)
        if self.ls>0: y1 = y1*(1-self.ls) + self.ls/3.0
        p = tf.clip_by_value(y_pred, self.eps, 1.0-self.eps)
        ce = -tf.reduce_sum(y1*tf.math.log(p), axis=-1)
        pt = tf.reduce_sum(y1*p, axis=-1)
        fl = (1.0-pt)**self.gamma * ce
        if self.cw is not None:
            w = tf.reduce_sum(y1*self.cw, axis=-1)
            fl = fl*w
        return fl

def main():
    a = parse_args()

    # --- Optional mixed precision for speed on Ampere+ GPUs ---
    if a.amp:
        try:
            mixed_precision.set_global_policy("mixed_float16")
            print("[INFO] Mixed precision enabled (policy=mixed_float16).")
        except Exception as e:
            print(f"[WARN] Could not enable mixed precision: {e}")
    # ----------------------------------------------------------

    csv_path = locate_csv(a.csv)
    images_root = Path(a.images_root) if a.images_root else default_images_root()
    print(f"[INFO] Using CSV: {csv_path}")
    print(f"[INFO] images-root: {images_root}")

    rows, has_sonar = load_rows(csv_path, images_root, sonar_max=a.sonar_max)
    if len(rows) < 20:
        raise RuntimeError(f"Too few usable samples after path resolution: {len(rows)}")

    ds_tr, ds_va, counts = make_tf_dataset(rows, a.img_size, a.batch, a.seed, has_sonar, a.flip_prob)

    if a.balance == "none":
        class_weights = None
    elif a.balance == "simple":
        class_weights = class_weight_simple(counts)
    else:
        class_weights = class_weight_effective(counts, beta=0.999)

    model, base = build_model(a.img_size)

    if a.loss == "ce":
        try:
            loss = keras.losses.SparseCategoricalCrossentropy(label_smoothing=a.label_smoothing)
        except TypeError:
            loss = keras.losses.SparseCategoricalCrossentropy()
        cw_for_fit = class_weights
    else:
        loss = WeightedFocalLoss(class_weights=class_weights, gamma=a.gamma, label_smoothing=a.label_smoothing)
        cw_for_fit = None

    out = ROOT/"model"; out.mkdir(parents=True, exist_ok=True)
    ckpt_best = keras.callbacks.ModelCheckpoint(
        filepath=str(out/"best.keras"), monitor="val_accuracy", mode="max",
        save_best_only=True, save_weights_only=False, verbose=1
    )
    cbs = [
        ckpt_best,
        keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.33, min_lr=1e-5),
    ]

    # Train head
    model.compile(optimizer=keras.optimizers.Adam(3e-4), loss=loss, metrics=["accuracy"])
    print("[INFO] Training head...")
    try:
        model.fit(ds_tr, validation_data=ds_va, epochs=a.epochs, class_weight=cw_for_fit, callbacks=cbs)
    except KeyboardInterrupt:
        model.save(str(out/"model_interrupt.keras"))
        print("[INFO] Training interrupted. Saved current model to model/model_interrupt.keras")
        return

    model.save(str(out/"model_head.h5"))

    # Fine-tune (deeper control)
    print("[INFO] Fine-tuning top layers...")
    try:
        base.trainable = True
        if hasattr(base, "layers"):
            n = len(base.layers)
            k = max(0, min(a.unfreeze_last, n))
            for lyr in base.layers[:n-k]:
                lyr.trainable = False
            # keep BatchNorm frozen unless explicitly requested
            if not a.train_bn and k > 0:
                for lyr in base.layers[n-k:]:
                    if isinstance(lyr, tf.keras.layers.BatchNormalization):
                        lyr.trainable = False
            print(f"[INFO] Unfreezing last {k}/{n} layers | train_bn={bool(a.train_bn)}")

        model.compile(optimizer=keras.optimizers.Adam(a.ft_lr), loss=loss, metrics=["accuracy"])
        try:
            model.fit(
                ds_tr,
                validation_data=ds_va,
                epochs=a.finetune_epochs,
                class_weight=(cw_for_fit if a.loss == "ce" else None),
                callbacks=[ckpt_best],
            )
        except KeyboardInterrupt:
            model.save(str(out/"model_interrupt.keras"))
            print("[INFO] Fine-tune interrupted. Saved current model to model/model_interrupt.keras")
            return
    except Exception as e:
        print(f"[WARN] Fine-tune skipped: {e}")

    model.save(str(out/"model.h5"))
    (out/"labelmap.json").write_text(json.dumps({"forward":0,"left":1,"right":2}))
    (out/"normalization.json").write_text(json.dumps({"type":"mobilenet_v3","image_size":[a.img_size,a.img_size]}))
    print("[DONE] -> model/model.h5 (best checkpoint also at model/best.keras)")

if __name__ == "__main__":
    main()


