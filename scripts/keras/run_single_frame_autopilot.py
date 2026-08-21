"""Run the single-frame policy through the simulator control adapter."""

import os, sys, time, json, csv, argparse, ctypes
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import tensorflow as tf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
try:
    from robot_api import Robot
except ImportError:
    Robot = None

TELEOP_DIR = REPO / "data" / "teleop"
ASSIST_LOG = TELEOP_DIR / "labels_cam128_final2.csv"
ASSIST_IMG = TELEOP_DIR / "data_cam128_final2"
RUN_DIR = REPO / "runtime"

# Default; will auto-load from normalization.json if present
IMG_SIZE = 128
R_MAX    = 3.0
FORWARD, LEFT, RIGHT = 0, 1, 2

# Windows low-latency keys
try:
    _user32 = ctypes.WinDLL('user32', use_last_error=True)
    def _key_down(vk): return (_user32.GetAsyncKeyState(vk) & 0x8000) != 0
    VK = type('VK', (), dict(W=0x57, A=0x41, D=0x44, SPACE=0x20, ESC=0x1B))
    WINDOWS = True
except Exception:
    WINDOWS = False


class KF1D:
    def __init__(self, z0, P0=0.02**2, Q=1e-4, R=0.015**2):
        self.z = float(z0)
        self.P = float(P0)
        self.Q = float(Q)
        self.R = float(R)

    def step(self, z_meas):
        z_pred, P_pred = self.z, self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.z = z_pred + K * (z_meas - z_pred)
        self.P = (1 - K) * P_pred
        return self.z


def ensure_dirs():
    for d in ("forward", "left", "right"):
        (ASSIST_IMG/d).mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)


def crop_and_resize(rgb):
    """Strip top black band (if present), then if still rectangular apply bottom-70% crop, then resize."""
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

    return cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def normalize_image(img):
    return tf.keras.applications.mobilenet_v3.preprocess_input(img.astype(np.float32))


def in_aabb(x, y, aabb):
    if aabb is None:
        return False
    x0, y0, x1, y1 = aabb
    lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
    lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
    return (lo_x <= x <= hi_x) and (lo_y <= y <= hi_y)


def load_place_dataset(csv_path):
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cols = {c.lower(): c for c in df.columns}
    if not {"x", "y", "action"}.issubset(cols.keys()):
        return None
    act_map = {"forward": 0, "left": 1, "right": 2}
    acts = [str(a).lower() for a in df[cols["action"]].tolist()]
    mask = [a in act_map for a in acts]
    xs = df[cols["x"]].to_numpy(dtype=float)[mask]
    ys = df[cols["y"]].to_numpy(dtype=float)[mask]
    Y = np.array([act_map[a] for a in np.array(acts)[mask]], dtype=np.int32)
    XY = np.stack([xs, ys], axis=1)
    if len(Y) == 0:
        return None
    return XY, Y


def place_prior(xy, XY, Y, k=50, sigma=0.25):
    if XY is None or len(XY) == 0:
        return np.array([1/3, 1/3, 1/3], dtype=np.float32)
    d2 = np.sum((XY - xy[None, :])**2, axis=1)
    k = min(k, len(d2))
    idx = np.argpartition(d2, k-1)[:k]
    w = np.exp(-d2[idx] / (2*sigma*sigma))
    counts = np.bincount(Y[idx], weights=w, minlength=3).astype(np.float64)
    s = counts.sum()
    if s <= 1e-8:
        return np.array([1/3, 1/3, 1/3], dtype=np.float32)
    return (counts / s).astype(np.float32)


def infer_goal_aabb(path_or_default, tail=0.30, radius=0.20, margin=0.10):
    p = Path(path_or_default)
    if not p.exists():
        for q in [TELEOP_DIR / "labels_cam128_final2.csv", TELEOP_DIR / "labels.csv"]:
            if q.exists():
                p = q
                break
    if not p.exists():
        print(f"[WARN] auto-goal: cannot find {path_or_default} (or fallbacks).")
        return None
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        df = pd.read_csv(p, sep="\t")
    cols = {c.lower(): c for c in df.columns}
    if not {"x", "y"}.issubset(cols.keys()):
        print(f"[WARN] auto-goal: file has no x,y columns: {p}")
        return None
    xs = df[cols["x"]].to_numpy(dtype=float)
    ys = df[cols["y"]].to_numpy(dtype=float)
    n = len(xs)
    if n < 50:
        print("[WARN] auto-goal: too few rows to infer goal.")
        return None
    s = int(max(1, (1.0 - tail) * n))
    xs, ys = xs[s:], ys[s:]
    bins = 30
    H, xedges, yedges = np.histogram2d(xs, ys, bins=bins)
    idx = np.unravel_index(np.argmax(H), H.shape)
    x_center = (xedges[idx[0]] + xedges[idx[0]+1]) * 0.5
    y_center = (yedges[idx[1]] + yedges[idx[1]+1]) * 0.5
    d2 = (xs - x_center)**2 + (ys - y_center)**2
    sel = d2 <= (radius*radius)
    if not np.any(sel):
        x0, x1 = xedges[idx[0]], xedges[idx[0]+1]
        y0, y1 = yedges[idx[1]], yedges[idx[1]+1]
    else:
        x0, x1 = np.min(xs[sel]), np.max(xs[sel])
        y0, y1 = np.min(ys[sel]), np.max(ys[sel])
    x0 -= margin; x1 += margin; y0 -= margin; y1 += margin
    print(f"[INFO] auto-goal AABB inferred: [{x0:.2f}, {y0:.2f}, {x1:.2f}, {y1:.2f}] from {p.name}")
    return (float(x0), float(y0), float(x1), float(y1))


# Occupancy-map-based goal inference.
def load_occupancy_map(path, res=None, origin=None):
    """
    Returns (grid_float_0to1, res_m_per_cell, (ox, oy)).
    grid[y,x] ~ 0 free ... 1 occupied. If .npz, expects 'grid' (or first array),
    'res' (scalar), and 'origin' ([ox, oy]). If image, needs res & origin args.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".npz":
        data = np.load(p)
        arr_name = "grid" if "grid" in data.files else data.files[0]
        grid = data[arr_name].astype(np.float32)
        if grid.max() > 1.0:
            grid = grid / 255.0
        res_out = float(data["res"]) if "res" in data.files else (res if res is not None else 0.02)
        if "origin" in data.files:
            o = data["origin"].tolist()
            origin_out = (float(o[0]), float(o[1]))
        else:
            origin_out = (float(origin[0]), float(origin[1])) if origin is not None else (0.0, 0.0)
    else:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        grid = (img.astype(np.float32) / 255.0)  # 0 free..1 occupied (assumes white free)
        res_out = res if res is not None else 0.02
        origin_out = (float(origin[0]), float(origin[1])) if origin is not None else (0.0, 0.0)
    return grid, float(res_out), (float(origin_out[0]), float(origin_out[1]))


def infer_goal_aabb_from_map(map_path, traj_csv, tail=0.30, margin=0.10, res=None, origin=None):
    """
    Use the last `tail` fraction of (x,y) from a CSV and snap the goal box to free cells in the occupancy map.
    Falls back to infer_goal_aabb() if anything looks wrong.
    """
    try:
        grid, r, (ox, oy) = load_occupancy_map(map_path, res=res, origin=origin)
        H, W = grid.shape[:2]
        free = grid < 0.5  # treat <0.5 as free
        # Load last tail% positions
        p = Path(traj_csv)
        df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_csv(p, sep="\t")
        cols = {c.lower(): c for c in df.columns}
        if not {"x", "y"}.issubset(cols):
            raise ValueError("CSV has no x,y")
        xs = df[cols["x"]].to_numpy(dtype=float)
        ys = df[cols["y"]].to_numpy(dtype=float)
        n = len(xs)
        s = int(max(1, (1.0 - tail) * n))
        xs, ys = xs[s:], ys[s:]
        # World -> grid index
        ix = np.floor((xs - ox) / r).astype(int)
        iy = np.floor((ys - oy) / r).astype(int)
        valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ix, iy = ix[valid], iy[valid]
        if len(ix) == 0:
            raise ValueError("No valid indices on map")
        keep = free[iy, ix]
        ix, iy = ix[keep], iy[keep]
        if len(ix) == 0:
            raise ValueError("No free-cell positions in tail")
        # Bounding box in grid -> world
        x0 = ox + (ix.min()) * r
        x1 = ox + (ix.max() + 1) * r
        y0 = oy + (iy.min()) * r
        y1 = oy + (iy.max() + 1) * r
        x0 -= margin; x1 += margin; y0 -= margin; y1 += margin
        print(f"[INFO] goal-from-map AABB: [{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}] using {Path(map_path).name}")
        return (float(x0), float(y0), float(x1), float(y1))
    except Exception as e:
        print(f"[WARN] goal-from-map failed ({e}); falling back to auto-goal.")
        return None

# ---------------------------------------------------
# Load a goal captured by the teleoperation tool when available.
def load_goal_aabb_from_goal_pose(json_path: str, margin: float = 0.20):
    p = Path(json_path)
    if not p.exists():
        return None
    try:
        j = json.load(open(p, "r"))
        if "pose_gt" in j and all(k in j["pose_gt"] for k in ("x", "y")):
            gx, gy = float(j["pose_gt"]["x"]), float(j["pose_gt"]["y"])
        elif "odom" in j and all(k in j["odom"] for k in ("x", "y")):
            gx, gy = float(j["odom"]["x"]), float(j["odom"]["y"])
        else:
            return None
        return (gx - margin, gy - margin, gx + margin, gy + margin)
    except Exception:
        return None


def parse_args():
    ap = argparse.ArgumentParser("Autopilot + place-prior + goal stop (+ assisted)")
    ap.add_argument("--model", default=str(REPO / "checkpoints" / "keras" / "best.keras"))
    ap.add_argument("--labelmap", default=str(REPO / "checkpoints" / "keras" / "labelmap.json"))
    ap.add_argument("--hz", type=float, default=12.0)
    ap.add_argument("--v",  type=float, default=2.0)
    ap.add_argument("--assist", action="store_true", help="Enable assisted override (W/A/D).")
    ap.add_argument("--record", action="store_true", help="Record assisted corrections into teleop dataset.")
    ap.add_argument("--record-only-left-right", action="store_true", help="If set, ignore W-only records.")
    ap.add_argument("--show", action="store_true")
    # Place-prior
    ap.add_argument("--place-prior", action="store_true", help="Blend kNN place prior from teleop/labels.csv.")
    ap.add_argument("--prior-k", type=int, default=75)
    ap.add_argument("--prior-alpha", type=float, default=0.35)
    ap.add_argument("--prior-sigma", type=float, default=0.25)
    ap.add_argument("--dataset-csv", default=str(ASSIST_LOG))
    # Turn smoothing/gates
    ap.add_argument("--ema-tau", type=float, default=0.65, help="EMA weight (0..1). Higher=more smoothing.")
    ap.add_argument("--hyst-delta", type=float, default=0.15, help="Hysteresis margin.")
    ap.add_argument("--turn-margin", type=float, default=0.07, help="Require max(L,R) > FWD + margin to allow turn.")
    ap.add_argument("--min-front-for-turn", type=float, default=1.2, help="If front open more than this, add +0.03 margin to turn.")
    # Anti-chatter controls are disabled by default.
    ap.add_argument("--deadband", type=float, default=0.0,
                    help="If |p_r-p_l| < deadband and p_fwd>fwd_gate (and front open), force Forward. 0 disables.")
    ap.add_argument("--fwd-gate", type=float, default=0.55,
                    help="Minimum p_forward to apply deadband.")
    ap.add_argument("--min-hold", type=int, default=0,
                    help="Min frames to keep current action before allowing change (debounce). 0 disables.")
    ap.add_argument("--turn-commit", type=int, default=0,
                    help="After picking L/R, hold it this many frames before allowing Forward. 0 disables.")
    ap.add_argument("--blend-steer", action="store_true",
                    help="Blend tiny steering on straights using (pR-pL) instead of flipping actions.")
    ap.add_argument("--steer-gain", type=float, default=0.8,
                    help="Gain for blended steering (only if --blend-steer).")
    ap.add_argument("--turn-slow", type=float, default=0.60,
                    help="Slow-wheel scale during discrete turns (LEFT/RIGHT).")
    ap.add_argument("--min-wheel-scale", type=float, default=0.35,
                    help="Clamp for blended wheel speeds so a wheel never stalls.")
    # Goal stop (explicit / auto / map)
    ap.add_argument("--goal-aabb", nargs=4, type=float, default=None, metavar=('X0', 'Y0', 'X1', 'Y1'),
                    help="Stop when inside this axis-aligned box (world meters).")
    ap.add_argument("--auto-goal", action="store_true", help="Infer finish AABB from a CSV/TSV with x,y (last tail%).")
    ap.add_argument("--auto-goal-from", type=str, default=str(ASSIST_LOG))
    ap.add_argument("--auto-goal-tail", type=float, default=0.30)
    ap.add_argument("--auto-goal-radius", type=float, default=0.20)
    ap.add_argument("--auto-goal-margin", type=float, default=0.10)
    # Open-space stop (DISABLED by default for maze use)
    ap.add_argument("--open-stop", action="store_true",
                    help="Enable open-space stop (by default OFF; maze users should leave it off).")
    ap.add_argument("--open-thresh", type=float, default=0.95, help="Normalized range threshold if --open-stop.")
    ap.add_argument("--open-steps", type=int, default=60, help="Consecutive frames to consider open if --open-stop.")
    # Conn
    ap.add_argument("--addr", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=23000)
    # Map-based goal inputs
    ap.add_argument("--goal-from-map", type=str, default="",
                    help="Path to occupancy map (.npz with grid/res/origin or .png/.jpg + --map-res/origin).")
    ap.add_argument("--map-res", type=float, default=None, help="Meters per cell if map is an image.")
    ap.add_argument("--map-origin-x", type=float, default=None, help="World X of grid[0,0] (if image).")
    ap.add_argument("--map-origin-y", type=float, default=None, help="World Y of grid[0,0] (if image).")
    # Teleoperation goal JSON and arming/debounce controls.
    ap.add_argument("--goal-from-json", type=str, default=str(TELEOP_DIR/"goal_pose.json"),
                    help="Path to teleop goal_pose.json (pressed 'G'); if present, used with highest priority.")
    ap.add_argument("--goal-json-margin", type=float, default=0.20,
                    help="Half-size (m) of square AABB around the 'G' goal center.")
    ap.add_argument("--goal-debounce", type=int, default=8,
                    help="Consecutive frames inside goal before stopping.")
    ap.add_argument("--goal-arm-steps", type=int, default=0,
                    help="Min steps after start before goal may trigger (0 disables).")
    ap.add_argument("--goal-min-seconds", type=float, default=0.0,
                    help="Min seconds after start before goal may trigger (0 disables).")
    ap.add_argument("--goal-min-dist", type=float, default=0.0,
                    help="Min distance (m) from start before goal may trigger (0 disables).")
    return ap.parse_args()


def main():
    args = parse_args()
    if Robot is None:
        raise RuntimeError(
            "robot_api.py is required for simulator control; place the adapter at the repository root."
        )
    global IMG_SIZE  # ensure declared before any use

    # load model
    model = tf.keras.models.load_model(args.model)
    labelmap = json.load(open(args.labelmap, "r"))
    inv = {v: k for k, v in labelmap.items()}

    # Load the image size recorded beside the checkpoint.
    try:
        norm_path = Path(args.model).with_name("normalization.json")
        if norm_path.exists():
            norm = json.load(open(norm_path, "r"))
            imsz = int(norm.get("image_size", [96, 96])[0])
            IMG_SIZE = imsz
            print(f"[INFO] Using image size {IMG_SIZE} from normalization.json")
    except Exception as e:
        print(f"[WARN] Could not load normalization.json: {e}")

    # Decide goal box: prefer G-JSON, then map, then auto
    goal_aabb = None

    # 1) From teleop 'G' JSON (highest priority if file exists)
    if args.goal_from_json:
        aabb_json = load_goal_aabb_from_goal_pose(args.goal_from_json, args.goal_json_margin)
        if aabb_json is not None:
            goal_aabb = aabb_json
            print(f"[INFO] Goal AABB from goal_pose.json: {goal_aabb}")

    # 2) Map-based goal (if still None)
    if (goal_aabb is None) and args.goal_from_map:
        origin_tuple = (args.map_origin_x, args.map_origin_y) if (args.map_origin_x is not None and args.map_origin_y is not None) else None
        goal_aabb = infer_goal_aabb_from_map(
            args.goal_from_map,
            args.auto_goal_from,
            tail=args.auto_goal_tail,
            margin=args.auto_goal_margin,
            res=args.map_res,
            origin=origin_tuple
        )

    # 3) CSV-only fallback
    if (goal_aabb is None) and args.auto_goal:
        goal_aabb = infer_goal_aabb(args.auto_goal_from, tail=args.auto_goal_tail,
                                    radius=args.auto_goal_radius, margin=args.auto_goal_margin)

    if goal_aabb is not None:
        args.goal_aabb = goal_aabb

    # robot & dirs
    bot = Robot(addr=args.addr, port=args.port)
    bot.connect()
    bot.resolve_handles()
    ensure_dirs()

    # place-prior
    prior_XY, prior_Y = (None, None)
    if args.place_prior:
        ds = load_place_dataset(args.dataset_csv)
        if ds is not None:
            prior_XY, prior_Y = ds
            print(f"[INFO] Place-prior loaded: {len(prior_Y)} samples from {args.dataset_csv}")
        else:
            print("[WARN] Place-prior requested but dataset not usable; continuing without.")

    # assisted logging
    need_header = (not ASSIST_LOG.exists()) or (ASSIST_LOG.stat().st_size == 0)
    flog = open(ASSIST_LOG, "a", newline="")
    wlog = csv.writer(flog)
    if need_header:
        wlog.writerow(['t','relpath','action','vl','vr','x','y','theta',
                       'r_front_raw','r_front_kf','r_fl_raw','r_fl_kf',
                       'r_fr_raw','r_fr_kf','r_left_raw','r_left_kf','r_right_raw','r_right_kf',
                       'pred_forward','pred_left','pred_right','source'])

    # run logger
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_path = RUN_DIR / f"run_{int(time.time())}.tsv"
    frun = open(run_path, "w", newline="")
    wrun = csv.writer(frun, delimiter='\t')
    wrun.writerow(["t","x","y","theta","p_fwd","p_left","p_right","act","vl","vr",
                   "front","fl","fr","left","right","safe","dead_end","open_ctr","stuck"])

    # filters & smoothing
    init_ranges = bot.read_ranges(max_range=R_MAX)
    kfs = [KF1D(r if np.isfinite(r) else R_MAX) for r in init_ranges]
    ema_logits = None
    last_action = FORWARD

    # State for anti-chatter controls.
    action_hold = 0
    turn_commit_ctr = 0

    # stop heuristics
    DEADEND_FRONT = 0.18
    STUCK_WIN  = 18
    STUCK_DIST = 0.02
    open_counter, goal_counter = 0, 0
    XY_hist = []

    # Goal-arming state; zero-valued controls disable arming delays.
    t_start = time.time()
    x0_start, y0_start, _ = bot.get_pose()
    step_count = 0
    goal_armed = False  # for HUD

    if args.show:
        cv2.namedWindow('autopilot', cv2.WINDOW_NORMAL)

    dt = 1.0 / max(1.0, args.hz)
    next_t = time.perf_counter()

    try:
        while True:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(next_t - now)
            next_t += dt

            rgb = bot.read_camera_rgb()
            d_raw = bot.read_ranges(max_range=R_MAX)
            x, y, th = bot.get_pose()

            img = crop_and_resize(rgb)
            inp_img = normalize_image(img)[None, ...]
            d_n = [1.0 if not np.isfinite(v) else min(v/R_MAX, 1.0) for v in d_raw]
            inp_snr = np.array(d_n, np.float32)[None, :]

            p = model.predict([inp_img, inp_snr], verbose=0)[0]
            logits = np.log(np.clip(p, 1e-9, 1.0))
            if ema_logits is None:
                ema_logits = logits
            else:
                ema_logits = args.ema_tau*ema_logits + (1-args.ema_tau)*logits
            p_ema = np.exp(ema_logits)
            p_ema /= p_ema.sum()

            # place-prior blend
            if (prior_XY is not None) and (prior_Y is not None):
                prior = place_prior(np.array([x, y], dtype=np.float32), prior_XY, prior_Y,
                                    k=args.prior_k, sigma=args.prior_sigma)
                alpha = np.clip(args.prior_alpha, 0.0, 1.0)
                p_ema = (p_ema**(1.0-alpha)) * ((prior + 1e-6)**alpha)
                p_ema /= p_ema.sum()

            # turn gate
            p_f, p_l, p_r = p_ema[0], p_ema[1], p_ema[2]
            margin = args.turn_margin
            front_open = np.isfinite(d_raw[0]) and (d_raw[0] > args.min_front_for_turn)
            if front_open:
                margin += 0.03   # require stronger evidence to turn if corridor is very open
            want_turn = max(p_l, p_r) > (p_f + margin)
            best = int(np.argmax(p_ema))

            # Apply deadband, turn commitment, and action debounce.
            cand = FORWARD if not want_turn else (best if p_ema[best] > p_ema[last_action] + args.hyst_delta else last_action)

            # deadband: force forward when L/R nearly tied and forward confident in open corridor
            if args.deadband > 0.0:
                steer = abs(p_r - p_l)
                if (steer < args.deadband) and (p_f > args.fwd_gate) and front_open:
                    cand = FORWARD

            # commit: if we just turned, hold L/R for a few frames before allowing forward
            if (args.turn_commit > 0) and (last_action in (LEFT, RIGHT)):
                turn_commit_ctr += 1
                if (turn_commit_ctr < args.turn_commit) and (cand == FORWARD):
                    cand = last_action
            else:
                turn_commit_ctr = 0

            # debounce: require min-hold frames before accepting a change
            if cand == last_action:
                action_hold += 1
                action = cand
            else:
                if action_hold < max(0, args.min_hold):
                    action = last_action
                    action_hold += 1
                else:
                    action = cand
                    action_hold = 0
                    turn_commit_ctr = 0

            # Safety + simple speed
            safe_mode = (np.isfinite(d_raw[0]) and d_raw[0] < 0.25) or (np.max(p_ema) < 0.5)
            v_cmd = args.v * (0.5 if safe_mode else 1.0)

            # dead-end detection
            dead_end = np.isfinite(d_raw[0]) and d_raw[0] < DEADEND_FRONT and not (d_n[3] > 0.9 and d_n[4] > 0.9)

            # optional open-space stop (disabled unless --open-stop)
            if args.open_stop:
                open_now = (d_n[0] > args.open_thresh and
                            d_n[3] > args.open_thresh*0.95 and
                            d_n[4] > args.open_thresh*0.95)
                open_counter = open_counter + 1 if open_now else 0
            else:
                open_counter = 0

            # stuck detection
            XY_hist.append((x, y))
            if len(XY_hist) > STUCK_WIN:
                XY_hist.pop(0)
            stuck = False
            if len(XY_hist) == STUCK_WIN:
                dx = XY_hist[-1][0] - XY_hist[0][0]
                dy = XY_hist[-1][1] - XY_hist[0][1]
                stuck = (dx*dx + dy*dy) < (STUCK_DIST*STUCK_DIST)

            # Apply goal arming and debounce.
            step_count += 1
            dist_from_start = ((x - x0_start)**2 + (y - y0_start)**2) ** 0.5
            need_arm = (args.goal_arm_steps > 0) or (args.goal_min_seconds > 0.0) or (args.goal_min_dist > 0.0)
            goal_armed = (not need_arm) or (
                (step_count >= args.goal_arm_steps) and
                ((time.time() - t_start) >= args.goal_min_seconds) and
                (dist_from_start >= args.goal_min_dist)
            )

            if args.goal_aabb and in_aabb(x, y, args.goal_aabb) and goal_armed:
                goal_counter += 1
            else:
                goal_counter = 0

            # should we stop?
            should_stop = (
                dead_end or stuck or
                (args.goal_aabb is not None and goal_armed and goal_counter >= int(args.goal_debounce)) or
                (args.open_stop and open_counter >= args.open_steps)
            )

            # --- Wheel commands ---
            if args.blend_steer and not want_turn:
                # blended straightening on straights
                steer = np.clip(args.steer_gain * (p_r - p_l), -1.0, 1.0)
                vl = v_cmd * max(args.min_wheel_scale, 1.0 - steer)
                vr = v_cmd * max(args.min_wheel_scale, 1.0 + steer)
            else:
                # discrete turns; tighten when front is close
                slow = args.turn_slow
                if action in (LEFT, RIGHT) and np.isfinite(d_raw[0]):
                    clos = max(0.0, 1.0 - min(d_raw[0]/R_MAX, 1.0))  # closer wall -> stronger turn
                    slow = max(args.turn_slow - 0.25*clos, 0.40)
                if action == FORWARD:
                    vl, vr = v_cmd, v_cmd
                elif action == LEFT:
                    vl, vr = slow*v_cmd, v_cmd
                else:
                    vl, vr = v_cmd, slow*v_cmd

            # Assisted override
            human = False
            pressed = {"w": False, "a": False, "d": False}
            if args.assist:
                if WINDOWS:
                    if _key_down(VK.ESC): break
                    if _key_down(VK.SPACE):
                        vl, vr = 0.0, 0.0
                    else:
                        pressed["w"] = _key_down(VK.W)
                        pressed["a"] = _key_down(VK.A)
                        pressed["d"] = _key_down(VK.D)
                else:
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27: break
                    elif k == ord(' '):
                        vl, vr = 0.0, 0.0
                    elif k == ord('w'):
                        pressed["w"] = True
                    elif k == ord('a'):
                        pressed["a"] = True
                    elif k == ord('d'):
                        pressed["d"] = True

                if pressed["w"] and pressed["a"]:
                    human = True; action, vl, vr = LEFT, 0.6*args.v, args.v
                elif pressed["w"] and pressed["d"]:
                    human = True; action, vl, vr = RIGHT, args.v, 0.6*args.v
                elif pressed["w"]:
                    human = True; action, vl, vr = FORWARD, args.v, args.v
                elif pressed["a"]:
                    human = True; action, vl, vr = LEFT, -0.6*args.v, +0.6*args.v
                elif pressed["d"]:
                    human = True; action, vl, vr = RIGHT, +0.6*args.v, -0.6*args.v

            if should_stop:
                vl, vr = 0.0, 0.0
            bot.set_wheel_speeds(vl, vr)
            last_action = action

            # Assisted corrections → dataset
            if args.record and args.assist and human and (vl != 0.0 or vr != 0.0):
                tnow = time.time()
                kf_vals = [kf.step(r if np.isfinite(r) else R_MAX) for kf, r in zip([*kfs], d_raw)]
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cls = inv[action]
                # skip W-only if requested
                if not (args.record_only_left_right and cls == "forward"):
                    name = f"{int(tnow*1000)}.jpg"
                    rel = Path(cls)/name
                    (ASSIST_IMG/rel.parent).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(ASSIST_IMG/rel), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    raw = (d_raw + [np.nan]*5)[:5]
                    kfd = (kf_vals+[np.nan]*5)[:5]
                    row = [tnow, str(rel), cls, vl, vr, x, y, th,
                           raw[0],kfd[0], raw[1],kfd[1], raw[2],kfd[2], raw[3],kfd[3], raw[4],kfd[4],
                           float(p_ema[FORWARD]), float(p_ema[LEFT]), float(p_ema[RIGHT]), "assist"]
                    wlog.writerow(row); flog.flush()

            # Run log
            wrun.writerow([time.time(), x, y, th,
                           float(p_ema[FORWARD]), float(p_ema[LEFT]), float(p_ema[RIGHT]),
                           inv[action], vl, vr,
                           *[float(v) if np.isfinite(v) else np.inf for v in d_raw],
                           int(safe_mode), int(dead_end), int(open_counter), int(stuck)])
            frun.flush()

            # HUD
            if args.show:
                disp = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(disp, f"mode:{'ASSIST' if args.assist else 'AUTO'} {'REC' if args.record else ''}",
                            (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 1, cv2.LINE_AA)
                cv2.putText(disp, f"p=[F:{p_ema[0]:.2f} L:{p_ema[1]:.2f} R:{p_ema[2]:.2f}] act:{inv[action]}",
                            (10,44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
                if args.goal_aabb:
                    status = "GOAL ARMED" if goal_armed else "GOAL PENDING"
                    cv2.putText(disp, status + f" ({goal_counter}/{args.goal_debounce})",
                                (10,66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1, cv2.LINE_AA)
                    if goal_armed and (goal_counter >= int(args.goal_debounce)):
                        cv2.putText(disp, "GOAL REACHED ✓",
                                    (10,88), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0,255,0), 2, cv2.LINE_AA)
                cv2.imshow('autopilot', disp)
                cv2.waitKey(1)

            if should_stop:
                if args.goal_aabb and goal_armed and goal_counter >= int(args.goal_debounce):
                    reason = "goal"
                elif dead_end:
                    reason = "dead_end"
                elif stuck:
                    reason = "stuck"
                elif args.open_stop and open_counter >= args.open_steps:
                    reason = "open_goal"
                else:
                    reason = "stop"
                print("Stopping:", reason)
                break

    except KeyboardInterrupt:
        pass
    finally:
        try:
            bot.set_wheel_speeds(0.0, 0.0)
            bot.stop()
        except Exception:
            pass
        try:
            flog.close()
            frun.close()
        except Exception:
            pass
        if args.show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    main()
