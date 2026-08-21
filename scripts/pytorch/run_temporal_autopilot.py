"""Run the temporal policy through the simulator control adapter."""

import os, sys, time, json, csv, argparse, ctypes
from pathlib import Path

import numpy as np
import cv2
import pandas as pd
import torch
from torch import nn
from torchvision import models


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


IMG_SIZE = 128
T_SEQ = 8
R_MAX = 3.0
FORWARD, LEFT, RIGHT = 0, 1, 2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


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
        (ASSIST_IMG / d).mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)


def crop_and_resize(rgb):
    """Canonical crop used by training & teleop blur-check."""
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


def normalize_image_torch(rgb_crop):
    """
    rgb_crop: HxWx3 uint8 RGB (already cropped & resized)
    returns: torch.Tensor [3,H,W] float32 normalized with ImageNet mean/std
    """
    img = rgb_crop.astype(np.float32) / 255.0 
    img_chw = np.transpose(img, (2, 0, 1))     
    tensor = torch.from_numpy(img_chw).float()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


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
    d2 = np.sum((XY - xy[None, :]) ** 2, axis=1)
    k = min(k, len(d2))
    idx = np.argpartition(d2, k - 1)[:k]
    w = np.exp(-d2[idx] / (2 * sigma * sigma))
    counts = np.bincount(Y[idx], weights=w, minlength=3).astype(np.float64)
    s = counts.sum()
    if s <= 1e-8:
        return np.array([1/3, 1/3, 1/3], dtype=np.float32)
    return (counts / s).astype(np.float32)



class MariFlowNet(nn.Module):
    def __init__(self, T, img_size, freeze_backbone: bool = False):
        super().__init__()
        
        try:
            from torchvision.models import MobileNet_V3_Small_Weights
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            mbv3 = models.mobilenet_v3_small(weights=weights)
        except Exception:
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


def parse_args():
    ap = argparse.ArgumentParser("Autopilot (PyTorch MariFlow temporal policy)")
    ap.add_argument("--model", default=str(REPO / "checkpoints" / "pytorch" / "best.pt"))
    ap.add_argument("--labelmap", default=str(REPO / "checkpoints" / "pytorch" / "labelmap.json"))
    ap.add_argument("--hz", type=float, default=12.0)
    ap.add_argument("--v", type=float, default=2.0)
    ap.add_argument("--assist", action="store_true", help="Enable assisted override (W/A/D).")
    ap.add_argument("--record", action="store_true", help="Record assisted corrections into teleop dataset.")
    ap.add_argument("--record-only-left-right", action="store_true", help="If set, ignore W-only records.")
    ap.add_argument("--show", action="store_true")
   
    ap.add_argument("--place-prior", action="store_true", help="Blend kNN place prior from teleop/labels.csv.")
    ap.add_argument("--prior-k", type=int, default=75)
    ap.add_argument("--prior-alpha", type=float, default=0.35)
    ap.add_argument("--prior-sigma", type=float, default=0.25)
    ap.add_argument("--dataset-csv", default=str(ASSIST_LOG))

    ap.add_argument("--ema-tau", type=float, default=0.50, help="EMA weight (0..1). Higher=more smoothing.")
    ap.add_argument("--hyst-delta", type=float, default=0.08, help="Hysteresis margin.")
    ap.add_argument("--turn-margin", type=float, default=0.04, help="Require max(L,R) > FWD + margin to allow turn.")
    ap.add_argument("--min-front-for-turn", type=float, default=0.9,
                    help="If front open more than this, add +0.03 margin to turn.")
    
    ap.add_argument("--deadband", type=float, default=0.02,
                    help="If |p_r-p_l| < deadband and p_fwd>fwd_gate (and front open), force Forward. 0 disables.")
    ap.add_argument("--fwd-gate", type=float, default=0.55,
                    help="Minimum p_forward to apply deadband.")
    ap.add_argument("--min-hold", type=int, default=2,
                    help="Min frames to keep current action before allowing change (debounce). 0 disables.")
    ap.add_argument("--turn-commit", type=int, default=4,
                    help="After picking L/R, hold it this many frames before allowing Forward. 0 disables.")
    ap.add_argument("--blend-steer", action="store_true",
                    help="Blend tiny steering on straights using (pR-pL) instead of flipping actions.")
    ap.add_argument("--steer-gain", type=float, default=0.8,
                    help="Gain for blended steering (only if --blend-steer).")
    ap.add_argument("--turn-slow", type=float, default=0.60,
                    help="Slow-wheel scale during discrete turns (LEFT/RIGHT).")
    ap.add_argument("--min-wheel-scale", type=float, default=0.35,
                    help="Clamp for blended wheel speeds so a wheel never stalls.")
    
    ap.add_argument("--goal-aabb", nargs=4, type=float, default=None, metavar=('X0', 'Y0', 'X1', 'Y1'),
                    help="Stop when inside this axis-aligned box (world meters).")
    ap.add_argument("--auto-goal", action="store_true",
                    help="Infer finish AABB from a CSV/TSV with x,y (last tail%).")
    ap.add_argument("--auto-goal-from", type=str, default=str(ASSIST_LOG))
    ap.add_argument("--auto-goal-tail", type=float, default=0.30)
    ap.add_argument("--auto-goal-radius", type=float, default=0.20)
    ap.add_argument("--auto-goal-margin", type=float, default=0.10)
    
    ap.add_argument("--open-stop", action="store_true",
                    help="Enable open-space stop (by default OFF; maze users should leave it off).")
    ap.add_argument("--open-thresh", type=float, default=0.95,
                    help="Normalized range threshold if --open-stop.")
    ap.add_argument("--open-steps", type=int, default=60,
                    help="Consecutive frames to consider open if --open-stop.")
    
    ap.add_argument("--addr", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=23000)
    
    ap.add_argument("--goal-from-map", type=str, default="",
                    help="Path to occupancy map (.npz with grid/res/origin or .png/.jpg + --map-res/origin).")
    ap.add_argument("--map-res", type=float, default=None, help="Meters per cell if map is an image.")
    ap.add_argument("--map-origin-x", type=float, default=None, help="World X of grid[0,0] (if image).")
    ap.add_argument("--map-origin-y", type=float, default=None, help="World Y of grid[0,0] (if image).")
    
    ap.add_argument("--goal-from-json", type=str, default=str(TELEOP_DIR / "goal_pose.json"),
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
    ap.add_argument("--eval-file", type=str, default=str(RUN_DIR / "eval_summary.csv"),
                    help="CSV file to append episode-level metrics to.")
    return ap.parse_args()


def main():
    global IMG_SIZE, T_SEQ

    args = parse_args()
    if Robot is None:
        raise RuntimeError(
            "robot_api.py is required for simulator control; place the adapter at the repository root."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    
    labelmap = json.load(open(args.labelmap, "r"))
    inv = {v: k for k, v in labelmap.items()}

    
    norm_candidates = [
        Path(args.model).with_name("normalization_marflow_torch.json"),
        Path(args.model).with_name("normalization.json"),
        REPO / "checkpoints" / "pytorch" / "normalization.json",
    ]
    for nc in norm_candidates:
        if nc.exists():
            try:
                norm = json.load(open(nc, "r"))
                imsz = int(norm.get("image_size", [IMG_SIZE, IMG_SIZE])[0])
                IMG_SIZE = imsz
                T_SEQ = int(norm.get("T", T_SEQ))
                print(f"[INFO] Using image size {IMG_SIZE}, T={T_SEQ} from {nc.name}")
                break
            except Exception as e:
                print(f"[WARN] Could not parse {nc}: {e}")

    
    model = MariFlowNet(T=T_SEQ, img_size=IMG_SIZE, freeze_backbone=False).to(device)
    model.eval()
    try:
        sd = torch.load(args.model, map_location=device)
        model.load_state_dict(sd, strict=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load model weights from {args.model}: {e}")
    print(f"[INFO] Loaded model from {args.model}")

    

    goal_aabb = None
    

    
    bot = Robot(addr=args.addr, port=args.port)
    bot.connect()
    bot.resolve_handles()
    ensure_dirs()

    
    prior_XY, prior_Y = (None, None)
    if args.place_prior:
        ds = load_place_dataset(args.dataset_csv)
        if ds is not None:
            prior_XY, prior_Y = ds
            print(f"[INFO] Place-prior loaded: {len(prior_Y)} samples from {args.dataset_csv}")
        else:
            print("[WARN] Place-prior requested but dataset not usable; continuing without.")

    
    need_header = (not ASSIST_LOG.exists()) or (ASSIST_LOG.stat().st_size == 0)
    flog = open(ASSIST_LOG, "a", newline="")
    wlog = csv.writer(flog)
    if need_header:
        wlog.writerow([
            't', 'relpath', 'action', 'vl', 'vr', 'x', 'y', 'theta',
            'r_front_raw', 'r_front_kf', 'r_fl_raw', 'r_fl_kf',
            'r_fr_raw', 'r_fr_kf', 'r_left_raw', 'r_left_kf', 'r_right_raw', 'r_right_kf',
            'pred_forward', 'pred_left', 'pred_right', 'source'
        ])

    
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_path = RUN_DIR / f"run_{int(time.time())}.tsv"
    frun = open(run_path, "w", newline="")
    wrun = csv.writer(frun, delimiter="\t")
    wrun.writerow([
        "t", "x", "y", "theta", "p_fwd", "p_left", "p_right", "act", "vl", "vr",
        "front", "fl", "fr", "left", "right", "safe", "dead_end", "open_ctr", "stuck"
    ])

    
    eval_path = Path(args.eval_file)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    need_eval_header = (not eval_path.exists()) or (eval_path.stat().st_size == 0)
    feval = open(eval_path, "a", newline="")
    weval = csv.writer(feval)
    if need_eval_header:
        weval.writerow([
            "time", "model", "reason", "success", "steps",
            "duration_s", "path_length_m", "final_x", "final_y",
            "p_fwd", "p_left", "p_right"
        ])

    
    init_ranges = bot.read_ranges(max_range=R_MAX)
    init_ranges = [(r if np.isfinite(r) else R_MAX) for r in init_ranges]
    kfs = [KF1D(r) for r in init_ranges]

    ema_logits = None
    last_action = FORWARD

    
    img_buf = []
    sonar_buf = []

    
    action_hold = 0
    turn_commit_ctr = 0

    
    DEADEND_FRONT = 0.18
    STUCK_WIN = 18
    STUCK_DIST = 0.02
    open_counter, goal_counter = 0, 0
    XY_hist = []

    
    t_start = time.time()
    x0_start, y0_start, _ = bot.get_pose()
    step_count = 0
    goal_armed = False  

    
    path_length = 0.0
    prev_x, prev_y = None, None

    if args.show:
        cv2.namedWindow("autopilot", cv2.WINDOW_NORMAL)

    dt = 1.0 / max(1.0, args.hz)
    next_t = time.perf_counter()
    stop_reason = "unknown"
    success_flag = 0

    try:
        while True:
            now = time.perf_counter()
            if now < next_t:
                time.sleep(next_t - now)
            next_t += dt

            rgb = bot.read_camera_rgb()
            d_raw = bot.read_ranges(max_range=R_MAX)
            x, y, th = bot.get_pose()

            
            if prev_x is not None:
                dx = x - prev_x
                dy = y - prev_y
                path_length += float(np.hypot(dx, dy))
            prev_x, prev_y = x, y

            
            img_crop = crop_and_resize(rgb)             
            img_t = normalize_image_torch(img_crop)     

            
            d_clean = [(v if np.isfinite(v) else R_MAX) for v in d_raw]
            d_kf = [kf.step(v) for kf, v in zip(kfs, d_clean)]
            while len(d_kf) < 5:
                d_kf.append(R_MAX)
            d_n = [min(max(v / R_MAX, 0.0), 1.0) for v in d_kf]
            sonar_t = torch.tensor(d_n, dtype=torch.float32)  

            img_buf.append(img_t)
            sonar_buf.append(sonar_t)
            if len(img_buf) > T_SEQ:
                img_buf.pop(0)
                sonar_buf.pop(0)

            
            if len(img_buf) == T_SEQ:
                with torch.no_grad():
                    imgs_seq = torch.stack(img_buf, dim=0).unsqueeze(0).to(device)   
                    sonar_seq = torch.stack(sonar_buf, dim=0).unsqueeze(0).to(device)  
                    logits_t = model(imgs_seq, sonar_seq)[0].cpu().numpy().astype(np.float32)
            else:
                
                logits_t = np.array([2.0, 0.0, 0.0], dtype=np.float32)

            
            if ema_logits is None:
                ema_logits = logits_t.copy()
            else:
                ema_logits = args.ema_tau * ema_logits + (1.0 - args.ema_tau) * logits_t

            
            logits_shift = ema_logits - np.max(ema_logits)
            p_ema = np.exp(logits_shift)
            p_ema /= np.sum(p_ema)

            
            if (prior_XY is not None) and (prior_Y is not None):
                prior = place_prior(
                    np.array([x, y], dtype=np.float32),
                    prior_XY,
                    prior_Y,
                    k=args.prior_k,
                    sigma=args.prior_sigma,
                )
                alpha = np.clip(args.prior_alpha, 0.0, 1.0)
                p_ema = (p_ema ** (1.0 - alpha)) * ((prior + 1e-6) ** alpha)
                p_ema /= p_ema.sum()

            p_f, p_l, p_r = float(p_ema[0]), float(p_ema[1]), float(p_ema[2])
            margin = args.turn_margin
            front_open = d_kf[0] > args.min_front_for_turn
            if front_open:
                margin += 0.03
            want_turn = max(p_l, p_r) > (p_f + margin)
            best = int(np.argmax(p_ema))

            
            cand = FORWARD if not want_turn else (
                best if p_ema[best] > p_ema[last_action] + args.hyst_delta else last_action
            )

            
            if args.deadband > 0.0:
                steer_mag = abs(p_r - p_l)
                if (steer_mag < args.deadband) and (p_f > args.fwd_gate) and front_open:
                    cand = FORWARD

            
            if (args.turn_commit > 0) and (last_action in (LEFT, RIGHT)):
                turn_commit_ctr += 1
                if (turn_commit_ctr < args.turn_commit) and (cand == FORWARD):
                    cand = last_action
            else:
                turn_commit_ctr = 0

            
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

            
            safe_mode = (d_kf[0] < 0.25) or (np.max(p_ema) < 0.40)
            v_cmd = args.v * (0.5 if safe_mode else 1.0)

            
            dead_end = d_kf[0] < DEADEND_FRONT and not (
                d_kf[3] > 0.9 and d_kf[4] > 0.9
            )

            
            if args.open_stop:
                open_now = (
                    d_n[0] > args.open_thresh
                    and d_n[3] > args.open_thresh * 0.95
                    and d_n[4] > args.open_thresh * 0.95
                )
                open_counter = open_counter + 1 if open_now else 0
            else:
                open_counter = 0

            
            XY_hist.append((x, y))
            if len(XY_hist) > STUCK_WIN:
                XY_hist.pop(0)
            stuck = False
            if len(XY_hist) == STUCK_WIN:
                dx = XY_hist[-1][0] - XY_hist[0][0]
                dy = XY_hist[-1][1] - XY_hist[0][1]
                stuck = (dx * dx + dy * dy) < (STUCK_DIST * STUCK_DIST)

            
            step_count += 1
            dist_from_start = float(np.hypot(x - x0_start, y - y0_start))
            need_arm = (
                (args.goal_arm_steps > 0)
                or (args.goal_min_seconds > 0.0)
                or (args.goal_min_dist > 0.0)
            )
            goal_armed = (not need_arm) or (
                (step_count >= args.goal_arm_steps)
                and ((time.time() - t_start) >= args.goal_min_seconds)
                and (dist_from_start >= args.goal_min_dist)
            )

            if args.goal_aabb and in_aabb(x, y, args.goal_aabb) and goal_armed:
                goal_counter += 1
            else:
                goal_counter = 0

            
            should_stop = (
                dead_end
                or stuck
                or (args.goal_aabb is not None and goal_armed and goal_counter >= int(args.goal_debounce))
                or (args.open_stop and open_counter >= args.open_steps)
            )

            
            if args.blend_steer and not want_turn:
                steer = np.clip(args.steer_gain * (p_r - p_l), -1.0, 1.0)
                vl = v_cmd * max(args.min_wheel_scale, 1.0 - steer)
                vr = v_cmd * max(args.min_wheel_scale, 1.0 + steer)
            else:
                slow = args.turn_slow
                if action in (LEFT, RIGHT):
                    clos = max(0.0, 1.0 - min(d_kf[0] / R_MAX, 1.0))
                    slow = max(args.turn_slow - 0.25 * clos, 0.40)
                if action == FORWARD:
                    vl, vr = v_cmd, v_cmd
                elif action == LEFT:
                    vl, vr = slow * v_cmd, v_cmd
                else:
                    vl, vr = v_cmd, slow * v_cmd

            
            human = False
            pressed = {"w": False, "a": False, "d": False}
            if args.assist:
                if WINDOWS:
                    if _key_down(VK.ESC):
                        stop_reason = "user_esc"
                        break
                    if _key_down(VK.SPACE):
                        vl, vr = 0.0, 0.0
                    else:
                        pressed["w"] = _key_down(VK.W)
                        pressed["a"] = _key_down(VK.A)
                        pressed["d"] = _key_down(VK.D)
                else:
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27:
                        stop_reason = "user_esc"
                        break
                    elif k == ord(" "):
                        vl, vr = 0.0, 0.0
                    elif k == ord("w"):
                        pressed["w"] = True
                    elif k == ord("a"):
                        pressed["a"] = True
                    elif k == ord("d"):
                        pressed["d"] = True

                if pressed["w"] and pressed["a"]:
                    human = True
                    action, vl, vr = LEFT, 0.6 * args.v, args.v
                elif pressed["w"] and pressed["d"]:
                    human = True
                    action, vl, vr = RIGHT, args.v, 0.6 * args.v
                elif pressed["w"]:
                    human = True
                    action, vl, vr = FORWARD, args.v, args.v
                elif pressed["a"]:
                    human = True
                    action, vl, vr = LEFT, -0.6 * args.v, +0.6 * args.v
                elif pressed["d"]:
                    human = True
                    action, vl, vr = RIGHT, +0.6 * args.v, -0.6 * args.v

            if should_stop:
                vl, vr = 0.0, 0.0
            bot.set_wheel_speeds(vl, vr)
            last_action = action

            
            if args.record and args.assist and human and (vl != 0.0 or vr != 0.0):
                tnow = time.time()
                bgr_save = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cls = inv[action]
                if not (args.record_only_left_right and cls == "forward"):
                    name = f"{int(tnow * 1000)}.jpg"
                    rel = Path(cls) / name
                    (ASSIST_IMG / rel.parent).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(ASSIST_IMG / rel), bgr_save, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    raw = (d_clean + [np.nan] * 5)[:5]
                    kfd = (d_kf + [np.nan] * 5)[:5]
                    row = [
                        tnow,
                        str(rel),
                        cls,
                        vl,
                        vr,
                        x,
                        y,
                        th,
                        raw[0],
                        kfd[0],
                        raw[1],
                        kfd[1],
                        raw[2],
                        kfd[2],
                        raw[3],
                        kfd[3],
                        raw[4],
                        kfd[4],
                        float(p_ema[FORWARD]),
                        float(p_ema[LEFT]),
                        float(p_ema[RIGHT]),
                        "assist",
                    ]
                    wlog.writerow(row)
                    flog.flush()

            
            wrun.writerow([
                time.time(),
                x,
                y,
                th,
                float(p_ema[FORWARD]),
                float(p_ema[LEFT]),
                float(p_ema[RIGHT]),
                inv[action],
                vl,
                vr,
                *[float(v) if np.isfinite(v) else np.inf for v in d_kf],
                int(safe_mode),
                int(dead_end),
                int(open_counter),
                int(stuck),
            ])
            frun.flush()

            
            if args.show:
                disp = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    disp,
                    f"mode:{'ASSIST' if args.assist else 'AUTO'} {'REC' if args.record else ''}",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    disp,
                    f"p=[F:{p_ema[0]:.2f} L:{p_ema[1]:.2f} R:{p_ema[2]:.2f}] act:{inv[action]}",
                    (10, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("autopilot", disp)
                cv2.waitKey(1)

            if should_stop:
                if args.goal_aabb and goal_armed and goal_counter >= int(args.goal_debounce):
                    stop_reason = "goal"
                    success_flag = 1
                elif dead_end:
                    stop_reason = "dead_end"
                elif stuck:
                    stop_reason = "stuck"
                elif args.open_stop and open_counter >= args.open_steps:
                    stop_reason = "open_goal"
                    success_flag = 1
                else:
                    stop_reason = "stop"
                print("Stopping:", stop_reason)
                break

    except KeyboardInterrupt:
        stop_reason = "interrupt"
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
        # episode summary
        duration = time.time() - t_start
        weval.writerow([
            time.time(),
            Path(args.model).name,
            stop_reason,
            int(success_flag),
            int(step_count),
            f"{duration:.3f}",
            f"{path_length:.3f}",
            float(prev_x if prev_x is not None else 0.0),
            float(prev_y if prev_y is not None else 0.0),
            float(p_ema[FORWARD]),
            float(p_ema[LEFT]),
            float(p_ema[RIGHT]),
        ])
        feval.flush()
        feval.close()
        if args.show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    main()


