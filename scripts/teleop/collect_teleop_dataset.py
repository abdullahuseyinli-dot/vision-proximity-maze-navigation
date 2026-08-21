"""Collect synchronized teleoperation frames, actions, ranges, and poses."""

import csv, time, argparse, threading, queue, ctypes, json, math, sys
import numpy as np
from pathlib import Path
import cv2


try:
    from tabulate import tabulate
    HAVE_TABULATE = True
except Exception:
    HAVE_TABULATE = False

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
try:
    from robot_api import Robot
except ImportError:
    Robot = None

TELEOP_DIR = REPO_ROOT / "data" / "teleop"

DEFAULT_OUT = TELEOP_DIR / "data_cam128_final2"
DEFAULT_LOG = TELEOP_DIR / "labels_cam128_final2.csv"
DEFAULT_GOAL_JSON = TELEOP_DIR / "goal_pose.json"
DEFAULT_MAP_NPZ = TELEOP_DIR / "map_slam.npz"
DEFAULT_MAP_PNG = TELEOP_DIR / "map_slam.png"


DEFAULT_TSV_PREVIEW = TELEOP_DIR / "labels_cam128_preview_grid.txt"
DEFAULT_MD_PREVIEW  = TELEOP_DIR / "labels_cam128_preview_table.md"
DEFAULT_PREVIEW_ROWS = 250
DEFAULT_CSV_PREVIEW  = TELEOP_DIR / "labels_cam128_preview_full.csv"


try:
    _user32 = ctypes.WinDLL('user32', use_last_error=True)
    def _key_down(vk): return (_user32.GetAsyncKeyState(vk) & 0x8000) != 0
    VK = type('VK', (), dict(W=0x57, A=0x41, D=0x44, R=0x52, G=0x47, SPACE=0x20, ESC=0x1B))
    WINDOWS = True
except Exception:
    WINDOWS = False 

# -----  1-D Kalman filter for sonar smoothing -----
class KF1D:
    def __init__(self, z0, P0=0.02**2, Q=1e-4, R=0.015**2):
        self.z = float(z0); self.P = float(P0); self.Q = float(Q); self.R = float(R)
    def step(self, z_meas):
        z_pred, P_pred = self.z, self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.z = z_pred + K * (z_meas - z_pred)
        self.P = (1 - K) * P_pred
        return self.z

# ----- Differential-drive odometry with EKF -----
def _wrap_angle(a):
    return (a + math.pi) % (2*math.pi) - math.pi

class OdomEKF:
    def __init__(self, wheel_radius=0.0975, axle_length=0.33,
                 Q_diag=(1e-4, 1e-4, (math.radians(2.0))**2)):
        self.R = float(wheel_radius)
        self.B = float(axle_length)
        self.x = np.zeros(3, dtype=float)  
        self.P = np.diag(Q_diag)
        self._last_angles = None

    def reset(self, x=0.0, y=0.0, theta=0.0):
        self.x[:] = [x, y, theta]
        self.P[:] = np.diag([1e-4, 1e-4, (math.radians(2.0))**2])
        self._last_angles = None

    def predict_from_angles(self, ang_l, ang_r, Q_scale=1.0):
        if self._last_angles is None:
            self._last_angles = (ang_l, ang_r)
            return self.x.copy()
        dphi_l = ang_l - self._last_angles[0]
        dphi_r = ang_r - self._last_angles[1]
        self._last_angles = (ang_l, ang_r)
        return self._predict_from_dphi(dphi_l, dphi_r, Q_scale=Q_scale)

    def _predict_from_dphi(self, dphi_l, dphi_r, Q_scale=1.0):
        R, B = self.R, self.B
        dl, dr = R*dphi_l, R*dphi_r
        ds = 0.5*(dl+dr)
        dth = (dr - dl)/B
        th = self.x[2]
        th_mid = th + 0.5*dth
        c, s = math.cos(th_mid), math.sin(th_mid)

        self.x[0] += ds * c
        self.x[1] += ds * s
        self.x[2]  = _wrap_angle(self.x[2] + dth)

        Fx = np.array([[1.0, 0.0, -ds*s],
                       [0.0, 1.0,  ds*c],
                       [0.0, 0.0,  1.0]], dtype=float)

        q_lin = max(1e-6, abs(ds))*1e-2
        q_ang = max(1e-6, abs(dth))*1e-2
        Q = np.diag([q_lin, q_lin, q_ang]) * float(Q_scale)

        self.P = Fx @ self.P @ Fx.T + Q
        return self.x.copy()

    def update_pose(self, z, Rm=np.diag([0.05**2, 0.05**2, (math.radians(5.0))**2])):
        z = np.asarray(z, dtype=float)
        x = self.x
        y = z - x
        y[2] = _wrap_angle(y[2])
        H = np.eye(3)
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ y
        self.x[2] = _wrap_angle(self.x[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        return self.x.copy()

# ----- Fast occupancy-grid SLAM (log-odds) -----
class GridSLAM:
    def __init__(self, size_m=12.0, resolution=0.05, l_occ=2.0, l_free=-0.5, l_min=-4.0, l_max=4.0):
        self.res = float(resolution)
        n = int(size_m / self.res)
        self.W = self.H = max(10, n)
        self.grid = np.zeros((self.H, self.W), dtype=np.float32)
        self.ox = self.W//2; self.oy = self.H//2
        self.l_occ, self.l_free = float(l_occ), float(l_free)
        self.l_min, self.l_max = float(l_min), float(l_max)

    def world_to_cell(self, x, y):
        i = int(round(self.ox + x / self.res))
        j = int(round(self.oy - y / self.res))
        return i, j

    def _bresenham(self, x0, y0, x1, y1):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        dx = abs(x1 - x0); sx = 1 if x0 < x1 else -1
        dy = -abs(y1 - y0); sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            yield x, y
            if x == x1 and y == y1: break
            e2 = 2*err
            if e2 >= dy:
                err += dy; x += sx
            if e2 <= dx:
                err += dx; y += sy

    def update_from_sonar(self, pose, ranges, sonar_rel, max_range=3.0):
        # hit-only SLAM: marking only the impact cell, ignoring full-range overshoots
        x, y, th = pose
        EPS = 1e-6
        for r, (sx, sy, syaw) in zip(ranges, sonar_rel):
            if not np.isfinite(r):
                continue
            r = float(r)
            if r >= (max_range - EPS):
                continue
            c, s = math.cos(th), math.sin(th)
            bx = x + c*sx - s*sy
            by = y + s*sx + c*sy
            ang = th + syaw
            ex = bx + r * math.cos(ang)
            ey = by + r * math.sin(ang)
            ih, jh = self.world_to_cell(ex, ey)
            if 0 <= ih < self.W and 0 <= jh < self.H:
                self.grid[jh, ih] = np.clip(self.grid[jh, ih] + self.l_occ,
                                             self.l_min, self.l_max)

    def save(self, npz_path, png_path):
        try:
            lo = self.grid
            p = 1.0 - 1.0/(1.0 + np.exp(lo))
            img = (p*255.0).astype(np.uint8)
            cv2.imwrite(str(png_path), img)
        except Exception:
            pass
        np.savez_compressed(str(npz_path),
                            log_odds=self.grid, resolution=self.res,
                            origin_xy=(self.ox, self.oy), shape=self.grid.shape)

# ----- async JPEG writer -----
class AsyncWriter(threading.Thread):
    def __init__(self, jpeg_q=88):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=1024)
        self.jpeg_q = int(jpeg_q)
        self._stop = False
    def run(self):
        # drain queue before exit so no images are lost at shutdown
        while True:
            try:
                path, bgr = self.q.get(timeout=0.2)
            except queue.Empty:
                if self._stop and self.q.empty():
                    break
                continue
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
                if not ok:
                    cv2.imwrite(str(path), bgr)
            except Exception:
                pass
            finally:
                self.q.task_done()
    def submit(self, path, img):
        try: self.q.put_nowait((path, img))
        except queue.Full: pass
    def close(self):
        self._stop = True
        try:
            self.q.join()
        except Exception:
            pass

# ----- helpers -----
def crop_and_resize(img_bgr, out_size=128, keep_bottom_ratio=0.70):
    h = img_bgr.shape[0]
    roi = img_bgr[int(h*(1.0-keep_bottom_ratio)):, :]
    return cv2.resize(roi, (out_size, out_size))

def not_blurry(gray, thr=120.0):
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= thr

def ensure_class_dirs(root: Path):
    for d in ('forward','left','right'): (root/d).mkdir(parents=True, exist_ok=True)

def write_previews(log_path: Path, tsv_out: Path, md_out: Path, preview_rows: int):
    if not HAVE_TABULATE:
        print("[i] tabulate not installed — skipping previews (pip install tabulate)")
        return
    if not log_path.exists() or log_path.stat().st_size == 0:
        print("[i] No labels.csv yet — skipping previews")
        return

    rows = []
    with open(log_path, 'r', newline='') as f:
        r = csv.reader(f)
        try:
            header = next(r)
        except StopIteration:
            print("[i] labels.csv had no rows; skipping preview.")
            return
        for i, row in enumerate(r):
            rows.append(row)
            if i > 200000: break

    try:
        with open(DEFAULT_CSV_PREVIEW, 'w', newline='') as fcsv:
            w = csv.writer(fcsv)
            w.writerow(header)
            w.writerows(rows)
        print(f"[i] Full CSV preview → {DEFAULT_CSV_PREVIEW}")
    except Exception as e:
        print(f"[warn] could not write CSV preview: {e}")

    preview = rows[:preview_rows] if preview_rows else rows
    data = preview
    grid_txt = tabulate(data, headers=header, tablefmt="grid", floatfmt=".6f", stralign="right", numalign="right")
    md_txt   = tabulate(data, headers=header, tablefmt="github", floatfmt=".6f", stralign="right", numalign="right")

    with open(tsv_out, "w", encoding="utf-8") as f:
        f.write(grid_txt)
        if preview_rows and len(rows) > preview_rows:
            f.write(f"\n\n… first {preview_rows} of {len(rows)} rows.\n")

    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_txt)
        if preview_rows and len(rows) > preview_rows:
            f.write(f"\n\n_…first {preview_rows} of {len(rows)} rows._\n")

    print(f"[i] Previews → {tsv_out}, {md_out}")

def main():
    ap = argparse.ArgumentParser(description="Teleop + odom/SLAM + balanced capture")
    # scene objects
    ap.add_argument('--addr',  default='127.0.0.1')
    ap.add_argument('--port',  type=int, default=23000)
    ap.add_argument('--base',  default='/PioneerP3DX')
    ap.add_argument('--cam',   default='/PioneerP3DX/Vision_Sensor')
    ap.add_argument('--left',  default='/PioneerP3DX/leftMotor')
    ap.add_argument('--right', default='/PioneerP3DX/rightMotor')
    ap.add_argument('--sonars', nargs='+', default=[
        '/PioneerP3DX/us_front','/PioneerP3DX/us_fl','/PioneerP3DX/us_fr','/PioneerP3DX/us_left','/PioneerP3DX/us_right'
    ])
    # rates & io
    ap.add_argument('--hz',    type=float, default=30.0, help='control rate (Hz)')
    ap.add_argument('--fps',   type=float, default=14.0, help='save cadence (Hz)')
    ap.add_argument('--save_every', type=int, default=1, help='save every Nth frame')
    ap.add_argument('--jpeg_q', type=int, default=88)
    ap.add_argument('--out',   default=str(DEFAULT_OUT))
    ap.add_argument('--log',   default=str(DEFAULT_LOG))
    ap.add_argument('--size',  type=int, default=128)
    ap.add_argument('--blur_thr', type=float, default=120.0)
    ap.add_argument('--v',     type=float, default=2.5, help='wheel command (rad/s)')
    ap.add_argument('--no_preview', action='store_true')
    # preview options
    ap.add_argument('--preview_rows', type=int, default=DEFAULT_PREVIEW_ROWS)
    ap.add_argument('--preview_grid', default=str(DEFAULT_TSV_PREVIEW))
    ap.add_argument('--preview_md',   default=str(DEFAULT_MD_PREVIEW))
    # odom/SLAM params
    ap.add_argument('--wheel_radius', type=float, default=0.0975)
    ap.add_argument('--axle_length',  type=float, default=0.33)
    ap.add_argument('--slam', action='store_true', help='enable occupancy-grid SLAM (sonar)')
    ap.add_argument('--map_size_m', type=float, default=12.0)
    ap.add_argument('--map_res',    type=float, default=0.05)
    ap.add_argument('--fwd_ratio',  type=float, default=0.80,
                    help='(unused now) old forward debias parameter')
    # Optional corner guard.
    ap.add_argument('--corner_guard', action='store_true',
                    help='Skip saving FORWARD frames near orthogonal corners (front close + side open).')
    ap.add_argument('--fwd_min_front', type=float, default=0.55,
                    help='Front distance (m) under which a wall is considered near (for --corner_guard).')
    ap.add_argument('--corner_turn_bias', type=float, default=0.85,
                    help='Side/diag distance (m) considered "open" next to a near front wall (for --corner_guard).')
    # ------------------------------------------
    args = ap.parse_args()
    if Robot is None:
        raise RuntimeError(
            "robot_api.py is required for simulator control; place the adapter at the repository root."
        )

    out_dir = Path(args.out); ensure_class_dirs(out_dir)
    log_path = Path(args.log); log_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_preview = Path(args.preview_grid)
    md_preview  = Path(args.preview_md)

    # connect robot
    bot = Robot(addr=args.addr, port=args.port, wheel_radius=args.wheel_radius, axle_length=args.axle_length)
    bot.connect()
    bot.resolve_handles(base=args.base, cam=args.cam, left_joint=args.left,
                        right_joint=args.right, sonar_names=tuple(args.sonars))

    # async writer & csv
    writer = AsyncWriter(jpeg_q=args.jpeg_q); writer.start()
    header = ['t','relpath','action','vl','vr',
              'x','y','theta',                # ground-truth (from simulator)
              'odom_x','odom_y','odom_theta', # EKF odometry
              'r_front_raw','r_front_kf','r_fl_raw','r_fl_kf',
              'r_fr_raw','r_fr_kf','r_left_raw','r_left_kf','r_right_raw','r_right_kf']
    need_header = (not log_path.exists()) or (log_path.stat().st_size == 0)
    csv_file = open(log_path, 'a', newline=''); csv_writer = csv.writer(csv_file)
    if need_header: csv_writer.writerow(header)

    if not args.no_preview:
        cv2.namedWindow('teleop', cv2.WINDOW_NORMAL)

    print("Controls: W/A/D = forward/left/right | SPACE = stop | R = toggle record | G = mark goal & quit | ESC = quit")
    record = True
    counts = {'forward':0,'left':0,'right':0}

    init_ranges = bot.read_ranges()
    kfs = [KF1D(r if np.isfinite(r) else 3.0) for r in init_ranges]
    odom = OdomEKF(wheel_radius=args.wheel_radius, axle_length=args.axle_length)
    slam = GridSLAM(size_m=args.map_size_m, resolution=args.map_res) if args.slam else None
    sonar_rel = bot.sonar_relative_poses()
    max_range = 3.0

    ctrl_dt = 1.0/max(1.0, args.hz)
    save_dt = 1.0/max(1.0, args.fps)
    next_ctrl = time.perf_counter()
    last_save = 0.0
    save_tick = 0

    prev_r_down = False
    prev_g_down = False

    prev_al, prev_ar = bot.get_wheel_angles()
    if prev_al is not None:
        odom.reset(0.0, 0.0, 0.0)
        odom._last_angles = (prev_al, prev_ar)

    # inner-wheel scaling for forward+turn 
    INNER_TURN = 0.50

    try:
        while True:
            now = time.perf_counter()
            if now < next_ctrl:
                time.sleep(next_ctrl - now)
            next_ctrl += ctrl_dt

            bgr = cv2.cvtColor(bot.read_camera_rgb(), cv2.COLOR_RGB2BGR)

            action, vl, vr = None, 0.0, 0.0
            g_pressed = False
            if WINDOWS:
                r_down = _key_down(VK.R)
                if r_down and not prev_r_down:
                    record = not record
                prev_r_down = r_down

                g_down = _key_down(VK.G)
                if g_down and not prev_g_down:
                    g_pressed = True
                prev_g_down = g_down

                if _key_down(VK.ESC): break
                if _key_down(VK.SPACE):
                    action = None; vl = vr = 0.0
                else:
                    w = _key_down(VK.W); a = _key_down(VK.A); d = _key_down(VK.D)
                    if w and a:
                        action, vl, vr = 'left', INNER_TURN*args.v, args.v
                    elif w and d:
                        action, vl, vr = 'right', args.v, INNER_TURN*args.v
                    elif w:
                        action, vl, vr = 'forward', args.v, args.v
                    elif a:
                        action, vl, vr = 'left', -0.6*args.v, +0.6*args.v
                    elif d:
                        action, vl, vr = 'right', +0.6*args.v, -0.6*args.v
                    else:
                        action = None; vl = vr = 0.0
            else:
                k = cv2.waitKey(1) & 0xFF
                if k == 27: break
                elif k == ord('r'): record = not record
                elif k == ord('g'): g_pressed = True
                elif k == ord(' '): action, vl, vr = None, 0.0, 0.0
                elif k == ord('w'): action, vl, vr = 'forward', args.v, args.v
                elif k == ord('a'): action, vl, vr = 'left',    -0.6*args.v, +0.6*args.v
                elif k == ord('d'): action, vl, vr = 'right',    +0.6*args.v, -0.6*args.v
                else: action = None; vl = vr = 0.0

            bot.set_wheel_speeds(vl, vr)

            angs = bot.get_wheel_angles()
            if angs[0] is not None:
                odom.predict_from_angles(*angs, Q_scale=1.0)

            if slam is not None:
                r_raw = bot.read_ranges(max_range=max_range)
                r_kf = [kf.step(r if np.isfinite(r) else max_range) for kf, r in zip(kfs, r_raw)]
                # keep existing behavior (hit-only integration inside GridSLAM)
                slam.update_from_sonar(tuple(odom.x.tolist()), r_raw, sonar_rel, max_range=max_range)

            
            tnow = time.time()
            if record and (vl != 0.0 or vr != 0.0) and (tnow - last_save) >= save_dt:
                save_tick += 1
                if (save_tick % max(1, args.save_every)) == 0:
                    x,y,th = bot.get_pose()
                    ranges_raw = bot.read_ranges()
                    ranges_kf  = [kf.step(r if np.isfinite(r) else max_range) for kf, r in zip(kfs, ranges_raw)]

                    cls = action if action is not None else 'forward'

                   
                    allow_save = True
                    lr_sum = counts['left'] + counts['right']
                    if cls == 'forward':
                        if lr_sum < 10:
                            allow_save = True  
                        else:
                            allow_save = counts['forward'] < lr_sum
                    

                    
                    if args.corner_guard:
                        
                        def _san(v): return float(v) if (v is not None and np.isfinite(v)) else max_range
                        rF  = _san(ranges_kf[0]) if len(ranges_kf) > 0 else max_range
                        rFL = _san(ranges_kf[1]) if len(ranges_kf) > 1 else max_range
                        rFR = _san(ranges_kf[2]) if len(ranges_kf) > 2 else max_range
                        rL  = _san(ranges_kf[3]) if len(ranges_kf) > 3 else max_range
                        rR  = _san(ranges_kf[4]) if len(ranges_kf) > 4 else max_range
                        side_open = max(rL, rR, rFL, rFR)

                        
                        near_front = (rF < float(args.fwd_min_front))
                        open_side  = (side_open > float(args.corner_turn_bias))

                        if cls == 'forward' and near_front and open_side:
                            allow_save = False  
                    

                    if allow_save:
                        roi = crop_and_resize(bgr, out_size=args.size, keep_bottom_ratio=0.70)
                        if not_blurry(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), thr=args.blur_thr):
                            name = f"{int(tnow*1000)}.jpg"
                            rel = Path(cls) / name
                            (out_dir / rel.parent).mkdir(parents=True, exist_ok=True)
                            writer.submit(out_dir / rel, roi)

                            raw = (ranges_raw + [np.nan]*5)[:5]
                            kfd = (ranges_kf  + [np.nan]*5)[:5]
                            row = [tnow, str(rel), cls, vl, vr,
                                   x, y, th,
                                   odom.x[0], odom.x[1], odom.x[2],
                                   raw[0],kfd[0], raw[1],kfd[1], raw[2],kfd[2], raw[3],kfd[3], raw[4],kfd[4]]
                            csv_writer.writerow(row); csv_file.flush()
                            counts[cls] = counts.get(cls, 0) + 1
                            last_save = tnow

            if g_pressed:
                x_gt, y_gt, th_gt = bot.get_pose()
                r_raw = bot.read_ranges(max_range=max_range)
                r_kf  = [kf.step(r if np.isfinite(r) else max_range) for kf, r in zip(kfs, r_raw)]
                goal = {
                    "time": time.time(),
                    "pose_gt": {"x": x_gt, "y": y_gt, "theta": th_gt},
                    "odom": {"x": float(odom.x[0]), "y": float(odom.x[1]), "theta": float(odom.x[2])},
                    "sonar_raw": list(map(float, r_raw)),
                    "sonar_kf":  list(map(float, r_kf))
                }
                try:
                    with open(DEFAULT_GOAL_JSON, "w") as f:
                        json.dump(goal, f, indent=2)
                    print(f"[i] Goal saved to {DEFAULT_GOAL_JSON}")
                except Exception as e:
                    print(f"[warn] could not write goal file: {e}")
                bot.set_wheel_speeds(0.0, 0.0)
                if slam is not None:
                    slam.save(DEFAULT_MAP_NPZ, DEFAULT_MAP_PNG)
                    print(f"[i] Map saved to {DEFAULT_MAP_NPZ} and {DEFAULT_MAP_PNG}")
                # small grace window for pending writes
                _g_deadline = time.time() + 2.0
                while time.time() < _g_deadline:
                    try:
                        if writer.q.empty():
                            break
                    except Exception:
                        break
                    time.sleep(0.05)
                bot.stop()
                break

            if not args.no_preview:
                disp = bgr.copy()
                cv2.putText(disp, f"REC:{'ON' if record else 'OFF'} action:{action or 'none'}",
                            (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0) if record else (0,0,255), 1, cv2.LINE_AA)
                lr_sum = counts.get('left',0)+counts.get('right',0)
                cv2.putText(disp, f"counts fwd:{counts.get('forward',0)} left:{counts.get('left',0)} right:{counts.get('right',0)}  cap: fwd < L+R ({lr_sum})",
                            (10,44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(disp, f"odom x:{odom.x[0]:+.2f} y:{odom.x[1]:+.2f} th:{math.degrees(odom.x[2]):+.1f}deg",
                            (10,66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,0), 1, cv2.LINE_AA)
                if slam is not None:
                    cv2.putText(disp, "SLAM:on", (10,88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1, cv2.LINE_AA)
                cv2.imshow('teleop', disp)
                cv2.waitKey(1)

    finally:
        writer.close()
        try:
            writer.join(timeout=5.0)
        except Exception:
            pass
        csv_file.close()
        if slam is not None:
            try:
                slam.save(DEFAULT_MAP_NPZ, DEFAULT_MAP_PNG)
                print(f"[i] Map saved to {DEFAULT_MAP_NPZ} and {DEFAULT_MAP_PNG}")
            except Exception as e:
                print(f"[warn] map save failed: {e}")
        try:
            write_previews(log_path, tsv_out=Path(args.preview_grid), md_out=Path(args.preview_md),
                           preview_rows=int(args.preview_rows))
        except Exception as e:
            print(f"[warn] preview generation failed: {e}")
        print(f"[i] Class counts → {counts}")
        if not args.no_preview:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()






