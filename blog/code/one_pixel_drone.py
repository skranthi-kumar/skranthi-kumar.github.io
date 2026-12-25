"""Numbers and charts behind "The Drone Is One Pixel Wide".

Simulation only: no real footage. Every assumption is in the block below.
Run: python one_pixel_drone.py   (needs numpy, scipy, opencv-python, matplotlib)
"""
import json, math
import cv2
import numpy as np
from scipy.stats import norm, beta

# ---- assumptions -----------------------------------------------------------
W_PX, H_PX, FPS = 3840, 2160, 30     # 4K video
FOV_WIDE, FOV_ZOOM = 60, 10          # horizontal field of view, degrees
SIZE_M, SPEED = 0.30, 15.0           # drone width (m), speed (m/s)
CONTRAST = 0.30                      # drone is 30% darker than the sky, seen up close
NOISE = 0.02                         # noise per pixel, as a fraction of sky brightness
BLUR = 0.5                           # lens blur, Gaussian sigma in pixels
FA_PER_HOUR = 1.0                    # false alarms we accept
PD = 0.90                            # detection rate we want
VIS_KM = 10.0                        # visibility (haze); contrast falls as exp(-3.912 d / V)
SEED = 0
# -----------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
P = 48                               # patch size, pixels
SS = 8                               # drawing oversampling


def focal(fov): return (W_PX / 2) / math.tan(math.radians(fov / 2))
def size_px(d, fov): return focal(fov) * SIZE_M / d


def master(kind, pose):
    """256 px silhouette, 200 px wide. pose in [0, 1] changes wing angle (bird) or tilt (drone)."""
    c = np.zeros((1024, 1024), np.uint8); m = 512
    if kind == "drone":
        for sx in (-1, 1):
            cv2.line(c, (m, m), (m + sx * 312, m - 48), 255, 44)
            cv2.ellipse(c, (m + sx * 312, m - 88), (88, 16), 0, 0, 360, 255, -1)
            cv2.line(c, (m + sx * 72, m + 48), (m + sx * 136, m + 168), 255, 26)
        cv2.ellipse(c, (m, m), (120, 72), 0, 0, 360, 255, -1)
        ang = -20 + 40 * pose
    else:
        lift = -200 + 420 * pose      # wing tip from below to above the body
        for sx in (-1, 1):
            tip = (m + sx * 400, int(m - lift)); mid = (m + sx * 190, int(m - 0.65 * lift - 30))
            cv2.fillPoly(c, [np.array([(m, m - 45), mid, tip, (m + sx * 170, int(m - 0.45 * lift + 45)), (m, m + 45)])], 255)
        cv2.ellipse(c, (m, m), (62, 78), 0, 0, 360, 255, -1)
        ang = 0
    M = cv2.getRotationMatrix2D((m, m), ang, 1)
    return cv2.resize(cv2.warpAffine(c, M, (1024, 1024)), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def render(img, s, dx, dy):
    """Area-sample the silhouette so it is s pixels wide, shift by (dx, dy), blur by the lens."""
    k = s * SS / 200
    n = max(2, round(256 * k)); k2 = n / 256
    small = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA) * (k / k2) ** 2
    c = P * SS / 2 - (n - 1) / 2 - 0.5
    hi = cv2.warpAffine(small, np.array([[1, 0, c + dx * SS], [0, 1, c + dy * SS]], np.float32), (P * SS, P * SS))
    hi = cv2.GaussianBlur(hi, (0, 0), BLUR * SS)
    return cv2.resize(hi, (P, P), interpolation=cv2.INTER_AREA)


def ci(k, n):
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


R = {}
# 1. Geometry
R["geometry"] = {str(f): dict(px_at_1km=size_px(1000, f), width_m_at_1km=2000 * math.tan(math.radians(f / 2)),
                 cameras_360=360 / f) for f in (FOV_WIDE, FOV_ZOOM)}
R["seconds_per_km"] = 1000 / SPEED
R["px_per_frame_crossing_1km"] = focal(FOV_WIDE) * SPEED / 1000 / FPS

# 2. Threshold needed: every pixel in every frame is one chance of a false alarm
tests = W_PX * H_PX * FPS * 3600
t1 = norm.isf(FA_PER_HOUR / tests); need1 = t1 + norm.ppf(PD)
R["threshold"] = dict(tests_per_hour=tests, pfa=FA_PER_HOUR / tests, sigma=t1, snr_needed=need1,
                      false_alarms_per_second_at_3_sigma=W_PX * H_PX * FPS * norm.sf(3))
# Adding N frames along the right path: signal grows N, noise sqrt(N). Paths to try = velocities on a grid.
vmax = R["px_per_frame_crossing_1km"]
def multi(N):
    side = 2 * math.ceil(vmax * (N - 1)) + 1            # end positions, 1 px apart, up to vmax in x and y
    paths = side ** 2
    t = norm.isf(FA_PER_HOUR / (tests / N * paths))
    return dict(paths=paths, sigma=t, snr_per_frame=(t + norm.ppf(PD)) / math.sqrt(N))
R["multi"] = {N: multi(N) for N in (1, 2, 5, 10, 15, 30, 60)}

# 3. Signal strength against distance (matched filter: sqrt(sum(signal^2)) / noise)
drones = [master("drone", p) for p in np.linspace(0, 1, 9)]
def energy(s):
    """Mean over pose and sub-pixel position of sqrt(sum(template^2))."""
    g = [render(drones[i % 9], s, *rng.uniform(-.5, .5, 2)) for i in range(18)]
    return float(np.mean([np.sqrt((x ** 2).sum()) for x in g]))
sizes = np.geomspace(0.15, 30, 45); E = np.array([energy(s) for s in sizes])
def snr(d, fov, vis=VIS_KM):
    c = CONTRAST * math.exp(-3.912 * d / 1000 / vis) if vis else CONTRAST
    return c * float(np.exp(np.interp(math.log(size_px(d, fov)), np.log(sizes), np.log(E)))) / NOISE
def reach(need, fov, vis=VIS_KM):
    lo, hi = 50, 20000
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if snr(mid, fov, vis) > need else (lo, mid)
    return lo
R["snr_1km_wide"] = snr(1000, FOV_WIDE); R["snr_1km_zoom"] = snr(1000, FOV_ZOOM)
R["reach_m"] = {f"{f}deg_vis{v}km": {str(N): reach(R["multi"][N]["snr_per_frame"], f, v) for N in (1, 30)}
                for f in (FOV_WIDE, FOV_ZOOM) for v in (10, 3)}
R["px_at_reach_wide"] = {N: size_px(R["reach_m"]["60deg_vis10km"][N], FOV_WIDE) for N in ("1", "30")}

# 4. Check the theory with simulated images
def detect_rate(d, N, n=2000):
    """Drone at distance d, N frames added along its true path, filter knows shape and position."""
    s = size_px(d, FOV_WIDE); c = CONTRAST * math.exp(-3.912 * d / 1000 / VIS_KM); hit = 0
    th = R["multi"][N]["sigma"]
    for _ in range(n // 200):
        img = drones[rng.integers(9)]
        T = np.stack([render(img, s, *rng.uniform(-.5, .5, 2))[12:36, 12:36] for _ in range(N)])
        e = np.sqrt((T ** 2).sum()); z = np.zeros(200)
        for k in range(200):
            y = c * T + rng.normal(0, NOISE, T.shape)
            z[k] = (y * T).sum() / (NOISE * e)
        hit += int((z > th).sum())
    return hit, n
R["check"] = []
for N in (1, 30):
    for f in (0.8, 1.0, 1.2):
        d = R["reach_m"]["60deg_vis10km"][str(N)] * f
        k, n = detect_rate(d, N)
        R["check"].append(dict(frames=N, distance_m=d, px=size_px(d, FOV_WIDE), found=k / n, ci=ci(k, n),
                               theory=float(norm.sf(R["multi"][N]["sigma"] - snr(d, FOV_WIDE) * math.sqrt(N)))))

# 5. Drone or bird? One frame, both the same width in pixels. Template bank against new, unseen poses.
bird_bank = [master("bird", p) for p in np.linspace(0, 1, 13)]; drone_bank = [master("drone", p) for p in np.linspace(0, 1, 13)]
new_poses = {k: [master(k, p) for p in rng.uniform(size=60)] for k in ("drone", "bird")}   # not in the banks
def cls(s, n=1500):
    off = (-.375, -.125, .125, .375); L = int(max(6, math.ceil(s / 2) + 4)); w = slice(P // 2 - L, P // 2 + L)
    def bank(ms):
        B = np.stack([render(m, s, x, y)[w, w].ravel() for m in ms for x in off for y in off]); return B / np.linalg.norm(B, axis=1, keepdims=True)
    bd, bb = bank(drone_bank), bank(bird_bank); ok = {"drone": 0, "bird": 0}
    for kind in ok:
        X = []
        for _ in range(n):
            t = render(new_poses[kind][rng.integers(60)], s, *rng.uniform(-.5, .5, 2))[w, w]
            X.append((rng.uniform(.15, .45) * t + rng.normal(0, NOISE, t.shape)).ravel())
        X = np.stack(X); isd = (X @ bd.T).max(1) > (X @ bb.T).max(1)
        ok[kind] = int((isd if kind == "drone" else ~isd).sum())
    k = sum(ok.values()); return dict(px=s, accuracy=k / (2 * n), ci=ci(k, 2 * n), drone_ok=ok["drone"] / n, bird_ok=ok["bird"] / n)
R["drone_vs_bird"] = [cls(s) for s in (1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12)]
json.dump(R, open("one_pixel_results.json", "w"), indent=1)

if __name__ == "__main__":
    print(json.dumps(R, indent=1))
