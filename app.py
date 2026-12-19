"""Rubik's Cube solver backend: OpenCV scanning, NumPy cube model, Kociemba solving."""
import base64, colorsys, random, sys
import cv2, numpy as np
try:
    import kociemba
except ImportError:  # Keep scanning and validation usable; explain the missing solver on solve requests.
    kociemba = None
from flask import Flask, jsonify, request
from scipy.optimize import linear_sum_assignment

app = Flask(__name__, static_folder="static", static_url_path="")
# Camera uploads are small; cap requests to avoid accidentally processing huge files.
app.config["MAX_CONTENT_LENGTH"] = 17 * 1024 * 1024
FACES = "URFDLB"
SOLVED = "".join(f * 9 for f in FACES)
AXIS = {"U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1), "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1)}


def geom(f, i):
    """(cubie position, outward normal) of facelet i of face f, in Kociemba's net orientation.
    x=right(R), y=up(U), z=toward viewer(F)."""
    r, c = divmod(i, 3)
    return {"U": ((c - 1, 1, r - 1), AXIS["U"]), "R": ((1, 1 - r, 1 - c), AXIS["R"]),
            "F": ((c - 1, 1 - r, 1), AXIS["F"]), "D": ((c - 1, -1, 1 - r), AXIS["D"]),
            "L": ((-1, 1 - r, c - 1), AXIS["L"]), "B": ((1 - c, 1 - r, -1), AXIS["B"])}[f]


LAYOUT = [geom(f, i) for f in FACES for i in range(9)]
INDEX = {(p, n): k for k, (p, n) in enumerate(LAYOUT)}


def rot_cw(v, a):
    """Rotate v a clockwise quarter turn (seen from outside) about outward axis a."""
    v, a = np.array(v), np.array(a)
    return tuple(int(x) for x in np.rint(-np.cross(a, v) + a * np.dot(a, v)))


PERM = {}
for _f in FACES:
    _a, _p = AXIS[_f], list(range(54))
    for j, (p, n) in enumerate(LAYOUT):
        if np.dot(p, _a) == 1:
            _p[INDEX[(rot_cw(p, _a), rot_cw(n, _a))]] = j
    PERM[_f] = np.array(_p)


def apply_move(state, mv):
    """state: numpy array of 54 letters. Supports X, X', X2."""
    turns = 2 if mv.endswith("2") else 3 if mv.endswith("'") else 1
    for _ in range(turns):
        state = state[PERM[mv[0]]]
    return state


def apply_moves(facelets, moves):
    s = np.array(list(facelets))
    for m in moves:
        s = apply_move(s, m)
    return "".join(s)


def is_solved(f):
    return all(len(set(f[9 * i:9 * i + 9])) == 1 for i in range(6))


# ---------------------------------------------------------------- scanning (OpenCV)
import time


def patch_color(img, cx, cy, d):
    """Mode-seeking colour of a patch: drops specular glare (even >50% area), dark seams, and outliers in Lab space."""
    h, w = img.shape[:2]
    patch = img[max(0, int(cy - d)):min(h, int(cy + d)), max(0, int(cx - d)):min(w, int(cx + d))].reshape(-1, 3)
    if len(patch) < 4:
        return [0, 0, 0], 99.0
    lab_p = cv2.cvtColor((patch.reshape(-1, 1, 3) / 255.0).astype(np.float32), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    chroma = np.hypot(lab_p[:, 1], lab_p[:, 2])
    if len(patch) >= 16:
        c80 = np.percentile(chroma, 80)
        l25 = np.percentile(lab_p[:, 0], 25)
        if c80 > 14:
            # Drop specular glare (bright + lower chroma than the sticker's 80th-percentile saturated pixels)
            not_glare = ~((lab_p[:, 0] > l25 + 14) & (chroma < 0.62 * c80))
            if not_glare.sum() >= 8:
                patch = patch[not_glare]
                lab_p = lab_p[not_glare]
        # Drop dark border / seam shadows when brighter pixels dominate
        l75 = np.percentile(lab_p[:, 0], 75)
        not_shadow = lab_p[:, 0] >= l75 - 24
        if not_shadow.sum() >= 8:
            patch = patch[not_shadow]
            lab_p = lab_p[not_shadow]
    keep = np.linalg.norm(lab_p - np.median(lab_p, axis=0), axis=1) < 14
    b, g, r = (patch[keep] if keep.sum() >= 10 else patch).mean(axis=0)
    return [int(r), int(g), int(b)], float(patch.std(axis=0).mean())


def sample_face(img, with_spread=False, g=0.78):
    """Fixed-guide fallback: img BGR; the 3x3 grid fills fraction g of the central square."""
    h, w = img.shape[:2]
    s = min(h, w)
    img = cv2.GaussianBlur(img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s], (5, 5), 0)
    g0, cell = (1 - g) / 2, g / 3
    out, spread = [], []
    for r in range(3):
        for c in range(3):
            rgb, sp = patch_color(img, (g0 + cell * (c + .5)) * s, (g0 + cell * (r + .5)) * s, cell * 0.23 * s)
            out.append(rgb); spread.append(sp)
    return (out, spread) if with_spread else out


# ---------------------------------------------------------------- vision primitives: Sobel, K-Means, HSV, Auto-Lighting
KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
KY = KX.T.copy()


def sobel(gray):
    """3x3 Gx / Gy convolution and gradient magnitude sqrt(Gx^2 + Gy^2)."""
    g = gray.astype(np.float32)
    gx, gy = cv2.filter2D(g, -1, KX), cv2.filter2D(g, -1, KY)
    return np.sqrt(gx ** 2 + gy ** 2)


def color_sobel(bgr):
    """Luminance + chromaticity gradient magnitude: separates stickerless tiles of equal brightness."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return np.maximum(sobel(lab[..., 0]), 1.25 * np.maximum(sobel(lab[..., 1]), sobel(lab[..., 2])))


def enhance_for_detection(bgr):
    """Adaptive local contrast boost on Lab L-channel so dim or unevenly lit cubes are cleanly detected."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[..., 0]
    p10, p50, p90 = np.percentile(l_ch, [10, 50, 90])
    clip = 2.6 if (p50 < 95 or (p90 - p10) > 110) else 1.6
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def auto_light_correct(img):
    """Low-light & uneven-shadow auto-correction for dark/noisy laptop webcams:
    1) bilateral denoise (cleans ISO grain without blurring sticker edges),
    2) scalar-luminance Retinex shadow equalization,
    3) hue-preserving luminance gamma lift (never clips single channels or shifts Red->Orange)."""
    H, W = img.shape[:2]
    f = img.astype(np.float32) / 255.0
    Y = 0.0722 * f[..., 0] + 0.7152 * f[..., 1] + 0.2126 * f[..., 2]
    p15, p50, p90 = [float(x) for x in np.percentile(Y, [15, 50, 90])]
    if p50 >= 0.38 and p90 >= 0.56 and (p90 - p15) <= 0.45:
        return img, False
    den = cv2.bilateralFilter(img, 5, 36, 36) if p50 < 0.42 else img
    fd = den.astype(np.float32)
    Yd = (0.0722 * fd[..., 0] + 0.7152 * fd[..., 1] + 0.2126 * fd[..., 2]) / 255.0
    sigma = max(12.0, 0.14 * max(H, W))
    Y_illum = cv2.GaussianBlur(Yd, (0, 0), sigma)
    Y_eq = 0.55 * Yd + 0.45 * (Yd * (max(p50, 0.12) / np.maximum(Y_illum, 0.06)))
    med_eq = float(np.median(Y_eq))
    gamma = float(np.clip(np.log(max(med_eq, 0.04)) / np.log(0.50), 1.0, 2.7)) if med_eq < 0.48 else 1.0
    Y_out = np.clip(Y_eq, 0.0, 1.0) ** (1.0 / gamma)
    scale = Y_out / np.maximum(Yd, 1e-4)
    out = fd * scale[..., None]
    mx = out.max(axis=2, keepdims=True)
    out = np.where(mx > 252.0, out * (252.0 / np.maximum(mx, 1.0)), out)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), True


def analyze_lighting(img, cells=None):
    """Summarize exposure/contrast so the UI can report lighting conditions and auto-adjustments."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_vals = lab[..., 0].astype(np.float32) * (100.0 / 255.0)
    if cells:
        cl = to_lab(cells)[:, 0]
        l_med = float(np.median(cl))
        l_span = float(np.percentile(cl, 90) - np.percentile(cl, 10))
    else:
        l_med = float(np.median(l_vals))
        l_span = float(np.percentile(l_vals, 90) - np.percentile(l_vals, 10))
    if l_med < 36:
        status = "dim"
    elif l_med > 86:
        status = "bright"
    elif l_span > 46:
        status = "uneven"
    else:
        status = "good"
    return {"status": status, "brightness": round(l_med, 1), "contrast": round(l_span, 1)}


def _white_balance_gains(white_rgb):
    """Bounded von Kries white-balance gains derived from a neutral white reference RGB."""
    r, g, b = [max(float(x), 12.0) for x in white_rgb]
    target = max(r, g, b, 180.0)
    gains = np.array([target / r, target / g, target / b], dtype=np.float32)
    # Normalize gain around mean=1.0 before exposure adjustment, and clamp to avoid noise amplification
    gains /= max(float(gains.mean()), 1e-6)
    return np.clip(gains, 0.70, 1.42)


def _estimate_frame_wb(img):
    """Estimate ambient white balance from bright, low-chroma regions, including dim/tinted whites."""
    small = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    lab = to_lab(rgb)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    # A warm/cool illuminant can push a neutral background above the old chroma limit,
    # while dim rooms can push it well below the old lightness limit. Set the lightness
    # threshold relative to this frame so a dim grey wall can still anchor white balance.
    light_gate = max(18.0, float(np.percentile(lab[:, 0], 80)) - 18.0)
    neutral = ((lab[:, 0] > light_gate) & (chroma < 38)
               & (np.abs(lab[:, 1]) < 32) & (np.abs(lab[:, 2]) < 36))
    neut = rgb[neutral]
    if len(neut) < 25:
        return None
    med = np.median(neut, axis=0)
    g = _white_balance_gains(med)
    # Blend 60% toward neutral estimate and keep bounded so background tints never over-correct.
    return np.clip(0.4 + 0.6 * g, 0.76, 1.30)


def auto_adjust_cells(cells, white_ref=None, img=None):
    """Hue-preserving auto white-balance + gamma exposure correction for colour display & live identification."""
    arr = np.array(cells, dtype=np.float32)
    gains = None
    if white_ref is not None:
        gains = _white_balance_gains(white_ref)
    else:
        lab = to_lab(np.clip(arr, 0, 255))
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        # White stickers can look fairly dark under a dim room or strongly warm/cool lighting.
        # Detect them by neutrality, not by an arbitrary high-lightness cutoff. The tight chroma
        # limit avoids treating yellow stickers as a white reference.
        neutrality = chroma / np.maximum(lab[:, 0], 1.0)
        cand = np.where((lab[:, 0] > 30) & (chroma < 50) & (np.abs(lab[:, 1]) < 40) & (neutrality < 0.82))[0]
        if len(cand):
            # Prefer the most neutral candidate; reject dim green/blue stickers when a white sticker is absent.
            best = cand[int(np.argmin(neutrality[cand]))]
            gains = _white_balance_gains(arr[best])
        elif img is not None:
            gains = _estimate_frame_wb(img)
    if gains is not None:
        arr = arr * gains[None, :]
        row_max = arr.max(axis=1, keepdims=True)
        arr = arr * np.where(row_max > 252.0, 252.0 / np.maximum(row_max, 1.0), 1.0)
    # Hue-preserving scalar-luminance gamma lift when dim (preserves exact R:G:B hue ratios!)
    Y = (0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]) / 255.0
    med_y = float(np.median(Y))
    if med_y < 0.46 and float(arr.max()) > 6:
        gamma = min(2.4, max(1.0, float(np.log(max(med_y, 0.04)) / np.log(0.50))))
        Y_out = np.clip(Y, 0.0, 1.0) ** (1.0 / gamma)
        scale = (Y_out / np.maximum(Y, 1e-4))[:, None]
        arr = arr * scale
        row_max = arr.max(axis=1, keepdims=True)
        arr = arr * np.where(row_max > 252.0, 252.0 / np.maximum(row_max, 1.0), 1.0)
    return np.clip(np.rint(arr), 0, 255).astype(int).tolist()


def edge_map(mag, thr=0):
    e8 = np.clip(mag / 4, 0, 255).astype(np.uint8)  # 4 = sum of |kernel weights| on one side
    t = float(thr) if thr > 0 else float(cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    return (e8 > t).astype(np.uint8) * 255, t


def kmeans_cluster(img, k, size=160):
    """Iterative K-Means on the RGB tensor. Returns label map, centroids (RGB), pixel counts."""
    h, w = img.shape[:2]
    sc = size / max(h, w)
    small = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    data = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(1)
    _, lab, cen = cv2.kmeans(data, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    return lab.reshape(small.shape[:2]), cen, np.bincount(lab.ravel(), minlength=k)


def hsv_mask(img, hue, tol):
    """Pixel-wise RGB->HSV; keep pixels within +-tol degrees of hue (circular), desaturate the rest."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dh = np.abs(hsv[..., 0].astype(np.int16) - int(hue / 2) % 180)
    mask = (np.minimum(dh, 180 - dh) <= tol / 2) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 50)
    bg = (cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.6).astype(np.uint8)
    return np.where(mask[..., None], img, bg), float(mask.mean() * 100)


def b64(img, q=80):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()


def find_grid(img):
    """Automatic cube finder: auto-corrects dark/uneven images first, then tries CLAHE + color-Sobel,
    adaptive seams, and border-closed passes."""
    corr, was_corr = auto_light_correct(img)
    raw = img if was_corr else None
    for f in (1.0, 0.6, 0.35):
        r = _find_grid(corr, f, mode="sobel", raw_img=raw)
        if r:
            return r
    r = _find_grid(corr, 1.0, mode="adapt", raw_img=raw)
    if r:
        return r
    return _find_grid(corr, 0.6, mode="sobel", close_border=True, raw_img=raw)


def _fit_homography_grid(matched, xy, pitch, W, H):
    """Fit a projective homography from canonical [0..3]^2 face coords to image coords when points span >= 2x2."""
    if len(matched) < 6:
        return None
    cols_u = {c for c, _ in matched}
    rows_u = {r for _, r in matched}
    if len(cols_u) < 2 or len(rows_u) < 2:
        return None
    src = np.float32([[c + 0.5, r + 0.5] for c, r in matched])
    dst = np.float32([xy[idx] for idx in matched.values()])
    H_mat, _ = cv2.findHomography(src, dst, 0)
    if H_mat is None or abs(np.linalg.det(H_mat[:2, :2])) < 1e-4:
        return None
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
    if float(np.linalg.norm(proj - dst, axis=1).max()) > 0.30 * pitch:
        return None
    outer = cv2.perspectiveTransform(np.float32([[0, 0], [3, 0], [3, 3], [0, 3]]).reshape(-1, 1, 2), H_mat).reshape(-1, 2)
    if not cv2.isContourConvex(np.rint(outer).astype(np.int32)):
        return None
    sides = [float(np.linalg.norm(outer[(k + 1) % 4] - outer[k])) for k in range(4)]
    if min(sides) < 1.9 * pitch or max(sides) > 5.0 * pitch or max(sides) / max(min(sides), 1e-3) > 2.2:
        return None
    if (outer[:, 0].min() < -0.25 * W or outer[:, 0].max() > 1.25 * W or
            outer[:, 1].min() < -0.25 * H or outer[:, 1].max() > 1.25 * H):
        return None
    return H_mat


def _find_grid(img, f=1.0, mode="sobel", close_border=False, raw_img=None):
    """Automatic cube finder. CLAHE + color-Sobel / adaptive seams -> enclosed square & split-bar regions ->
    local Lab colour-compactness test -> 3x3 lattice with perspective homography refinement. Returns None if not found."""
    H0, W0 = img.shape[:2]
    sc = min(1.0, 480 / max(H0, W0))
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img
    H, W = small.shape[:2]
    enh = enhance_for_detection(small)
    blur_enh = cv2.GaussianBlur(enh, (5, 5), 0)
    if mode == "adapt":
        gray = cv2.cvtColor(blur_enh, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 5)
    else:
        mag = color_sobel(blur_enh)
        edges, _ = edge_map(mag, edge_map(mag)[1] * f)
    free = cv2.bitwise_not(cv2.dilate(edges, np.ones((3, 3), np.uint8)))
    if close_border:
        free[0, :] = 0; free[-1, :] = 0; free[:, 0] = 0; free[:, -1] = 0
    cnts, _ = cv2.findContours(free, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lab_enh = cv2.cvtColor(blur_enh, cv2.COLOR_BGR2LAB).astype(np.float32)
    val = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)[..., 2]
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (0.0006 * H * W < a < 0.28 * H * W):
            continue
        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), ang = rect
        smin, smax = min(rw, rh), max(rw, rh)
        if smin < 5 or a / (rw * rh) < 0.68:
            continue
        aspect = smax / smin
        if aspect > 3.5:
            continue
        # Only allow large areas if they look like a merged 2x1 or 3x1 bar of stickers
        if aspect <= 1.58 and a > 0.11 * H * W:
            continue
        m = np.zeros((H, W), np.uint8); cv2.drawContours(m, [c], -1, 255, -1)
        iters = 1 if smin < 26 else 2
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=iters) > 0
        if m.sum() < 6:
            continue
        ab_std = float(lab_enh[m][:, 1:].std(axis=0).mean())
        if ab_std > 18.0 or val[m].mean() < 26:
            continue
        if aspect <= 1.58:
            cands.append((cx, cy, np.sqrt(a)))
        else:
            # Split merged 2x1 or 3x1 same-colour sticker bar along its long axis
            k_split = int(round(aspect))
            if k_split not in (2, 3) or abs(aspect - k_split) > 0.42:
                continue
            rad = np.radians(ang if rw >= rh else ang + 90.0)
            ux, uy = np.cos(rad), np.sin(rad)
            step_len = smax / k_split
            for s_idx in range(k_split):
                off = (s_idx - (k_split - 1) / 2.0) * step_len
                cands.append((cx + off * ux, cy + off * uy, smin))
    cands.sort(key=lambda c: -c[2]); uniq = []
    for c in cands:  # nested contours of one sticker -> keep one; never let a whole-cube outer contour suppress inner stickers
        if all(np.hypot(c[0] - u[0], c[1] - u[1]) > 0.5 * u[2] or c[2] < 0.5 * u[2] for u in uniq):
            uniq.append(c)
    cands = uniq
    if len(cands) < 6:
        return None
    P = np.array(cands); P = P[(P[:, 2] > .55 * np.median(P[:, 2])) & (P[:, 2] < 1.75 * np.median(P[:, 2]))]
    if len(P) < 6:
        return None
    xy = P[:, :2]
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(D, 1e9)
    pitch = float(np.median(D.min(axis=1)))
    vec = [xy[j] - xy[i] for i in range(len(P)) for j in range(len(P)) if i != j and D[i, j] < 1.5 * pitch]
    if not vec:
        return None
    th = np.angle(np.mean(np.exp(1j * 4 * np.arctan2([v[1] for v in vec], [v[0] for v in vec])))) / 4  # lattice angle mod 90deg
    e1, e2 = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    uv = np.c_[xy @ e1, xy @ e2]
    best = None
    for o in range(len(P)):
        q = (uv - uv[o]) / pitch; ij = np.rint(q); ok = np.abs(q - ij).max(axis=1) < 0.34
        cells = {}
        for n in np.where(ok)[0]:
            cells.setdefault((int(ij[n, 0]), int(ij[n, 1])), n)
        for i0 in range(-2, 1):
            for j0 in range(-2, 1):
                got = sum((i, j) in cells for i in range(i0, i0 + 3) for j in range(j0, j0 + 3))
                if best is None or got > best[0]:
                    best = (got, o, i0, j0, cells)
    got, o, i0, j0, cells = best
    if got < 6:
        return None
    matched = {(c, r): cells[(i0 + c, j0 + r)] for r in range(3) for c in range(3) if (i0 + c, j0 + r) in cells}
    H_mat = _fit_homography_grid(matched, xy, pitch, W, H)
    if H_mat is None:
        return None

    # Verify predicted cell sizes match detected sticker sizes and >=7/9 cells are locally compact colour patches
    med_sz = float(np.median(P[:, 2]))
    compact_cells = 0
    blur_corr = cv2.GaussianBlur(img, (5, 5), 0)
    blur_raw = cv2.GaussianBlur(raw_img, (5, 5), 0) if raw_img is not None else blur_corr
    cells_rgb, corr_rgb, spread, quads = [], [], [], []
    for r in range(3):
        for c in range(3):
            ctr = cv2.perspectiveTransform(np.float32([[[c + 0.5, r + 0.5]]]), H_mat)[0, 0]
            corners = cv2.perspectiveTransform(
                np.float32([[c + 0.05, r + 0.05], [c + 0.95, r + 0.05], [c + 0.95, r + 0.95], [c + 0.05, r + 0.95]]).reshape(-1, 1, 2),
                H_mat,
            ).reshape(-1, 2)
            cell_w = float(min(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[3] - corners[0])))
            if not (0.45 * med_sz <= cell_w <= 2.2 * med_sz):
                return None
            p_box = cv2.perspectiveTransform(
                np.float32([[c + 0.3, r + 0.3], [c + 0.7, r + 0.7]]).reshape(-1, 1, 2), H_mat
            ).reshape(-1, 2)
            x0, y0 = max(0, int(min(p_box[:, 0]))), max(0, int(min(p_box[:, 1])))
            x1, y1 = min(W, int(max(p_box[:, 0])) + 1), min(H, int(max(p_box[:, 1])) + 1)
            if x1 > x0 + 1 and y1 > y0 + 1:
                sub = lab_enh[y0:y1, x0:x1].reshape(-1, 3)
                if float(sub[:, 1:].std(axis=0).mean()) < 15.0 and float(sub[:, 0].std()) < 24.0 and val[y0:y1, x0:x1].mean() >= 24:
                    compact_cells += 1
            rad = max(3.0, 0.30 * cell_w / sc)
            rgb, sp = patch_color(blur_raw, ctr[0] / sc, ctr[1] / sc, rad)
            if raw_img is not None:
                crgb, _ = patch_color(blur_corr, ctr[0] / sc, ctr[1] / sc, rad)
            else:
                crgb = rgb
            cells_rgb.append(rgb); corr_rgb.append(crgb); spread.append(sp)
            quads.append([[float(p[0] / W), float(p[1] / H)] for p in corners])
    if compact_cells < 8:
        return None
    out = {"cells": cells_rgb, "noisy": [i for i, v in enumerate(spread) if v > 28], "quads": quads,
           "found": int(got), "angle": float(np.degrees(th))}
    if raw_img is not None:
        out["corrected_cells"] = corr_rgb
    return out


def to_lab(rgb):
    a = np.array(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def ciede2000(lab1, lab2, kL=1.5, kC=1.0, kH=1.0):
    """Vectorized CIEDE2000 perceptual colour distance between (N,3) and (M,3) Lab arrays."""
    L1, a1, b1 = lab1[:, 0:1], lab1[:, 1:2], lab1[:, 2:3]
    L2, a2, b2 = lab2[None, :, 0], lab2[None, :, 1], lab2[None, :, 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cbar7 = ((C1 + C2) * 0.5) ** 7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.where(C1p > 1e-6, np.degrees(np.arctan2(b1, a1p)) % 360.0, 0.0)
    h2p = np.where(C2p > 1e-6, np.degrees(np.arctan2(b2, a2p)) % 360.0, 0.0)
    dLp, dCp = L2 - L1, C2p - C1p
    prodC = C1p * C2p
    dh = h2p - h1p
    dhp = np.where(prodC <= 1e-6, 0.0, np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
    dHp = 2.0 * np.sqrt(prodC) * np.sin(np.radians(dhp * 0.5))
    Lbp, Cbp = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where(prodC <= 1e-6, hsum,
                   np.where(np.abs(dh) <= 180.0, 0.5 * hsum,
                            np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0))))
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hbp))
         + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = Cbp ** 7
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7))
    Lm50 = (Lbp - 50.0) ** 2
    SL = 1.0 + 0.015 * Lm50 / np.sqrt(20.0 + Lm50)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    tL, tC, tH = dLp / (kL * SL), dCp / (kC * SC), dHp / (kH * SH)
    return np.sqrt(np.maximum(0.0, tL ** 2 + tC ** 2 + tH ** 2 + RT * tC * tH))


STD_RGB = {"U": (240, 240, 240), "R": (200, 30, 40), "F": (0, 155, 72), "D": (255, 213, 0), "L": (255, 100, 0), "B": (0, 70, 173)}
STD_NAME = {"U": "White", "R": "Red", "F": "Green", "D": "Yellow", "L": "Orange", "B": "Blue"}
SIDE_INFO = {
    "U": {"label": "Top (White)", "top_hint": "Keep Blue at the top (Green at bottom)"},
    "R": {"label": "Right (Red)", "top_hint": "Keep White at the top"},
    "F": {"label": "Front (Green)", "top_hint": "Keep White at the top"},
    "D": {"label": "Bottom (Yellow)", "top_hint": "Keep Green at the top"},
    "L": {"label": "Left (Orange)", "top_hint": "Keep White at the top"},
    "B": {"label": "Back (Blue)", "top_hint": "Keep White at the top"},
}
STD_LAB = to_lab([STD_RGB[f] for f in FACES])


def color_name(rgb):
    """Perceptual Lab + HSV sticker label, with a dedicated red/orange/yellow hue boundary.

    HSV and Lab used to have overlapping cut-offs: a warm, saturated orange sticker could be
    called Red by HSV or Yellow by the broad Lab-yellow rule. Once the white-face reference has
    corrected the camera cast, CIE Lab hue is much more stable across exposure changes. The
    standard palette centres sit at roughly 32° (red), 52° (orange), and 94° (yellow), so the
    midpoint boundaries below leave a clear orange band between red and yellow.
    """
    L, a, b = to_lab([rgb])[0]
    C = float(np.hypot(a, b))
    h, sat, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb)); h *= 360
    lab_hue = float(np.degrees(np.arctan2(b, a)) % 360.0)

    if L < 14 and v < 0.18:
        return "Dark"
    if (C < 24 and L > 22) or (sat < 0.28 and L > 26) or (L > 68 and C < 42 and abs(a) < 18 and b > -25):
        return "White"
    if b < -14 or (195 <= h < 270 and (C >= 18 or sat >= 0.34)):
        return "Blue"

    # Classify the entire warm hue family on one Lab-hue scale. This comes before the
    # green rule because yellow can have a slightly negative Lab-a value under a cool cast.
    # It prevents the old HSV-red/Lab-yellow rules from disagreeing on orange stickers.
    if b > 15 and 20 <= lab_hue <= 130:
        if lab_hue < 42:
            return "Red"
        if lab_hue < 78:
            return "Orange"
        return "Yellow"

    if a < -14 or (80 <= h < 195):
        return "Green"

    # Low-chroma / heavily clipped fallback: use HSV only when Lab hue is not trustworthy.
    if h >= 340 or h < 10:
        return "Red"
    if 10 <= h < 40:
        return "Orange"
    if 40 <= h < 75:
        return "Yellow"
    return "Red" if h >= 270 else "Orange"


def identify_side(rgb_center):
    """Identify which standard cube side (U/R/F/D/L/B) a centre sticker RGB belongs to."""
    cname = color_name(rgb_center)
    for f in FACES:
        if STD_NAME[f] == cname:
            return {"letter": f, "color": cname, **SIDE_INFO[f]}
    # Fallback via CIEDE2000 to standard centres
    d = ciede2000(to_lab([rgb_center]), STD_LAB)[0]
    f = FACES[int(np.argmin(d))]
    return {"letter": f, "color": STD_NAME[f], **SIDE_INFO[f]}


def _wb_normalize_faces(faces_arr):
    """If one of the 6 face centres looks like neutral White, apply bounded white-balance across all 54 stickers."""
    c_rgb = faces_arr[:, 4, :].astype(np.float32)
    c_lab = to_lab(c_rgb)
    chroma = np.hypot(c_lab[:, 1], c_lab[:, 2])
    score = chroma / np.maximum(c_lab[:, 0], 1.0)
    cand = np.where((c_lab[:, 0] > 35) & (chroma < 36))[0]
    if not len(cand):
        return faces_arr
    w_idx = cand[int(np.argmin(score[cand]))]
    gains = _white_balance_gains(c_rgb[w_idx])
    return np.clip(faces_arr.astype(np.float32) * gains[None, None, :], 0, 255)


def classify(faces):
    """faces: 6x9 RGB in URFDLB order. Applies White-anchor white balance, then assigns the 48 edge/corner
    stickers using CIEDE2000 + Hungarian (8 per colour) with iterative centre refinement."""
    faces_arr = _wb_normalize_faces(np.array(faces, dtype=np.float32))
    lab = to_lab(faces_arr.reshape(-1, 3)).reshape(6, 9, 3)
    centers = lab[:, 4, :].copy()
    sep = min(float(ciede2000(centers[i:i + 1], centers[j:j + 1], kL=1.0)[0, 0]) for i in range(6) for j in range(i + 1, 6))
    idx = [(f, i) for f in range(6) for i in range(9) if i != 4]
    st = np.array([lab[f, i] for f, i in idx])

    for _ in range(3):
        d = ciede2000(st, centers, kL=1.5)
        rows, cols = linear_sum_assignment(np.repeat(d, 8, axis=1))
        asg = cols // 8
        centers = np.array([(2 * lab[k, 4] + st[asg == k].sum(axis=0)) / (2 + (asg == k).sum()) for k in range(6)])
    d = ciede2000(st, centers, kL=1.5)
    out = [[FACES[f] if i == 4 else None for i in range(9)] for f in range(6)]
    uncertain = []
    for r, c in zip(rows, cols):
        f, i = idx[r]; k = c // 8
        out[f][i] = FACES[k]
        srt = np.sort(d[r])
        if k != int(np.argmin(d[r])) or (srt[1] - d[r][k] < 6.5 and d[r][k] > srt[0] + 1e-6) or srt[1] - srt[0] < 6.5:
            uncertain.append(f * 9 + i)  # overridden by the 8-per-colour rule, or too close to call
    return "".join("".join(r) for r in out), sorted(set(uncertain)), sep


def match_faces_to_standard(faces):
    """Given 6 scanned faces in arbitrary order, match their centres to URFDLB via White-balanced CIEDE2000."""
    arr = np.array(faces, dtype=np.float32)
    arr_wb = _wb_normalize_faces(arr)
    c_lab = to_lab(arr_wb[:, 4, :])
    d = ciede2000(c_lab, STD_LAB, kL=1.2)
    rows, cols = linear_sum_assignment(d)
    ordered = [None] * 6
    order_map = [None] * 6
    for r, c in zip(rows, cols):
        ordered[c] = faces[r]
        order_map[c] = int(r)
    return ordered, order_map


def hexs(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


# ---------------------------------------------------------------- validation + solving + pre-solve check
KERR = {"1": "Each colour must appear exactly 9 times.",
        "2": "Some edge pieces are missing or duplicated - a sticker colour is wrong somewhere.",
        "3": "One edge piece is flipped. Either a scan is wrong, or two stickers of an edge are swapped.",
        "4": "Some corner pieces are missing or duplicated - a sticker colour is wrong somewhere.",
        "5": "One corner is twisted in place. Check the three stickers of each corner.",
        "6": "Two edges or two corners are swapped - physically impossible without taking the cube apart."}

# Precompute the 12 physical edge sticker-index pairs (for microsecond edge-validity filtering in /api/check)
_BY_POS = {}
for _k, (_p, _n) in enumerate(LAYOUT):
    _BY_POS.setdefault(_p, []).append(_k)
_EDGE_IDX = [tuple(ks) for _p, ks in _BY_POS.items() if len(ks) == 2]
_VALID_EDGE_SETS = {frozenset((FACES[a // 9], FACES[b // 9])) for a, b in _EDGE_IDX}
_ROT90_IDX = [6, 3, 0, 7, 4, 1, 8, 5, 2]


def _rotate_face_str(f, fi, turns):
    """Rotate face fi (0..5) by turns*90deg clockwise in the 54-char URFDLB string."""
    s = list(f)
    block = s[9 * fi:9 * fi + 9]
    for _ in range(turns % 4):
        block = [block[j] for j in _ROT90_IDX]
    s[9 * fi:9 * fi + 9] = block
    return "".join(s)


def _edges_ok(f):
    return {frozenset((f[a], f[b])) for a, b in _EDGE_IDX} == _VALID_EDGE_SETS


def validate(f):
    if len(f) != 54 or set(f) - set(FACES):
        return "Cube state must be 54 stickers using only U R F D L B."
    for i, ch in enumerate(FACES):
        if f[9 * i + 4] != ch:
            return f"Centre of face {ch} was changed; centres never move on a real cube."
    bad = [c for c in FACES if f.count(c) != 9]
    if bad:
        return "Colour count wrong for " + ", ".join(f"{c} ({f.count(c)})" for c in bad) + ". Each colour needs exactly 9 stickers."
    return None


IMPOSSIBLE = ("This arrangement cannot occur on a real cube (a twisted corner, flipped edge, swapped pieces "
              "or a misread sticker). Rescan the faces or correct stickers manually.")


def solve(f):
    err = validate(f)
    if err:
        return {"ok": False, "error": err}
    if is_solved(f):
        return {"ok": True, "moves": [], "verified": True}
    if kociemba is None:
        return {"ok": False, "error": "The cube solver dependency is missing. Run `python -m pip install -r requirements.txt` and restart the app."}
    try:
        sol = kociemba.solve(f)
    except ValueError:
        return {"ok": False, "error": IMPOSSIBLE}
    moves = sol.split()
    if not is_solved(apply_moves(f, moves)):  # independent NumPy check: the solver package can accept some impossible states
        return {"ok": False, "error": IMPOSSIBLE}
    return {"ok": True, "moves": moves, "verified": True}


def check_before_solve(f, uncertain=None, names=None):
    """Comprehensive pre-solve verification: validates counts, cube physics, and suggests 1-click fixes if invalid."""
    names = names or STD_NAME
    unc_set = set(uncertain or [])
    counts_ok = len(f) == 54 and all(f.count(c) == 9 for c in FACES)
    centres_ok = len(f) == 54 and all(f[9 * i + 4] == FACES[i] for i in range(6))
    checks = [
        {"label": "54 stickers captured", "ok": len(f) == 54},
        {"label": "All 6 centre colours unique", "ok": centres_ok},
        {"label": "Exactly 9 stickers of each colour", "ok": counts_ok},
    ]
    res = solve(f)
    if res["ok"]:
        checks.append({"label": "Physical edges, corners & parity valid", "ok": True})
        return {"ok": True, "ready": True, "moves_count": len(res["moves"]), "checks": checks, "suggestions": []}

    checks.append({"label": "Physical edges, corners & parity valid", "ok": False})
    suggestions = []
    # 1. If counts are off by exactly +1 / -1, test single-sticker colour fixes
    if centres_ok and not counts_ok:
        over = [c for c in FACES if f.count(c) > 9]
        under = [c for c in FACES if f.count(c) < 9]
        if len(over) == 1 and len(under) == 1 and f.count(over[0]) == 10 and f.count(under[0]) == 8:
            src_c, dst_c = over[0], under[0]
            cands = [k for k in range(54) if k % 9 != 4 and f[k] == src_c]
            cands.sort(key=lambda k: (0 if k in unc_set else 1))
            for k in cands:
                cand = f[:k] + dst_c + f[k + 1:]
                if _edges_ok(cand) and solve(cand)["ok"]:
                    fi, si = divmod(k, 9)
                    suggestions.append({
                        "type": "fix_sticker",
                        "label": f"Change sticker #{si + 1} on the {names[FACES[fi]]} side from {names[src_c]} to {names[dst_c]}",
                        "facelets": cand,
                    })
                    if len(suggestions) >= 3:
                        break
    # 2. If counts are valid, test if a single face was held sideways / upside down during scan
    if counts_ok and centres_ok:
        turn_words = {1: "90° clockwise", 2: "180°", 3: "90° counter-clockwise"}
        for fi in range(6):
            for rot in (1, 2, 3):
                cand = _rotate_face_str(f, fi, rot)
                if _edges_ok(cand) and solve(cand)["ok"]:
                    suggestions.append({
                        "type": "rotate_face",
                        "face": FACES[fi],
                        "turns": rot,
                        "label": f"Turn the {names[FACES[fi]]} side {turn_words[rot]} (looks scanned sideways)",
                        "facelets": cand,
                    })
        # 3. Also test swapping two uncertain stickers (e.g. Red/Orange on adjacent stickers)
        if not suggestions and 2 <= len(unc_set) <= 10:
            u_list = sorted(unc_set)
            for idx_a in range(len(u_list)):
                for idx_b in range(idx_a + 1, len(u_list)):
                    ka, kb = u_list[idx_a], u_list[idx_b]
                    if f[ka] == f[kb] or ka % 9 == 4 or kb % 9 == 4:
                        continue
                    s = list(f); s[ka], s[kb] = s[kb], s[ka]
                    cand = "".join(s)
                    if _edges_ok(cand) and solve(cand)["ok"]:
                        suggestions.append({
                            "type": "swap_stickers",
                            "label": f"Swap two low-confidence stickers ({names[f[ka]]} ↔ {names[f[kb]]})",
                            "facelets": cand,
                        })
                        if len(suggestions) >= 3:
                            break
                if len(suggestions) >= 3:
                    break
    return {"ok": False, "ready": False, "error": res["error"], "checks": checks, "suggestions": suggestions}



# ---------------------------------------------------------------- scan plan (staircase order, like Ruwix)
# Camera frame: x right, y up, z toward camera. M maps cube coords -> camera coords.
TILT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])   # face on TOP comes to the camera
TURN = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])   # face on the camera's RIGHT comes to the camera, top stays up
OPS = ["", "tilt", "turn", "tilt", "turn", "tilt"]


def scan_plan():
    """For each of 6 shots: the face letter, the physical op before it, and for each of the 9 image cells
    (row-major, unmirrored frame) the facelet index it belongs to - orientation is solved here, not by the user."""
    M, steps = np.eye(3, dtype=int), []
    for op in OPS:
        if op:
            M = (TILT if op == "tilt" else TURN) @ M
        n = tuple(int(x) for x in M.T @ np.array([0, 0, 1]))
        top_normal = tuple(int(x) for x in M.T @ np.array([0, 1, 0]))
        top_face = next(face for face, axis in AXIS.items() if tuple(axis) == top_normal)
        cells = [INDEX[(tuple(int(x) for x in M.T @ np.array([c - 1, 1 - r, 1])), n)] for r in range(3) for c in range(3)]
        steps.append({"letter": FACES[cells[4] // 9], "top": top_face, "op": op, "map": cells})
    return steps


@app.get("/api/plan")
def plan_route():
    return jsonify(scan_plan())

# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/layout")
def layout():
    return jsonify([{"p": p, "n": n} for p, n in LAYOUT])


NAME_TO_RGB = {STD_NAME[f]: list(STD_RGB[f]) for f in FACES}


def _enrich_detection(img, cols, white_ref=None, raw_cols=None):
    """Compute auto-adjusted colours, perceptual colour names, canonical display RGBs, side ID, and lighting info."""
    adj = auto_adjust_cells(cols, white_ref, img=img)
    cnames = [color_name(c) for c in adj]
    detected_rgb = [NAME_TO_RGB.get(n, adj[i]) for i, n in enumerate(cnames)]
    side = identify_side(adj[4])
    lighting = analyze_lighting(img, raw_cols or cols)
    return {"adjusted_cells": adj, "color_names": cnames, "detected_colors": detected_rgb, "side": side, "lighting": lighting}


def _json_body():
    """Return a JSON object, or None when the request body is missing or malformed."""
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else None


def _bad_request(message):
    return jsonify(ok=False, error=message), 400


def _rgb_value(value):
    """Check a single RGB triplet without allowing NaN/Inf or out-of-range values."""
    try:
        rgb = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if rgb.shape != (3,) or not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 255):
        return None
    return rgb


def _valid_faces(value):
    """Validate the six-by-nine RGB samples accepted by the classification endpoints."""
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    return arr.shape == (6, 9, 3) and bool(np.isfinite(arr).all()) and not bool(np.any(arr < 0) or np.any(arr > 255))


def _number(value, default, low, high, integer=False):
    try:
        v = int(float(value)) if integer else float(value)
    except (TypeError, ValueError, OverflowError):
        v = default
    if not np.isfinite(v):
        v = default
    return min(max(v, low), high)


def _decode(data):
    """Decode a base64 image safely; reject malformed and excessively large uploads."""
    if not isinstance(data, str) or not data:
        return None
    encoded = data.split(",", 1)[-1].strip()
    if not encoded or len(encoded) > 4 * ((12 * 1024 * 1024 + 2) // 3):
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
        if not raw or len(raw) > 12 * 1024 * 1024:
            return None
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, cv2.error):
        return None
    if img is None or img.ndim != 3 or img.shape[0] * img.shape[1] > 16_000_000:
        return None
    return img


@app.errorhandler(413)
def request_too_large(_error):
    body, _ = _bad_request("Image upload is too large. Use an image smaller than 12 MB.")
    return body, 413


@app.post("/api/scan")
def scan():
    j = _json_body()
    if not j:
        return _bad_request("Send a JSON object containing an image.")
    img = _decode(j.get("image"))
    if img is None:
        return _bad_request("Could not read the image. Upload a valid JPEG, PNG, or WebP image.")
    det = find_grid(img) if j.get("auto") else None
    if j.get("strict") and not det:
        return jsonify(ok=False, detected=False, error="Cube face not detected yet — hold any one side clearly in view.")
    if det:
        cols, spread = det["cells"], [99.0 if i in det["noisy"] else 0.0 for i in range(9)]
        corr_cols = det.get("corrected_cells", cols)
    else:
        g = _number(j.get("g", 0.78), 0.78, 0.4, 0.95)
        cols, spread = sample_face(img, True, g)
        corr_cols = cols
    white_ref = _rgb_value(j.get("white_ref"))
    extra = _enrich_detection(img, corr_cols, white_ref, raw_cols=cols)
    others = j.get("centers", [])
    try:
        other_centers = np.asarray(others, dtype=np.float32).reshape(-1, 3)
        if len(other_centers) > 6 or not np.isfinite(other_centers).all() or np.any(other_centers < 0) or np.any(other_centers > 255):
            other_centers = np.empty((0, 3), dtype=np.float32)
    except (TypeError, ValueError):
        other_centers = np.empty((0, 3), dtype=np.float32)
    dup = False
    if len(other_centers):
        if white_ref is not None:
            g_wb = _white_balance_gains(white_ref)
            cur_c = np.clip(np.array(cols[4], dtype=np.float32) * g_wb, 0, 255)
            oth_c = np.clip(other_centers * g_wb[None, :], 0, 255)
        else:
            cur_c = np.array(cols[4], dtype=np.float32)
            oth_c = other_centers
        # Lift shared scale if very dark so dark compression doesn't make Red/Orange look identical.
        peak = max(float(cur_c.max()), float(oth_c.max()), 20.0)
        if peak < 140.0:
            sc_l = min(3.0, 190.0 / peak)
            cur_c = np.clip(cur_c * sc_l, 0, 255)
            oth_c = np.clip(oth_c * sc_l, 0, 255)
        d_min = float(ciede2000(to_lab([cur_c]), to_lab(oth_c), kL=1.2).min())
        dup = d_min < 8.5
    return jsonify(ok=True, colors=cols, noisy=[i for i, v in enumerate(spread) if v > 28],
                   duplicate=bool(dup), detected=bool(det), **extra)


@app.post("/api/detect")
def detect():
    j = _json_body()
    if not j:
        return _bad_request("Send a JSON object containing an image.")
    img = _decode(j.get("image"))
    if img is None:
        return _bad_request("Could not read the image. Upload a valid JPEG, PNG, or WebP image.")
    det = find_grid(img)
    if not det:
        return jsonify(ok=False, lighting=analyze_lighting(img))
    extra = _enrich_detection(img, det.get("corrected_cells", det["cells"]), _rgb_value(j.get("white_ref")), raw_cols=det["cells"])
    return jsonify(ok=True, **det, **extra)


@app.post("/api/lab")
def lab_route():
    j = _json_body()
    if not j:
        return _bad_request("Send a JSON object containing an image.")
    img = _decode(j.get("image"))
    if img is None:
        return _bad_request("Could not read the image. Upload a valid JPEG, PNG, or WebP image.")
    h, w = img.shape[:2]
    sc = min(1.0, 320 / max(h, w))
    img = cv2.resize(img, None, fx=sc, fy=sc) if sc < 1 else img
    k = int(_number(j.get("k", 6), 6, 3, 8, integer=True))
    t = time.perf_counter(); lab, cen, cnt = kmeans_cluster(img, k)
    seg = cv2.resize(cv2.cvtColor(cen[lab].astype(np.uint8), cv2.COLOR_RGB2BGR), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    kms = (time.perf_counter() - t) * 1000
    cents = [{"rgb": [int(x) for x in cen[i]], "pct": round(100 * cnt[i] / cnt.sum(), 1)} for i in np.argsort(-cnt)]
    t = time.perf_counter(); edges, thr = edge_map(sobel(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)), _number(j.get("thr", 0), 0, 0, 255)); sms = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); hs, pct = hsv_mask(img, _number(j.get("hue", 20), 20, 0, 359), _number(j.get("tol", 25), 25, 0, 180)); hms = (time.perf_counter() - t) * 1000
    return jsonify(kmeans={"img": b64(seg), "centroids": cents, "ms": round(kms, 1)},
                   sobel={"img": b64(edges), "kx": KX.astype(int).tolist(), "ky": KY.astype(int).tolist(), "threshold": round(thr, 1), "ms": round(sms, 1)},
                   hsv={"img": b64(hs), "pct": round(pct, 1), "ms": round(hms, 1)})


@app.post("/api/classify")
def classify_route():
    j = _json_body()
    faces = j.get("faces") if j else None
    if not _valid_faces(faces):
        return _bad_request("Need exactly 6 faces with 9 RGB stickers each (values from 0 to 255).")
    fl, unc, sep = classify(faces)
    wb_faces = _wb_normalize_faces(np.array(faces, dtype=np.float32)).astype(int).tolist()
    palette = {FACES[i]: hexs(wb_faces[i][4]) for i in range(6)}
    names = {FACES[i]: color_name(wb_faces[i][4]) for i in range(6)}
    warn = "Two face centres look nearly identical - rescan with better lighting." if sep < 9.0 else None
    if not warn and len(set(names.values())) < 6:
        warn = "Two centres are both read as the same colour name (display only) - fine if the cube uses unusual colours, otherwise rescan."
    return jsonify(facelets=fl, uncertain=unc, palette=palette, names=names, warning=warn)


@app.post("/api/classify_auto")
def classify_auto_route():
    """Accept 6 scanned faces in arbitrary order, match each to its standard URFDLB face, and classify all 54 stickers."""
    j = _json_body()
    raw_faces = j.get("faces") if j else None
    if not _valid_faces(raw_faces):
        return _bad_request("Need exactly 6 faces with 9 RGB stickers each (values from 0 to 255).")
    ordered, order_map = match_faces_to_standard(raw_faces)
    fl, unc, sep = classify(ordered)
    wb_faces = _wb_normalize_faces(np.array(ordered, dtype=np.float32)).astype(int).tolist()
    names = {FACES[i]: STD_NAME[FACES[i]] for i in range(6)}
    palette = {FACES[i]: hexs(STD_RGB[FACES[i]]) if sep >= 9.0 else hexs(wb_faces[i][4]) for i in range(6)}
    warn = "Two face centres look nearly identical - rescan with better lighting." if sep < 9.0 else None
    return jsonify(ok=True, facelets=fl, uncertain=unc, palette=palette, names=names, warning=warn, assigned_order=order_map)


@app.post("/api/check")
def check_route():
    j = _json_body()
    facelets = j.get("facelets") if j else None
    if not isinstance(facelets, str):
        return _bad_request("Provide a 54-character facelet string using U, R, F, D, L, and B.")
    uncertain = j.get("uncertain", [])
    if not isinstance(uncertain, list):
        uncertain = []
    uncertain = [v for v in uncertain if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 54]
    names = j.get("names") if isinstance(j.get("names"), dict) else STD_NAME
    names = {f: str(names.get(f, STD_NAME[f])) for f in FACES}
    return jsonify(check_before_solve(facelets, uncertain, names))


@app.post("/api/solve")
def solve_route():
    j = _json_body()
    facelets = j.get("facelets") if j else None
    if not isinstance(facelets, str):
        return _bad_request("Provide a 54-character facelet string using U, R, F, D, L, and B.")
    return jsonify(solve(facelets))


@app.get("/api/scramble")
def scramble():
    mv, last = [], ""
    while len(mv) < 22:
        f = random.choice(FACES)
        if f != last:
            mv.append(f + random.choice(["", "'", "2"])); last = f
    return jsonify(facelets=apply_moves(SOLVED, mv), scramble=mv)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, ssl_context="adhoc" if "--https" in sys.argv else None)
