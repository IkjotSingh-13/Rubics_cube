"""Tests for enclosure-free vision, stickerless detection, auto-lighting, side ID, and pre-solve checks."""
import base64, random, cv2, numpy as np, app as A

random.seed(42)
np.random.seed(42)
STD = A.STD_RGB
c = A.app.test_client()


def enc(im):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im)[1]).decode()


def offcenter_scene(f9, dx=0, dy=0, p=48, ang=0, persp=0.04, gain=1.0, tint=(1.0, 1.0, 1.0), stickerless=False):
    S = 520
    im = np.full((S, S, 3), [75, 85, 95], np.uint8)
    c0x, c0y = S // 2 + dx, S // 2 + dy
    half = int(1.55 * p)
    if not stickerless:
        cv2.rectangle(im, (c0x - half, c0y - half), (c0x + half, c0y + half), (18, 18, 20), -1)
    ctr = []
    for i, ch in enumerate(f9):
        row, col = divmod(i, 3)
        x, y = c0x + (col - 1) * p, c0y + (row - 1) * p
        ctr.append((x, y))
        h = int((0.48 if stickerless else 0.43) * p)
        rgb = np.clip(np.array(STD[ch]) * gain * np.array(tint), 0, 255)
        cv2.rectangle(im, (x - h, y - h), (x + h, y + h), tuple(int(v) for v in rgb[::-1]), -1)
        if stickerless:
            # thin bevel line between tiles
            cv2.rectangle(im, (x - h, y - h), (x + h, y + h), (40, 40, 40), 1)
    M = cv2.getRotationMatrix2D((c0x, c0y), ang, 1.0)
    M3 = np.vstack([M, [0, 0, 1]])
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    dst = src + np.float32(np.random.uniform(-persp, persp, (4, 2))) * S
    Pm = cv2.getPerspectiveTransform(src, dst) @ M3
    out = cv2.warpPerspective(im, Pm, (S, S), borderMode=cv2.BORDER_REPLICATE)
    pts = cv2.perspectiveTransform(np.float32(ctr).reshape(-1, 1, 2), Pm).reshape(-1, 2)
    return out, pts


# 1. Off-center, perspective, dim & stickerless detection (no enclosure!)
ok_off = 0
for t in range(30):
    f9 = [random.choice(A.FACES) for _ in range(9)]
    dx, dy = random.randint(-95, 95), random.randint(-95, 95)
    p = random.randint(36, 62)
    stickerless = (t % 2 == 1)
    gain = random.uniform(0.48, 1.05)
    im, pts = offcenter_scene(f9, dx=dx, dy=dy, p=p, ang=random.uniform(-28, 28), persp=0.04, gain=gain, stickerless=stickerless)
    r = A.find_grid(im)
    if r is None:
        continue
    q = np.array(r["quads"]).mean(axis=1) * 520
    if np.linalg.norm(q - pts, axis=1).max() / p < 0.30:
        ok_off += 1
print(f"off-center + stickerless + dim auto-detect: {ok_off}/30")
assert ok_off >= 26, f"Expected >=26/30 off-center detections, got {ok_off}"

# 2. Strict mode rejects empty cluttered frame (no silent background read)
blank = np.random.randint(80, 160, (320, 320, 3), np.uint8)
strict_res = c.post("/api/scan", json={"image": enc(blank), "auto": True, "strict": True}).json
assert not strict_res["ok"] and not strict_res["detected"], strict_res
print("strict mode rejects non-cube frame: OK")

# 3. Auto-lighting + arbitrary scan order -> classify_auto -> check -> solve
for label, tint in [("warm", (1.05, 0.84, 0.62)), ("cool", (0.74, 0.92, 1.12))]:
    sc = [random.choice(A.FACES) + random.choice(["", "'", "2"]) for _ in range(22)]
    f = A.apply_moves(A.SOLVED, sc)
    faces = []
    for fi in range(6):
        im, _ = offcenter_scene(f[9 * fi:9 * fi + 9], dx=random.randint(-40, 40), dy=random.randint(-40, 40),
                                gain=random.uniform(0.65, 1.05), tint=tint)
        res = c.post("/api/scan", json={"image": enc(im), "auto": True, "strict": True}).json
        assert res["ok"] and res["detected"], (label, fi, res)
        assert res["side"]["letter"] == A.FACES[fi], (label, fi, res["side"])
        faces.append(res["colors"])
    # Shuffle order of scanned faces and test /api/classify_auto
    shuffled = faces[:]
    random.shuffle(shuffled)
    cl = c.post("/api/classify_auto", json={"faces": shuffled}).json
    assert cl["ok"] and cl["facelets"] == f, (label, cl)
    chk = c.post("/api/check", json={"facelets": cl["facelets"], "uncertain": cl["uncertain"], "names": cl["names"]}).json
    assert chk["ok"] and chk["ready"], chk
    sol = c.post("/api/solve", json={"facelets": cl["facelets"]}).json
    assert sol["ok"] and A.is_solved(A.apply_moves(f, sol["moves"]))
    print(f"arbitrary-order scan + {label} tint + auto-WB + classify_auto + check + solve: OK")

# 4. Pre-solve check detects sideways-scanned face & suggests exact fix
f_valid = A.apply_moves(A.SOLVED, ["R", "U", "F'", "L2", "D"])
f_rot = A._rotate_face_str(f_valid, 2, 1)  # rotate Front face 90 deg CW
chk_rot = c.post("/api/check", json={"facelets": f_rot}).json
assert not chk_rot["ok"] and not chk_rot["ready"]
assert any(s["type"] == "rotate_face" and s["facelets"] == f_valid for s in chk_rot["suggestions"]), chk_rot
print("pre-solve check detects sideways face & offers 1-click fix: OK")

# 5. Pre-solve check detects 1 wrong sticker count & suggests fix
f_bad1 = list(f_valid)
wrong_idx = next(k for k in range(54) if k % 9 != 4 and f_bad1[k] == "U")
f_bad1[wrong_idx] = "R"
chk_st = c.post("/api/check", json={"facelets": "".join(f_bad1), "uncertain": [wrong_idx]}).json
assert not chk_st["ok"] and any(s["type"] == "fix_sticker" and s["facelets"] == f_valid for s in chk_st["suggestions"]), chk_st
print("pre-solve check detects single misread sticker & offers 1-click fix: OK")

# 6. Stickerless merged bars (3x1 same colour), center brand logo, and tightly cropped border-touching face
merged_im, _ = offcenter_scene(list("RRRRRRFFF"), dx=20, dy=-15, p=52, stickerless=True, gain=0.85)
cv2.circle(merged_im, (280, 245), 9, (255, 255, 255), -1)  # brand logo on center sticker
assert A.find_grid(merged_im) is not None, "Failed on stickerless merged bars + center logo"
cropped_im = merged_im[245 - 82:245 + 82, 280 - 82:280 + 82]  # tightly cropped touching image borders
assert A.find_grid(cropped_im) is not None, "Failed on tightly cropped border-touching cube"
print("stickerless merged bars + center logo + tightly cropped border-touching cube: OK")

# 7. Red vs Orange under warm lighting is NOT falsely flagged as duplicate, while same face IS flagged
red_im, _ = offcenter_scene(list("FRUBRDFRU"), gain=0.72, tint=(1.05, 0.84, 0.62))
org_im, _ = offcenter_scene(list("FRUBLDFRU"), gain=0.72, tint=(1.05, 0.84, 0.62))
r_red = c.post("/api/scan", json={"image": enc(red_im), "auto": True, "strict": True}).json
r_org = c.post("/api/scan", json={"image": enc(org_im), "auto": True, "strict": True, "centers": [r_red["colors"][4]]}).json
r_dup = c.post("/api/scan", json={"image": enc(red_im), "auto": True, "strict": True, "centers": [r_red["colors"][4]]}).json
assert r_red["ok"] and r_org["ok"] and not r_org["duplicate"], ("Red vs Orange falsely flagged dup", r_org)
assert r_dup["duplicate"], "Same face not flagged as duplicate"
print("warm-light Red vs Orange non-duplicate + same-face duplicate check: OK")

# 8. Heavy flash glare on a sticker + hue-preserving dim auto-adjustment + detected_colors live output
glare_im, g_pts = offcenter_scene(list("RLUDFBRLU"), gain=0.45)
# Draw a white glare spot over top-left Red sticker center
cv2.circle(glare_im, tuple(np.rint(g_pts[0]).astype(int)), 11, (255, 255, 255), -1)
det_g = c.post("/api/detect", json={"image": enc(glare_im)}).json
assert det_g["ok"] and det_g["color_names"][0] == "Red" and len(det_g["detected_colors"]) == 9, det_g
assert det_g["color_names"][1] == "Orange" and det_g["color_names"][2] == "White", det_g["color_names"]
print("flash glare rejection + hue-preserving dim boost + live detected_colors: OK")

# 9. Ultra-dark noisy cheap laptop webcam simulation (gain=0.25, uneven shadow gradient, monitor blue tint, ISO grain)
dark_sc = ["R", "U'", "F2", "L", "D'", "B2", "R'", "U2"]
f_dark = A.apply_moves(A.SOLVED, dark_sc)
dark_faces = []
yy, xx = np.mgrid[0:520, 0:520]
shadow_grad = (0.65 + 0.65 * (1.0 - (xx + yy) / 1040.0))[..., None]
for fi in range(6):
    base_im, _ = offcenter_scene(f_dark[9 * fi:9 * fi + 9], dx=random.randint(-30, 30), dy=random.randint(-30, 30),
                                 gain=0.26, tint=(0.84, 0.95, 1.15))
    # Simulate 5-frame burst averaging over noisy dark frames (like captureBurst in browser)
    frames = [np.clip(base_im.astype(np.float32) * shadow_grad + np.random.normal(0, 10, base_im.shape), 0, 255) for _ in range(5)]
    burst_im = np.clip(np.mean(frames, axis=0), 0, 255).astype(np.uint8)
    res = c.post("/api/scan", json={"image": enc(burst_im), "auto": True, "strict": True}).json
    assert res["ok"] and res["detected"], (fi, res)
    assert res["side"]["letter"] == A.FACES[fi], (fi, res["side"])
    dark_faces.append(res["adjusted_cells"])
cl_d = c.post("/api/classify_auto", json={"faces": dark_faces}).json
assert cl_d["ok"] and cl_d["facelets"] == f_dark, cl_d
chk_d = c.post("/api/check", json={"facelets": cl_d["facelets"], "uncertain": cl_d["uncertain"], "names": cl_d["names"]}).json
assert chk_d["ok"] and chk_d["ready"], chk_d
print("ultra-dark (gain=0.26) + shadow gradient + ISO noise + monitor tint -> classify_auto & check: OK")

