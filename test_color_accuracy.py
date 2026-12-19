"""Regression tests for camera white balance and Rubik sticker colour names."""
import numpy as np
import app as A


def test_standard_palette_names():
    for face in A.FACES:
        assert A.color_name(A.STD_RGB[face]) == A.STD_NAME[face]


def test_tinted_dim_faces_with_visible_white_sticker():
    rng = np.random.default_rng(20261214)
    palette = [A.STD_RGB[face] for face in A.FACES]
    labels = [A.STD_NAME[face] for face in A.FACES]

    # Each sample is a plausible scrambled 3x3 face. Ensure at least one white sticker
    # is visible so the detector can calibrate the ambient colour cast from it.
    for _ in range(180):
        picks = rng.integers(0, 6, size=9)
        if 0 not in picks:
            picks[int(rng.integers(0, 9))] = 0
        gain = float(rng.uniform(0.35, 1.20))
        tint = rng.uniform(0.80, 1.20, size=3)
        cells = np.array([
            np.clip(np.asarray(palette[i], dtype=np.float32) * gain * tint, 0, 255).astype(int)
            for i in picks
        ])

        adjusted = A.auto_adjust_cells(cells.tolist())
        actual = [A.color_name(rgb) for rgb in adjusted]
        expected = [labels[i] for i in picks]
        assert actual == expected, {
            "gain": gain,
            "tint": tint.tolist(),
            "expected": expected,
            "actual": actual,
            "adjusted": adjusted,
        }


def test_raw_white_reference_recovers_warm_and_cool_casts():
    rng = np.random.default_rng(20261215)
    palette = [A.STD_RGB[face] for face in A.FACES]
    expected = [A.STD_NAME[face] for face in A.FACES]

    for _ in range(80):
        gain = float(rng.uniform(0.35, 1.20))
        tint = rng.uniform(0.80, 1.20, size=3)
        cells = np.array([
            np.clip(np.asarray(rgb, dtype=np.float32) * gain * tint, 0, 255).astype(int)
            for rgb in palette
        ])
        adjusted = A.auto_adjust_cells(cells.tolist(), white_ref=cells[0].tolist())
        assert [A.color_name(rgb) for rgb in adjusted] == expected


def test_guided_scan_sequence_names_both_front_and_top_faces():
    plan = A.scan_plan()
    assert [step["letter"] for step in plan] == list("FURBDL")
    assert [step["top"] for step in plan] == list("UBBLLU")


def test_dim_neutral_background_calibrates_faces_without_white_sticker():
    rng = np.random.default_rng(20261216)
    non_white_faces = ["R", "F", "D", "L", "B"]
    for _ in range(80):
        picks = rng.integers(0, len(non_white_faces), size=9)
        gain = float(rng.uniform(0.35, 1.20))
        tint = rng.uniform(0.80, 1.20, size=3)
        cells = np.array([
            np.clip(np.asarray(A.STD_RGB[non_white_faces[i]], dtype=np.float32) * gain * tint, 0, 255).astype(int)
            for i in picks
        ])
        # Simulate a softly lit neutral wall in the camera background. The image is BGR for OpenCV.
        background = np.clip(
            np.ones((120, 120, 3), dtype=np.float32) * 170 * gain * tint
            + rng.normal(0, 2, (120, 120, 3)), 0, 255
        ).astype(np.uint8)
        adjusted = A.auto_adjust_cells(cells.tolist(), img=background[:, :, ::-1].copy())
        actual = [A.color_name(rgb) for rgb in adjusted]
        expected = [A.STD_NAME[non_white_faces[i]] for i in picks]
        assert actual == expected, {
            "gain": gain,
            "tint": tint.tolist(),
            "expected": expected,
            "actual": actual,
        }


def test_red_orange_separation_under_camera_color_casts():
    """Red and orange stay distinct after a calibrated white-balance correction."""
    rng = np.random.default_rng(20261217)
    for face in ("R", "L"):
        base = np.asarray(A.STD_RGB[face], dtype=np.float32)
        expected = A.STD_NAME[face]
        for _ in range(180):
            gain = float(rng.uniform(0.25, 1.30))
            tint = rng.uniform(0.65, 1.35, size=3)
            sample = np.clip(base * gain * tint + rng.normal(0, 2.0, size=3), 0, 255).astype(int)
            # The guided scan stores the White face first, so this is the same neutral anchor
            # the live scan API receives when it evaluates later Red and Orange faces.
            white_ref = np.clip( np.array([240.0, 240.0, 240.0]) * gain * tint, 0, 255).astype(int)
            adjusted = A.auto_adjust_cells([sample.tolist()], white_ref=white_ref.tolist())[0]
            assert A.color_name(adjusted) == expected, {
                "face": face,
                "sample": sample.tolist(),
                "white_ref": white_ref.tolist(),
                "adjusted": adjusted,
                "detected": A.color_name(adjusted),
            }
            assert A.identify_side(adjusted)["letter"] == face


def test_orange_does_not_bleed_into_red_or_yellow_at_boundary_samples():
    # These represent common webcam outcomes: dark orange, warm-lit orange, and a bright
    # orange sample whose HSV hue has drifted toward yellow after channel clipping.
    samples = {
        "Red": ([200, 30, 40], [220, 55, 25]),
        "Orange": ([255, 100, 0], [171, 66, 0], [252, 155, 0], [255, 156, 0], [252, 65, 0], [252, 59, 0], [252, 47, 0]),
        "Yellow": ([255, 213, 0], [252, 252, 0]),
    }
    for expected, values in samples.items():
        for rgb in values:
            assert A.color_name(rgb) == expected, (rgb, expected, A.color_name(rgb))
