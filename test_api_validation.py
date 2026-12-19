"""Regression tests for malformed API payloads and clamped vision-lab controls."""
import base64

import cv2
import numpy as np

import app as A

client = A.app.test_client()


def expect_bad_request(path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 400, (path, response.status_code, response.get_data(as_text=True))
    body = response.get_json()
    assert body and body.get("ok") is False and body.get("error"), (path, body)


# Missing bodies, malformed images, and incorrectly shaped colour samples must not raise 500s.
expect_bad_request("/api/scan", {})
expect_bad_request("/api/scan", {"image": "not-base64"})
expect_bad_request("/api/detect", {"image": "not-base64"})
expect_bad_request("/api/lab", {"image": "not-base64"})
expect_bad_request("/api/classify", {"faces": []})
expect_bad_request("/api/classify_auto", {"faces": [[[0, 0, 0]]]})
expect_bad_request("/api/check", {})
expect_bad_request("/api/solve", {"facelets": None})

# The lab safely clamps bad control values and still processes a valid image.
image = np.full((96, 128, 3), (45, 120, 210), dtype=np.uint8)
ok, encoded = cv2.imencode(".jpg", image)
assert ok
payload = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
response = client.post("/api/lab", json={"image": payload, "k": "bad", "thr": "bad", "hue": "bad", "tol": "bad"})
assert response.status_code == 200, response.get_json()
result = response.get_json()
assert set(result) == {"kmeans", "sobel", "hsv"}
assert 3 <= len(result["kmeans"]["centroids"]) <= 8

# A valid image can still use the fixed-guide scan path when automatic grid finding is off.
response = client.post("/api/scan", json={"image": payload, "auto": False, "g": "invalid"})
assert response.status_code == 200, response.get_json()
result = response.get_json()
assert result["ok"] and len(result["colors"]) == 9

# If kociemba is not installed, a valid unsolved state returns a useful setup message
# rather than preventing the whole application from importing.
if A.kociemba is None:
    scrambled = A.apply_moves(A.SOLVED, ["R", "U", "F'"])
    response = client.post("/api/solve", json={"facelets": scrambled})
    body = response.get_json()
    assert response.status_code == 200 and not body["ok"] and "requirements.txt" in body["error"]

print("API validation and malformed-payload regression tests: OK")
