# Rubik's Cube Solver

A local web app that scans a physical 3×3 Rubik's Cube, identifies sticker colours, validates the cube state, calculates a solution, and walks through the moves with a 3D cube.

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer (only needed for the optional 3D engine test)
- An internet connection when loading the page for the first time, because the browser loads Three.js from jsDelivr

## Run on Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

The server binds to `0.0.0.0:5000` so it can also be reached from another device on the same network. Browser camera access requires a secure context: use `localhost` or HTTPS. `python app.py --https` enables a temporary self-signed HTTPS certificate for local testing; a phone may require you to accept the certificate first. Uploading photos works when camera access is unavailable.

## Scanning the cube

The default scan is guided and manual. Show these faces in order, following the on-screen rotation and top-face instructions:

1. Green / Front
2. White / Top
3. Red / Right
4. Blue / Back
5. Yellow / Bottom
6. Orange / Left

The camera previews the face and sticker colours, but **does not capture automatically**. Press **Capture now** (or Space) to save the current side. For the most reliable colour reading, avoid glare and keep a white sticker visible in the first scan when possible; after the White / Top face is captured, its actual colour is used as the white-balance reference for later sides. Red, Orange, and Yellow are separated using a single calibrated CIE Lab hue scale, avoiding conflicting HSV/Lab cut-offs that could label warm-lit Orange as Red. You can enable **Scan sides in any order** when you prefer free-order scanning.

## Tests

Run the Python tests from this folder after installing `requirements.txt`:

```bash
python test_api_validation.py
python test_color_accuracy.py
python test_vision.py
python test_improvements.py
python test_backend.py
python test_e2e.py
```

`test_backend.py` also regenerates `vectors.json` with fresh solver test vectors. To test the browser-side 3D cube engine, install its dependency and run the test after `test_backend.py`:

```bash
npm install
npm run test:cube
```

## Troubleshooting

- **`ModuleNotFoundError`**: activate the virtual environment and run `python -m pip install -r requirements.txt` again.
- **Camera is blocked**: allow camera access in the browser, use `localhost`/HTTPS, or choose **Upload photos**.
- **Three.js does not load**: check the internet connection or the jsDelivr CDN request in the browser console.
- **Cube not detected**: keep the requested face fully visible, avoid strong reflections, and try a brighter area. Press **Capture now** only after the live outline and side label look correct; the centre-capture fallback remains available when automatic grid detection fails.

## Project layout

- `app.py` — Flask API, vision pipeline, cube-state validation, and Kociemba solver integration
- `static/index.html` — web interface and camera workflow
- `static/cubecore.js` — Three.js 3D cube model and move playback
- `test_*.py` — backend, vision, validation, and end-to-end tests
- `test_cube.mjs` — 3D cube state and animation test
