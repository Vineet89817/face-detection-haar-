# Face Detection System with Haar Cascade Classifier

Real-time face and eye localization engine built with Python and OpenCV's Viola-Jones Haar Cascade classifiers.

## Features
- **Live Webcam Detection:** Real-time bounding boxes, face counter, and FPS overlay.
- **Static Image Inference:** Detect faces on any `.jpg` or `.png` image and export annotated output.
- **Optional Eye ROI Detection (`--eyes`):** Nested eye detection inside each detected face region.
- **Snapshot Capture:** Press `s` during webcam mode to save snapshots, or `q` to quit.

## Quick Setup (macOS / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python face_detector.py --eyes
```
