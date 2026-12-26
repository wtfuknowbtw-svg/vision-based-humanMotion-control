"""Draws skeleton, status, FPS and per-landmark visibility."""
import cv2
import numpy as np
from mediapipe.tasks.python import vision

from motion.features import is_seen, missing_parts

NAMES = [p.name.lower() for p in vision.PoseLandmark]
EDGES = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]
GREEN, RED, WHITE = (0, 200, 0), (0, 0, 255), (255, 255, 255)
PANEL_W, ROW_H = 260, 18


def _text(img, text, pos, color=WHITE, scale=0.45, thick=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render(frame, landmarks, fps):
    """Return a new image: mirrored video on the left, landmark table on the right."""
    img = frame.copy()
    h, w = img.shape[:2]
    if landmarks:
        pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
        for a, b in EDGES:
            if is_seen(landmarks[a]) and is_seen(landmarks[b]):
                cv2.line(img, pts[a], pts[b], WHITE, 2)
        for p, lm in zip(pts, landmarks):
            cv2.circle(img, p, 4, GREEN if is_seen(lm) else RED, -1)

    # Mirror for display only; detection keeps true anatomical left/right.
    img = cv2.flip(img, 1)
    missing = missing_parts(landmarks)
    status = "FULL BODY VISIBLE" if not missing else "NOT FULLY VISIBLE"
    _text(img, f"FPS {fps:.1f}", (10, 30), scale=0.8, thick=2)
    _text(img, status, (10, 65), RED if missing else GREEN, 0.8, 2)
    if landmarks and missing:
        _text(img, "Missing: " + ", ".join(NAMES[i] for i in missing), (10, 92), RED)

    canvas = np.zeros((max(h, ROW_H * (len(NAMES) + 1)), w + PANEL_W, 3), np.uint8)
    canvas[:h, :w] = img
    for i, name in enumerate(NAMES):
        y = ROW_H * (i + 1)
        if landmarks:
            _text(canvas, f"{name:<18} {landmarks[i].visibility:.2f}", (w + 8, y),
                  GREEN if is_seen(landmarks[i]) else RED)
        else:
            _text(canvas, f"{name:<18} --", (w + 8, y), RED)
    return canvas
