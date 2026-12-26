"""MediaPipe Pose Landmarker (Tasks API). Turns a frame into 33 landmarks."""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")


def ensure_model(variant):
    """Download the model on first run. Needs internet once."""
    path = MODEL_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        print(f"Downloading {path.name} ...")
        part = path.with_suffix(".part")  # never leave a half-written model
        urllib.request.urlretrieve(URL.format(v=variant), part)
        part.replace(path)
    return path


class PoseDetector:
    def __init__(self, variant="full"):
        options = vision.PoseLandmarkerOptions(
            # Load as bytes: avoids native path problems on Windows.
            base_options=BaseOptions(model_asset_buffer=ensure_model(variant).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr, timestamp_ms):
        """Return the list of 33 landmarks, or None if nobody is found."""
        # VIDEO mode rejects timestamps that do not strictly increase.
        self._last_ms = max(timestamp_ms, self._last_ms + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, self._last_ms)
        return result.pose_landmarks[0] if result.pose_landmarks else None

    def close(self):
        self.landmarker.close()
