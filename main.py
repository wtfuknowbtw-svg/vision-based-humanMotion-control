"""Phase 1: live full-body pose tracking. Sends NO game input."""
import argparse
import time

import cv2

from interface.debug_view import render
from vision.camera import Camera
from vision.pose_detector import PoseDetector

WINDOW = "Project 007 - Pose Tracking (ESC to quit)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    args = ap.parse_args()

    detector = PoseDetector(args.model)
    camera = None
    try:
        camera = Camera(args.camera)
        fps, prev = 0.0, time.perf_counter()
        while True:
            frame = camera.read()
            if frame is None:
                print("Webcam stopped returning frames.")
                break
            landmarks = detector.detect(frame, time.monotonic_ns() // 1_000_000)
            now = time.perf_counter()
            inst = 1.0 / max(now - prev, 1e-6)
            prev = now
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            cv2.imshow(WINDOW, render(frame, landmarks, fps))
            if cv2.waitKey(1) & 0xFF == 27:
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if camera:
            camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
