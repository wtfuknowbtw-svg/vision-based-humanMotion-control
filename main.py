
"""Phase 2: Live pose tracking and body calibration."""

import argparse
import time

import cv2

from interface.debug_view import render
from vision.camera import Camera
from vision.pose_detector import PoseDetector
from motion.calibration import BodyCalibration

WINDOW = "Project 007 - Body Calibration (ESC to quit)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    args = ap.parse_args()

    detector = PoseDetector(args.model)
    camera = None
    calibration = BodyCalibration(samples_required=60)

    try:
        camera = Camera(args.camera)

        fps, prev = 0.0, time.perf_counter()

        while True:
            frame = camera.read()

            if frame is None:
                print("Webcam stopped returning frames.")
                break

            landmarks = detector.detect(
                frame,
                time.monotonic_ns() // 1_000_000
            )

            calibration.add(landmarks)

            now = time.perf_counter()
            inst = 1.0 / max(now - prev, 1e-6)
            prev = now
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

            display = render(frame, landmarks, fps)

            if calibration.complete:
                cv2.putText(
                    display,
                    "CALIBRATION COMPLETE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"Baseline: {calibration.baseline}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1
                )

            else:
                cv2.putText(
                    display,
                    f"CALIBRATING: {calibration.progress}%",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    "Stand straight and keep your full body visible",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

            cv2.imshow(WINDOW, display)

            if cv2.waitKey(1) & 0xFF == 27:
                break

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        if camera:
            camera.release()

        detector.close()
        cv2.destroyAllWindows()

    if calibration.complete:
        print("\nCalibration successful!")
        print("Your neutral body baseline:")
        for key, value in calibration.baseline.items():
            print(f"{key}: {value:.4f}")
    else:
        print("\nCalibration was not completed.")


if __name__ == "__main__":
    main()
