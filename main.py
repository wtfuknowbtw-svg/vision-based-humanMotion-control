
"""Phase 3: Live body movement recognition."""

import argparse
import time

import cv2

from vision.camera import Camera
from vision.pose_detector import PoseDetector
from interface.debug_view import render
from motion.calibration import BodyCalibration
from motion.features import measure, movement
from motion.recognizer import MovementRecognizer

WINDOW = "Project 007 - Movement Recognition"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--model",
        choices=["lite", "full", "heavy"],
        default="lite"
    )
    args = parser.parse_args()

    detector = PoseDetector(args.model)
    camera = None

    calibration = BodyCalibration(samples_required=60)
    recognizer = MovementRecognizer()

    fps = 0.0
    previous_time = time.perf_counter()

    try:
        camera = Camera(args.camera)

        while True:
            frame = camera.read()

            if frame is None:
                print("Webcam stopped returning frames.")
                break

            height, width = frame.shape[:2]
            aspect = width / height

            landmarks = detector.detect(
                frame,
                time.monotonic_ns() // 1_000_000
            )

            if not calibration.complete:
                calibration.add(landmarks, aspect)

                state = "CALIBRATING"
                details = f"Progress: {calibration.progress}%"

            else:
                current = measure(landmarks, aspect)

                if current is None:
                    recognizer.update(None)
                    state = "BODY NOT VISIBLE"
                    details = "Move back into camera view"
                else:
                    features = movement(
                        current,
                        calibration.baseline
                    )

                    state = recognizer.update(features)
                    details = (
                            f"Hip drop: {features['hip_drop']:.3f}  "
                            f"Lean: {features['lean_deg']:.1f} deg  "
                            f"Threshold: 0.18"
                    )

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now

            fps = (
                instant_fps if fps == 0
                else 0.9 * fps + 0.1 * instant_fps
            )

            display = render(frame, landmarks, fps)

            cv2.putText(
                display,
                f"STATE: {state}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                details,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.imshow(WINDOW, display)

            if cv2.waitKey(1) & 0xFF == 27:
                break

            if cv2.getWindowProperty(
                WINDOW, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        if camera:
            camera.release()

        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
