
"""Webcam capture using Media Foundation on Windows."""

import sys
import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720):

        backend = (
            cv2.CAP_MSMF
            if sys.platform == "win32"
            else cv2.CAP_ANY
        )

        self.cap = cv2.VideoCapture(index, backend)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Cannot open webcam {index}. "
                "Close other camera apps or try --camera 1."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        print("Camera backend: Media Foundation")
        print(
            f"Resolution: "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        )
        print(f"Reported FPS: {self.cap.get(cv2.CAP_PROP_FPS)}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()
