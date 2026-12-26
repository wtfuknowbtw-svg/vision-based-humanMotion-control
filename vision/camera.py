"""Webcam capture. Returns raw, unmirrored BGR frames."""
import sys

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720):
        # DirectShow opens much faster than the default backend on Windows.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open webcam {index}. Close other camera apps or try --camera 1.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()
