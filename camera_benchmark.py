
import time
import cv2
import sys

BACKENDS = [
    ("DirectShow", cv2.CAP_DSHOW),
    ("Media Foundation", cv2.CAP_MSMF),
]

CONFIGS = [
    ("MJPG 720p", "MJPG", 1280, 720),
    ("Default 720p", None, 1280, 720),
    ("MJPG 480p", "MJPG", 640, 480),
]

def benchmark(name, backend, fourcc, width, height):
    cap = cv2.VideoCapture(0, backend)

    if not cap.isOpened():
        print(f"{name}: FAILED TO OPEN")
        return

    if fourcc:
        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*fourcc)
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Warm-up
    for _ in range(10):
        cap.read()

    times = []

    for _ in range(40):
        start = time.perf_counter()
        ok, frame = cap.read()
        elapsed = time.perf_counter() - start

        if not ok:
            break

        times.append(elapsed)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if times:
        avg_ms = sum(times) / len(times) * 1000
        actual_fps = 1 / (sum(times) / len(times))

        print(f"\n{name}")
        print(f"Resolution: {actual_w}x{actual_h}")
        print(f"Reported FPS: {reported_fps}")
        print(f"Average read: {avg_ms:.1f} ms")
        print(f"Read throughput: {actual_fps:.1f} FPS")


if sys.platform == "win32":
    for backend_name, backend in BACKENDS:
        for label, fourcc, width, height in CONFIGS:
            benchmark(
                f"{backend_name} | {label}",
                backend,
                fourcc,
                width,
                height
            )
