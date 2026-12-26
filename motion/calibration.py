
"""Learns the user's neutral standing position."""

from statistics import median
from motion.features import is_seen

REQUIRED = (11, 12, 23, 24, 25, 26, 27, 28)


class BodyCalibration:
    def __init__(self, samples_required=60):
        self.samples_required = samples_required
        self.samples = []
        self.baseline = None

    @property
    def progress(self):
        return min(100, int(
            len(self.samples) / self.samples_required * 100
        ))

    @property
    def complete(self):
        return self.baseline is not None

    def add(self, landmarks):
        """Collect one valid neutral-pose frame."""

        if self.complete or not landmarks:
            return self.complete

        if not all(is_seen(landmarks[i]) for i in REQUIRED):
            return False

        sample = {
            "shoulder_y": (landmarks[11].y + landmarks[12].y) / 2,
            "hip_y": (landmarks[23].y + landmarks[24].y) / 2,
            "knee_y": (landmarks[25].y + landmarks[26].y) / 2,
            "ankle_y": (landmarks[27].y + landmarks[28].y) / 2,
            "shoulder_width": abs(landmarks[11].x - landmarks[12].x),
            "hip_width": abs(landmarks[23].x - landmarks[24].x),
        }

        self.samples.append(sample)

        if len(self.samples) >= self.samples_required:
            self.baseline = {
                key: median(s[key] for s in self.samples)
                for key in sample
            }

        return self.complete

    def reset(self):
        self.samples.clear()
        self.baseline = None
