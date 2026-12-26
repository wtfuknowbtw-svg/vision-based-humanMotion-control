
"""Collects a neutral standing pose for movement comparison."""

from statistics import median

from motion.features import measure


class BodyCalibration:
    def __init__(self, samples_required=60):
        self.samples_required = samples_required
        self.samples = []
        self.baseline = None

    @property
    def progress(self):
        return min(
            100,
            int(len(self.samples) / self.samples_required * 100)
        )

    @property
    def complete(self):
        return self.baseline is not None

    def add(self, landmarks, aspect=16 / 9):
        """Collect one valid body measurement."""

        if self.complete:
            return True

        current = measure(landmarks, aspect)

        if current is None:
            return False

        self.samples.append(current)

        if len(self.samples) >= self.samples_required:
            self.baseline = {
                "shoulders": tuple(
                    median(sample["shoulders"][i] for sample in self.samples)
                    for i in range(2)
                ),
                "hips": tuple(
                    median(sample["hips"][i] for sample in self.samples)
                    for i in range(2)
                ),
                "left_knee": median(
                    sample["left_knee"] for sample in self.samples
                ),
                "right_knee": median(
                    sample["right_knee"] for sample in self.samples
                ),
            }

        return self.complete

    def reset(self):
        self.samples.clear()
        self.baseline = None
