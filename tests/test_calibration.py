
import unittest
from types import SimpleNamespace

from motion.calibration import BodyCalibration


def make_landmarks():
    """Create 33 synthetic visible landmarks."""
    landmarks = [
        SimpleNamespace(x=0.5, y=0.5, visibility=1.0)
        for _ in range(33)
    ]

    positions = {
        11: (0.40, 0.25),
        12: (0.60, 0.25),
        23: (0.44, 0.55),
        24: (0.56, 0.55),
        25: (0.43, 0.75),
        26: (0.57, 0.75),
        27: (0.42, 0.95),
        28: (0.58, 0.95),
    }

    for index, (x, y) in positions.items():
        landmarks[index].x = x
        landmarks[index].y = y

    return landmarks


class TestBodyCalibration(unittest.TestCase):

    def test_calibration_completes_after_required_samples(self):
        calibration = BodyCalibration(samples_required=5)

        for _ in range(4):
            self.assertFalse(calibration.add(make_landmarks()))

        self.assertTrue(calibration.add(make_landmarks()))
        self.assertTrue(calibration.complete)
        
def test_baseline_values(self):
    calibration = BodyCalibration(samples_required=3)

    for _ in range(3):
        calibration.add(make_landmarks())

    self.assertAlmostEqual(
        calibration.baseline["shoulders"][1], 0.25
    )
    self.assertAlmostEqual(
        calibration.baseline["hips"][1], 0.55
    )
    self.assertAlmostEqual(
        calibration.baseline["left_knee"], 0.75
    )
    self.assertAlmostEqual(
        calibration.baseline["right_knee"], 0.75
    )
    def test_reset(self):
        calibration = BodyCalibration(samples_required=2)

        for _ in range(2):
            calibration.add(make_landmarks())

        calibration.reset()

        self.assertFalse(calibration.complete)
        self.assertEqual(calibration.progress, 0)


if __name__ == "__main__":
    unittest.main()
