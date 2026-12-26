
import unittest

from motion.features import movement


class TestMovement(unittest.TestCase):

    def setUp(self):
        self.neutral = {
            "shoulders": (0.89, 0.25),
            "hips": (0.89, 0.55),
            "left_knee": 0.75,
            "right_knee": 0.75,
        }

    def test_neutral_position(self):
        result = movement(self.neutral, self.neutral)

        self.assertAlmostEqual(result["hip_shift"], 0)
        self.assertAlmostEqual(result["hip_drop"], 0)
        self.assertAlmostEqual(result["lean_deg"], 0)

    def test_horizontal_hip_movement(self):
        now = self.neutral.copy()
        now["hips"] = (0.99, 0.55)

        result = movement(now, self.neutral)

        self.assertGreater(result["hip_shift"], 0)

    def test_crouch_changes_hip_and_knee_positions(self):
        now = self.neutral.copy()
        now["hips"] = (0.89, 0.65)
        now["left_knee"] = 0.80
        now["right_knee"] = 0.80

        result = movement(now, self.neutral)

        self.assertGreater(result["hip_drop"], 0)
        self.assertLess(result["left_knee_lift"], 0)


if __name__ == "__main__":
    unittest.main()
