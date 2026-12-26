
import unittest

from motion.recognizer import MovementRecognizer


class TestMovementRecognizer(unittest.TestCase):

    def setUp(self):
        self.recognizer = MovementRecognizer()

    def test_neutral(self):
        result = self.recognizer.classify({
            "hip_drop": 0.0,
            "lean_deg": 0.0,
        })
        self.assertEqual(result, "STANDING")

    def test_crouching(self):
        result = self.recognizer.classify({
            "hip_drop": 0.25,
            "lean_deg": 0.0,
        })
        self.assertEqual(result, "CROUCHING")

    def test_leaning_right(self):
        result = self.recognizer.classify({
            "hip_drop": 0.0,
            "lean_deg": 18.0,
        })
        self.assertEqual(result, "LEANING_RIGHT")

    def test_leaning_left(self):
        result = self.recognizer.classify({
            "hip_drop": 0.0,
            "lean_deg": -18.0,
        })
        self.assertEqual(result, "LEANING_LEFT")

    def test_missing_body_resets_state(self):
        self.recognizer.state = "CROUCHING"

        result = self.recognizer.update(None)

        self.assertEqual(result, "NO_BODY")

    def test_requires_consecutive_frames(self):
        for _ in range(4):
            self.recognizer.update({
                "hip_drop": 0.25,
                "lean_deg": 0.0,
            })

        self.assertEqual(self.recognizer.state, "STANDING")

        self.recognizer.update({
            "hip_drop": 0.25,
            "lean_deg": 0.0,
        })

        self.assertEqual(self.recognizer.state, "CROUCHING")


if __name__ == "__main__":
    unittest.main()
