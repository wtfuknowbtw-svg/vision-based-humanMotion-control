import unittest
from types import SimpleNamespace as LM

from motion.features import FULL_BODY, missing_parts


def body():
    return [LM(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]


class MissingParts(unittest.TestCase):
    def test_full_body(self):
        self.assertEqual(missing_parts(body()), [])

    def test_nobody(self):
        self.assertEqual(missing_parts(None), list(FULL_BODY))

    def test_low_confidence_ankle(self):
        lms = body()
        lms[27].visibility = 0.2
        self.assertEqual(missing_parts(lms), [27])

    def test_off_screen_ankle(self):
        lms = body()
        lms[28].y = 1.1
        self.assertEqual(missing_parts(lms), [28])


if __name__ == "__main__":
    unittest.main()
