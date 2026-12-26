
import unittest
from unittest.mock import patch

from motion.recognizer import MovementRecognizer


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestMovementRecognizer(unittest.TestCase):

    def setUp(self):
        self.recognizer = MovementRecognizer()

    def features(self, left=0.0, right=0.0, hip_drop=0.0, lean_deg=0.0):
        return {
            "hip_drop": hip_drop,
            "lean_deg": lean_deg,
            "left_knee_lift": left,
            "right_knee_lift": right,
        }

    def walk(self, recognizer, clock, step_interval=0.6):
        state = recognizer.state
        for side in ["LEFT", None, "RIGHT", None] * 3:
            clock.advance(step_interval / 2)
            state = recognizer.update(self.features(
                left=0.2 if side == "LEFT" else 0.0,
                right=0.2 if side == "RIGHT" else 0.0,
            ))
        return state

    def march_frames(
        self, recognizer, clock, intervals, frame_interval=0.1,
        states=None
    ):
        state = recognizer.state
        side = "LEFT"
        for interval in intervals:
            frames = max(1, round(interval / frame_interval))
            for frame in range(frames):
                clock.advance(frame_interval)
                state = recognizer.update(self.features(
                    left=0.2 if frame == 0 and side == "LEFT" else 0.0,
                    right=0.2 if frame == 0 and side == "RIGHT" else 0.0,
                ))
                if states is not None:
                    states.append(state)
            side = "RIGHT" if side == "LEFT" else "LEFT"
        return state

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
            "lean_deg": -18.0,
        })
        self.assertEqual(result, "LEANING_RIGHT")

    def test_leaning_left(self):
        result = self.recognizer.classify({
            "hip_drop": 0.0,
            "lean_deg": 18.0,
        })
        self.assertEqual(result, "LEANING_LEFT")

    def test_missing_body_resets_state(self):
        self.recognizer.state = "CROUCHING"

        result = self.recognizer.update(None)

        self.assertEqual(result, "NO_BODY")
        self.assertIsNone(self.recognizer.previous_step)
        self.assertIsNone(self.recognizer.active_step)
        self.assertEqual(self.recognizer.step_count, 0)
        self.assertIsNone(self.recognizer.last_step_time)

    def test_walking_starts_after_alternating_knee_lifts(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            self.walk(self.recognizer, clock)

        self.assertEqual(self.recognizer.state, "WALKING")

    def test_realistic_walking_frames_start_walking(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.march_frames(
                self.recognizer, clock, [0.6] * 5
            )

        self.assertEqual(state, "WALKING")

    def test_realistic_sprinting_frames_start_sprinting(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.march_frames(
                self.recognizer, clock, [0.2] * 6
            )

        self.assertEqual(state, "SPRINTING")

    def test_realistic_sprint_slows_to_walking(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.march_frames(
                self.recognizer, clock, [0.2] * 6
            )
            self.assertEqual(state, "SPRINTING")

            state = self.march_frames(
                self.recognizer, clock, [0.6] * 5
            )

        self.assertEqual(state, "WALKING")

    def test_single_fast_step_does_not_trigger_sprinting(self):
        clock = FakeClock()
        states = []
        with patch("motion.recognizer.time.monotonic", new=clock):
            final = self.march_frames(
                self.recognizer,
                clock,
                [0.6, 0.6, 0.6, 0.2, 0.6, 0.6, 0.6],
                states=states,
            )

        self.assertNotIn("SPRINTING", states)
        self.assertEqual(final, "WALKING")

    def test_walking_starts_with_jittery_cadence_around_sprint_threshold(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.march_frames(
                self.recognizer,
                clock,
                [0.3, 0.45] * 8,
                frame_interval=0.15,
            )

        self.assertIn(state, ("WALKING", "SPRINTING"))

    def test_realistic_walking_stops_after_timeout(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            self.march_frames(self.recognizer, clock, [0.6] * 5)
            self.assertEqual(self.recognizer.state, "WALKING")

            for _ in range(20):
                clock.advance(0.1)
                state = self.recognizer.update(self.features())

        self.assertEqual(state, "STANDING")
        self.assertIsNone(self.recognizer.previous_step)
        self.assertEqual(self.recognizer.step_count, 0)
        self.assertIsNone(self.recognizer.last_step_time)

    def test_sprinting_starts_after_fast_alternating_steps(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.walk(self.recognizer, clock, step_interval=0.2)

        self.assertEqual(state, "SPRINTING")

    def test_sprinting_slows_to_walking(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            state = self.walk(self.recognizer, clock, step_interval=0.2)
            self.assertEqual(state, "SPRINTING")

            state = self.walk(self.recognizer, clock, step_interval=0.6)

        self.assertEqual(state, "WALKING")

    def test_walking_stops_after_timeout(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            self.walk(self.recognizer, clock)
            self.assertEqual(self.recognizer.state, "WALKING")

            for _ in range(20):
                clock.advance(0.1)
                state = self.recognizer.update(self.features())

        self.assertEqual(state, "STANDING")
        self.assertIsNone(self.recognizer.previous_step)
        self.assertEqual(self.recognizer.step_count, 0)
        self.assertIsNone(self.recognizer.last_step_time)

    def test_holding_one_knee_up_does_not_walk(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            for _ in range(40):
                clock.advance(0.1)
                state = self.recognizer.update(self.features(left=0.2))
                self.assertEqual(state, "STANDING")

        self.assertLessEqual(self.recognizer.step_count, 1)

    def test_repeated_same_knee_does_not_walk(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            for _ in range(10):
                for left in (0.2, 0.0):
                    clock.advance(0.1)
                    state = self.recognizer.update(self.features(left=left))
                    self.assertEqual(state, "STANDING")

        self.assertEqual(self.recognizer.step_count, 1)

    def test_missing_body_clears_walking_state(self):
        clock = FakeClock()
        with patch("motion.recognizer.time.monotonic", new=clock):
            self.walk(self.recognizer, clock)
            self.assertEqual(self.recognizer.state, "WALKING")

            result = self.recognizer.update(None)

        self.assertEqual(result, "NO_BODY")
        self.assertEqual(self.recognizer.step_count, 0)
        self.assertIsNone(self.recognizer.previous_step)
        self.assertIsNone(self.recognizer.last_step_time)

    def test_leaning_left_after_consecutive_frames(self):
        for _ in range(5):
            result = self.recognizer.update(self.features(lean_deg=18.0))

        self.assertEqual(result, "LEANING_LEFT")

    def test_leaning_right_after_consecutive_frames(self):
        for _ in range(5):
            result = self.recognizer.update(self.features(lean_deg=-18.0))

        self.assertEqual(result, "LEANING_RIGHT")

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
