
"""Recognizes stable body movements."""

import time


class MovementRecognizer:
    def __init__(self):
        self.state = "STANDING"
        self.pending_state = None
        self.pending_frames = 0

        self.CROUCH_THRESHOLD = 0.18
        self.LEAN_THRESHOLD = 12.0
        self.REQUIRED_FRAMES = 5

        self.previous_step = None
        self.active_step = None
        self.step_count = 0
        self.last_step_time = None
        self.step_interval = None
        self.step_intervals = []
        self.cadence = 0.0
        self.STEP_THRESHOLD = 0.09
        self.STEP_TIMEOUT = 0.8
        self.MIN_STEPS = 3
        self.SPRINT_CADENCE = 2.5
        self.CADENCE_WINDOW = 3

    def _reset_steps(self):
        self.previous_step = None
        self.active_step = None
        self.step_count = 0
        self.last_step_time = None
        self.step_interval = None
        self.step_intervals = []
        self.cadence = 0.0

    def classify(self, features):
        if features is None:
            return "NO_BODY"

        if features["hip_drop"] > self.CROUCH_THRESHOLD:
            return "CROUCHING"

        if features["lean_deg"] > self.LEAN_THRESHOLD:
            return "LEANING_LEFT"

        if features["lean_deg"] < -self.LEAN_THRESHOLD:
            return "LEANING_RIGHT"

        return "STANDING"

    def detect_walking(self, features):
        if features is None:
            self._reset_steps()
            return False

        now = time.monotonic()

        if (
            self.last_step_time is not None
            and now - self.last_step_time >= self.STEP_TIMEOUT
        ):
            self.previous_step = None
            self.step_count = 0
            self.last_step_time = None
            self.step_interval = None
            self.step_intervals = []
            self.cadence = 0.0

        left = features.get("left_knee_lift", 0.0)
        right = features.get("right_knee_lift", 0.0)

        if left > self.STEP_THRESHOLD:
            current_step = "LEFT"
        elif right > self.STEP_THRESHOLD:
            current_step = "RIGHT"
        else:
            current_step = None

        if (
            current_step is not None
            and current_step != self.active_step
            and current_step != self.previous_step
        ):
            if self.last_step_time is not None:
                self.step_interval = now - self.last_step_time
                self.step_intervals.append(self.step_interval)
                self.step_intervals = self.step_intervals[
                    -self.CADENCE_WINDOW:
                ]
                average = sum(self.step_intervals) / len(
                    self.step_intervals
                )
                self.cadence = (
                    1.0 / average if average > 0 else float("inf")
                )

            self.step_count += 1
            self.previous_step = current_step
            self.last_step_time = now

        self.active_step = current_step

        return self.step_count >= self.MIN_STEPS

    def is_sprinting(self):
        return (
            self.step_count >= self.MIN_STEPS
            and self.cadence >= self.SPRINT_CADENCE
        )

    def gait_state(self):
        return "SPRINTING" if self.is_sprinting() else "WALKING"

    def update(self, features):
        if features is None:
            self.state = "NO_BODY"
            self.pending_state = None
            self.pending_frames = 0
            self.detect_walking(None)
            return self.state

        candidate = self.classify(features)
        sprinting = False

        if candidate == "STANDING" and self.detect_walking(features):
            candidate = "WALKING"
            sprinting = self.is_sprinting()

        if self._is_locomotion(candidate) and self._is_locomotion(self.state):
            self.state = "SPRINTING" if sprinting else "WALKING"
            self.pending_state = None
            self.pending_frames = 0
            return self.state

        if candidate == self.state:
            self.pending_state = None
            self.pending_frames = 0
            return self.state

        if candidate == self.pending_state:
            self.pending_frames += 1
        else:
            self.pending_state = candidate
            self.pending_frames = 1

        if self.pending_frames >= self.REQUIRED_FRAMES:
            self.state = (
                self.gait_state() if candidate == "WALKING" else candidate
            )
            self.pending_state = None
            self.pending_frames = 0

        return self.state

    @staticmethod
    def _is_locomotion(state):
        return state in ("WALKING", "SPRINTING")
