
"""Recognizes stable body movements from normalized measurements."""


class MovementRecognizer:
    def __init__(self):
        self.state = "STANDING"
        self.pending_state = None
        self.pending_frames = 0

        self.CROUCH_THRESHOLD = 0.18
        self.LEAN_THRESHOLD = 12.0
        self.REQUIRED_FRAMES = 5

    def classify(self, features):
        """Classify one frame of movement measurements."""

        if features is None:
            return "NO_BODY"

        if features["hip_drop"] > self.CROUCH_THRESHOLD:
            return "CROUCHING"

        if features["lean_deg"] > self.LEAN_THRESHOLD:
            return "LEANING_LEFT"

        if features["lean_deg"] < -self.LEAN_THRESHOLD:
            return "LEANING_RIGHT"

        return "STANDING"

    def update(self, features):
        """Require consecutive frames before changing state."""

        if features is None:
            self.state = "NO_BODY"
            self.pending_state = None
            self.pending_frames = 0
            return self.state

        candidate = self.classify(features)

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
            self.state = candidate
            self.pending_state = None
            self.pending_frames = 0

        return self.state
