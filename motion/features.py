
"""Pure functions for extracting body movement measurements."""

import math

FULL_BODY = (0, 11, 12, 23, 24, 25, 26, 27, 28)
REQUIRED = (11, 12, 23, 24, 25, 26, 27, 28)

MIN_VISIBILITY = 0.5


def is_seen(lm, threshold=MIN_VISIBILITY):
    """Check landmark confidence and frame boundaries."""
    return (
        lm.visibility >= threshold
        and 0.0 <= lm.x <= 1.0
        and 0.0 <= lm.y <= 1.0
    )


def missing_parts(landmarks):
    """Return indices of missing required landmarks."""
    if not landmarks:
        return list(FULL_BODY)

    return [
        i for i in FULL_BODY
        if not is_seen(landmarks[i])
    ]


def measure(lms, aspect=16 / 9):
    """Measure body positions in aspect-corrected coordinates."""

    if not lms:
        return None

    if any(not is_seen(lms[i]) for i in REQUIRED):
        return None

    def mid(a, b):
        return (
            (lms[a].x + lms[b].x) / 2 * aspect,
            (lms[a].y + lms[b].y) / 2
        )

    return {
        "shoulders": mid(11, 12),
        "hips": mid(23, 24),
        "left_knee": lms[25].y,
        "right_knee": lms[26].y,
    }


def movement(now, neutral):
    """Calculate movement relative to the neutral body position."""

    if now is None or neutral is None:
        return None

    scale = math.dist(
        neutral["shoulders"],
        neutral["hips"]
    )

    if scale < 1e-6:
        return None

    def shift(key):
        return (now[key][0] - neutral[key][0]) / scale

    def drop(key):
        return (now[key][1] - neutral[key][1]) / scale

    def lean(position):
        return math.degrees(math.atan2(
            position["shoulders"][0] - position["hips"][0],
            position["hips"][1] - position["shoulders"][1]
        ))

    return {
        "hip_shift": shift("hips"),
        "hip_drop": drop("hips"),
        "shoulder_shift": shift("shoulders"),
        "shoulder_drop": drop("shoulders"),
        "left_knee_lift": (
            neutral["left_knee"] - now["left_knee"]
        ) / scale,
        "right_knee_lift": (
            neutral["right_knee"] - now["right_knee"]
        ) / scale,
        "lean_deg": lean(now) - lean(neutral),
    }
