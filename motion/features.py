"""Pure functions on landmarks. No camera or MediaPipe imports."""

# Head, shoulders, hips, knees, ankles.
FULL_BODY = (0, 11, 12, 23, 24, 25, 26, 27, 28)
MIN_VISIBILITY = 0.5


def is_seen(lm, threshold=MIN_VISIBILITY):
    """Confident AND inside the frame (the model also guesses off-screen points)."""
    return lm.visibility >= threshold and 0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0


def missing_parts(landmarks):
    """Indices of required landmarks that are not visible."""
    if not landmarks:
        return list(FULL_BODY)
    return [i for i in FULL_BODY if not is_seen(landmarks[i])]
