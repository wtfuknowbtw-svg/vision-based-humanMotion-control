
"""Translates movement states into keyboard key presses."""

STATE_KEYS = {
    "STANDING": frozenset(),
    "WALKING": frozenset({"w"}),
    "SPRINTING": frozenset({"w", "shift"}),
    "CROUCHING": frozenset({"ctrl"}),
    "LEANING_LEFT": frozenset({"a"}),
    "LEANING_RIGHT": frozenset({"d"}),
    "NO_BODY": frozenset(),
}

KEY_ORDER = ("w", "shift", "ctrl", "a", "d")


class PyAutoGuiBackend:
    def __init__(self):
        import pyautogui

        self._keyboard = pyautogui

    def keyDown(self, key):
        self._keyboard.keyDown(key)

    def keyUp(self, key):
        self._keyboard.keyUp(key)


class InputController:
    def __init__(self, backend=None):
        self.backend = (
            backend if backend is not None else PyAutoGuiBackend()
        )
        self.held_keys = set()
        self.enabled = True

    def enable(self):
        self.enabled = True

    def disable(self):
        self.release_all()
        self.enabled = False

    def emergency_stop(self):
        self.release_all()
        self.enabled = False

    def release_all(self):
        for key in self._ordered(self.held_keys):
            try:
                self.backend.keyUp(key)
            except Exception:
                pass
            self.held_keys.discard(key)

    def update(self, state):
        if not self.enabled:
            return False

        required = STATE_KEYS.get(state, frozenset())

        try:
            self._sync(required)
        except Exception:
            self._abort(required)
            return False

        return True

    def _sync(self, required):
        if not required:
            self.release_all()
            return

        for key in self._ordered(required - self.held_keys):
            self.backend.keyDown(key)
            self.held_keys.add(key)

        for key in self._ordered(self.held_keys - required):
            self.backend.keyUp(key)
            self.held_keys.discard(key)

    @staticmethod
    def _ordered(keys):
        return [key for key in KEY_ORDER if key in keys]

    def _abort(self, required):
        for key in self._ordered(set(self.held_keys) | set(required)):
            try:
                self.backend.keyUp(key)
            except Exception:
                pass

        self.held_keys.clear()
        self.enabled = False
