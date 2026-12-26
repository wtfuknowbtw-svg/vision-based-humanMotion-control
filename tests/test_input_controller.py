
import unittest

from input.controller import InputController


class MockKeyboard:
    def __init__(self):
        self.down_calls = []
        self.up_calls = []
        self.pressed = set()

    def keyDown(self, key):
        self.down_calls.append(key)
        self.pressed.add(key)

    def keyUp(self, key):
        self.up_calls.append(key)
        self.pressed.discard(key)


class FailingKeyboard(MockKeyboard):
    def keyDown(self, key):
        if key == "shift":
            raise RuntimeError("keyDown failed")
        super().keyDown(key)


class TestInputController(unittest.TestCase):

    def setUp(self):
        self.keyboard = MockKeyboard()
        self.controller = InputController(backend=self.keyboard)

    def test_walking_presses_w(self):
        self.controller.update("WALKING")

        self.assertEqual(self.keyboard.down_calls, ["w"])
        self.assertEqual(self.keyboard.pressed, {"w"})

    def test_sprinting_holds_w_and_shift(self):
        self.controller.update("SPRINTING")

        self.assertEqual(self.keyboard.down_calls, ["w", "shift"])
        self.assertEqual(self.keyboard.pressed, {"w", "shift"})

    def test_walking_to_sprinting_only_presses_shift(self):
        self.controller.update("WALKING")
        self.keyboard.down_calls.clear()
        self.keyboard.up_calls.clear()

        self.controller.update("SPRINTING")

        self.assertEqual(self.keyboard.down_calls, ["shift"])
        self.assertEqual(self.keyboard.up_calls, [])
        self.assertEqual(self.keyboard.pressed, {"w", "shift"})

    def test_sprinting_to_standing_releases_both_keys(self):
        self.controller.update("SPRINTING")
        self.keyboard.down_calls.clear()

        self.controller.update("STANDING")

        self.assertEqual(self.keyboard.down_calls, [])
        self.assertEqual(
            self.keyboard.up_calls, ["w", "shift"]
        )
        self.assertEqual(self.keyboard.pressed, set())
        self.assertEqual(self.controller.held_keys, set())

    def test_crouching_presses_ctrl(self):
        self.controller.update("CROUCHING")

        self.assertEqual(self.keyboard.down_calls, ["ctrl"])
        self.assertEqual(self.keyboard.pressed, {"ctrl"})

    def test_leaning_left_presses_a(self):
        self.controller.update("LEANING_LEFT")

        self.assertEqual(self.keyboard.down_calls, ["a"])
        self.assertEqual(self.keyboard.pressed, {"a"})

    def test_leaning_right_presses_d(self):
        self.controller.update("LEANING_RIGHT")

        self.assertEqual(self.keyboard.down_calls, ["d"])
        self.assertEqual(self.keyboard.pressed, {"d"})

    def test_no_body_releases_all_keys(self):
        self.controller.update("SPRINTING")

        self.controller.update("NO_BODY")

        self.assertEqual(self.keyboard.pressed, set())
        self.assertEqual(self.controller.held_keys, set())

    def test_repeated_state_sends_no_extra_keydown(self):
        for _ in range(5):
            self.controller.update("WALKING")

        self.assertEqual(self.keyboard.down_calls, ["w"])

    def test_emergency_stop_releases_and_disables(self):
        self.controller.update("WALKING")
        self.keyboard.down_calls.clear()
        self.keyboard.up_calls.clear()

        self.controller.emergency_stop()

        self.assertEqual(self.keyboard.up_calls, ["w"])
        self.assertEqual(self.keyboard.pressed, set())
        self.assertEqual(self.controller.held_keys, set())
        self.assertFalse(self.controller.enabled)

        self.controller.update("WALKING")

        self.assertEqual(self.keyboard.down_calls, [])

    def test_disabled_controller_ignores_commands(self):
        self.controller.disable()
        self.keyboard.down_calls.clear()
        self.keyboard.up_calls.clear()

        for state in (
            "WALKING",
            "SPRINTING",
            "CROUCHING",
            "LEANING_LEFT",
            "LEANING_RIGHT",
            "NO_BODY",
        ):
            self.assertFalse(self.controller.update(state))

        self.assertEqual(self.keyboard.down_calls, [])
        self.assertEqual(self.keyboard.up_calls, [])
        self.assertEqual(self.controller.held_keys, set())

    def test_backend_failure_releases_and_disables(self):
        keyboard = FailingKeyboard()
        controller = InputController(backend=keyboard)

        result = controller.update("SPRINTING")

        self.assertFalse(result)
        self.assertFalse(controller.enabled)
        self.assertEqual(controller.held_keys, set())
        self.assertEqual(keyboard.pressed, set())


if __name__ == "__main__":
    unittest.main()
