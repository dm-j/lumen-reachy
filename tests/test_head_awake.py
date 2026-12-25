import pytest

from reachy_robot.steptest import steps_for, with_head_awake


class Mini:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda: self.calls.append(name)


def go(answers, run=lambda: 0):
    mini, said = Mini(), []
    it = iter(answers)
    return mini, said, lambda: with_head_awake(mini, lambda q: next(it), said.append, run)


def test_nothing_is_switched_on_without_a_yes():
    mini, _, call = go(["y"])
    assert call() == 1 and mini.calls == []


def test_wake_run_sleep_off_in_that_order():
    mini, _, call = go(["yes", ""], run=lambda: 0)
    assert call() == 0 and mini.calls == ["enable_motors", "wake_up", "goto_sleep", "disable_motors"]


def test_the_head_is_never_dropped():
    mini, _, call = go(["yes", "hold"])
    call()
    assert "disable_motors" not in mini.calls

    def boom():
        raise RuntimeError("x")

    mini, said, call = go(["yes"], run=boom)
    with pytest.raises(RuntimeError):
        call()
    assert mini.calls == ["enable_motors", "wake_up"] and "left on" in said[-1]


def test_an_awake_head_is_not_woken_again():
    mini = Mini()
    answers = iter(["yes", ""])
    with_head_awake(mini, lambda q: next(answers), lambda s: None, lambda: 0, awake=True)
    assert mini.calls == ["goto_sleep", "disable_motors"]


def test_head_steps_stop_short_of_the_limit():
    assert max(steps_for("head_pitch", -20, 20)) == 15 and max(steps_for("antenna_left", -20, 20)) == 20
