import io
import math

from reachy_robot.movelog import MoveLog


def test_it_writes_while_moving_and_settling_and_not_while_idle():
    out = io.StringIO()
    log = MoveLog(out, "first_run")
    at = lambda deg: {"body_yaw": math.radians(deg)}
    for i in range(300):  # 3 s: still, then a step, then still
        log.record(i * 0.01, at(10 if i >= 100 else 0), at(8 if i >= 120 else 0))
    rows = out.getvalue().splitlines()
    assert rows[0] == "t,profile,sent_body_yaw,present_body_yaw"
    times = [float(r.split(",")[0]) for r in rows[1:]]
    assert max(times) < 2.3 and 1.0 in times and 2.0 in times and len(times) < 250
    assert rows[-1].split(",")[2:] == ["10.000", "8.000"]
