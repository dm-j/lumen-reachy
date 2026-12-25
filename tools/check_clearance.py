"""Check the shipped table against the model at random poses, and time the governor's filter. Same set-up as build_clearance.py."""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
from head_body import HeadBody  # noqa: E402
from reachy_governor.clearance import Clearance  # noqa: E402

model, table = HeadBody(Path(sys.argv[1]), "fine"), Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
rng = random.Random(1)
over, slack = [], []
for _ in range(100000):
    y, p, r = rng.uniform(-65, 65), rng.uniform(-40, 40), rng.uniform(-40, 40)
    true = model.clearance(y, p, r)
    got = table(*map(math.radians, (y, p, r)))
    if -0.009 < true < 0.059:
        over.append(got - true)
        slack.append(true - got)
slack.sort()
print(f"{len(over)} poses: table above the model by at most {1000 * max(over):.3f} mm; below it by median {1000 * slack[len(slack) // 2]:.1f}, worst {1000 * slack[-1]:.1f} mm")
