"""Grid placement helper for build scripts: place a part by stud cell and plate level.

Wraps Assembly.add with a pose computed from the engine's own part bounds, so parts land exactly on the stud
grid (which is what makes `add` connect, see docs/findings-phase0.md). Everything is still checked by the engine.
"""

from __future__ import annotations

import numpy as np
from brickagent import UP, Assembly, Occurrence, Pose, catalog, measure, move, resolve, spin

STUD, PLATE = 20, 8


def _stem(part: str) -> str:
    return resolve(part) if not isinstance(part, str) or not part.isdigit() else part


def footprint(part: str, rot: int = 0) -> tuple[int, int]:
    """(width along x, depth along z) in studs after turning the part `rot` degrees (0, 90, 180, 270)."""
    lo, hi = measure(part)
    w, d = round((hi[0] - lo[0]) / STUD), round((hi[2] - lo[2]) / STUD)
    return (d, w) if rot % 180 else (w, d)


def put(model: Assembly, part: str, x: int, z: int, level: int, *, rot: int = 0, color) -> Occurrence:
    """Place `part` with its lowest-x / lowest-z corner on stud cell (x, z), bottom face `level` plates above the ground.

    Footprint then covers cells x .. x+width-1 and z .. z+depth-1 (see `footprint`). One brick is 3 plates tall, so a
    brick on a brick is level + 3. `rot` turns the part about the vertical axis (counter-clockwise seen from above is
    positive in the engine's frame; use footprint(part, rot) to know the covered cells). Sloped parts: the slope
    rises toward the part's local +x end... check with a render and use rot to aim it.
    """
    lo, hi = measure(part)
    r = spin(UP, rot)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    world = corners @ np.reshape(r.rot, (3, 3)).T
    t = (x * STUD - world[:, 0].min(), -level * PLATE - world[:, 1].max(), z * STUD - world[:, 2].min())
    return model.add(part, pose=move(*t) @ r, color=color)
