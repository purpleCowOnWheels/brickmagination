"""Find joints that carry a lot for how few studs hold them.

The engine only asks that every part has some chain of studs to every other, and its stability test treats a
connected model as one rigid body. So a heavy, far-reaching section on one stud passes both. This measure looks at
each fewest-stud cut through the connection graph and compares the lighter side with the studs holding it.
The thresholds were tuned on a handful of builds, not on physical tests, so the result is a warning, never a failure.
"""

from __future__ import annotations

import numpy as np
from brickagent.physics import _mesh
from bricknet.data import load_catalog
from bricknet.graph import _part_info
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

MIN_LEVERAGE = 5.0  # reach (studs) / (studs holding * (0.5 + spread of those studs))
MIN_LOAD = 40.0  # grams * leverage
SHOWN = 3


def _joints(graph) -> dict[tuple[int, int], list[np.ndarray]]:
    """Stud positions per pair of joined parts; one physical stud can give several graph edges."""
    out: dict[tuple[int, int], list[np.ndarray]] = {}
    for e in graph.edges:
        a, b = int(e["a"]), int(e["b"])
        frame = _part_info(graph.part_ids[a]).frames[int(e["a_conn"])]
        pos = (graph.transforms[a] @ frame)[:3, 3]
        studs = out.setdefault((min(a, b), max(a, b)), [])
        if not any(np.hypot(pos[0] - q[0], pos[2] - q[2]) < 4 and abs(pos[1] - q[1]) < 9 for q in studs):
            studs.append(pos)
    return out


def _cuts(n: int, joints) -> set[frozenset[int]]:
    """One side of a fewest-stud cut for every part (Gusfield's cut tree)."""
    rows, cols, caps = [], [], []
    for (a, b), studs in joints.items():
        rows += [a, b]
        cols += [b, a]
        caps += [len(studs)] * 2
    capacity = csr_matrix((np.array(caps, dtype=np.int32), (rows, cols)), shape=(n, n))
    parent, out = [0] * n, set()
    for s in range(1, n):
        t = parent[s]
        residual = capacity - maximum_flow(capacity, s, t).flow
        residual.data = (residual.data > 0).astype(np.int32)
        residual.eliminate_zeros()
        side = set(breadth_first_order(residual, s, return_predecessors=False).tolist())
        out.add(frozenset(side))
        for i in range(s + 1, n):
            if i in side and parent[i] == t:
                parent[i] = s
    return out


def weak_joints(graph) -> list[dict]:
    """Flagged joints of a connected BrickNet graph, worst first: parts (indices), studs, grams, load, at (LDU)."""
    n = len(graph.part_ids)
    if n < 2 or len(graph.components) > 1:
        return []
    catalog = load_catalog()
    meshes = [_mesh(catalog.id_to_stem[i]) for i in graph.part_ids]
    T = graph.transforms
    points = [m[0][m[2].vertices] @ T[i][:3, :3].T + T[i][:3, 3] for i, m in enumerate(meshes)]
    moments = [m[3] for m in meshes]
    mass = np.array([m[3, 3] for m in moments]) * 1000  # grams
    centre = np.array([T[i][:3, :3] @ (m[:3, 3] / m[3, 3]) + T[i][:3, 3] for i, m in enumerate(moments)])

    joints = _joints(graph)
    found = []
    for side in _cuts(n, joints):
        if mass[list(side)].sum() > mass.sum() / 2:
            side = frozenset(range(n)) - side
        if not side:
            continue
        parts = sorted(side)
        studs = np.array([q for (a, b), qs in joints.items() if (a in side) != (b in side) for q in qs])
        middle = studs.mean(0)
        reach = np.linalg.norm(np.vstack([points[i] for i in parts]) - middle, axis=1).max() / 20
        spread = min(studs[:, 0].std(), studs[:, 2].std()) / 20
        grams = float(mass[parts].sum())
        leverage = float(reach / (len(studs) * (0.5 + spread)))
        if leverage >= MIN_LEVERAGE and grams * leverage >= MIN_LOAD:
            found.append({"parts": parts, "studs": len(studs), "grams": round(grams, 1),
                          "load": round(grams * leverage), "at": [round(float(v)) for v in middle]})
    found.sort(key=lambda j: (-j["load"], j["parts"]))
    kept: list[dict] = []
    for j in found:  # one warning per region: skip a cut that is mostly one already listed
        a = set(j["parts"])
        if not any(len(a & set(k["parts"])) / len(a | set(k["parts"])) >= 0.5 for k in kept):
            kept.append(j)
    return kept
