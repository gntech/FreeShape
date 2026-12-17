"""Helpers every backend shares: plain geometry on points and directions, with no B-rep kernel in it."""
from __future__ import annotations

import math

import numpy as np

from .types import KernelError

THREAD_H = 0.5413   # thread depth (5H/8) as a fraction of the pitch, ISO 68-1


def angle_about(a, b, axis_p, axis_d) -> float:
    """How far (degrees, 0..360, right-hand rule) point a must turn about the axis to line up with point b."""
    d = np.asarray(axis_d, float) / np.linalg.norm(axis_d)
    o = np.asarray(axis_p, float)
    va, vb = np.asarray(a, float) - o, np.asarray(b, float) - o
    va, vb = va - (va @ d) * d, vb - (vb @ d) * d
    ang = math.degrees(math.atan2(float(np.cross(va, vb) @ d), float(va @ vb)))
    return ang % 360.0


def any_perpendicular(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(n, a)
    return x / np.linalg.norm(x)


def thread_depth(pitch, angle=60.0):
    """Depth of a thread with this included flank angle (degrees). The profile keeps the ISO
    proportions — crest flat P/8, root gap P/4 — so 60° is the ISO 68-1 depth and 55° about the
    Whitworth/BSP depth. A wider angle gives a shallower thread, a narrower one a deeper thread."""
    angle = float(angle)
    if not 20.0 <= angle <= 120.0:
        raise KernelError("Thread angle must be between 20° and 120°")
    if abs(angle - 60.0) < 1e-9:
        return THREAD_H * float(pitch)
    return 0.3125 * float(pitch) / math.tan(math.radians(angle / 2))


def view_axes(d, up):
    """Right / up / towards-the-viewer unit vectors of a drawing view."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    up = np.asarray(up, float)
    up = up - d * (up @ d)
    if np.linalg.norm(up) < 1e-9:
        up = np.array([0.0, 0, 1]) if abs(d[2]) < 0.9 else np.array([0.0, 1, 0])
        up = up - d * (up @ d)
    up = up / np.linalg.norm(up)
    right = np.cross(up, d)
    return right, up, d


# ---------------------------------------------------------------------- hidden-line views: plain 2D bookkeeping
_HLR_CACHE: dict = {}


def _line_param(p, q):
    """(direction angle, offset from the origin, t0, t1) of the infinite line through p, q, with t measured along
    a fixed direction of that line — so collinear segments can be compared as intervals."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    n = math.hypot(dx, dy)
    if n < 1e-15:
        return None
    dx, dy = dx / n, dy / n
    if dx < 0 or (dx == 0 and dy < 0):
        dx, dy = -dx, -dy
    t0, t1 = p[0] * dx + p[1] * dy, q[0] * dx + q[1] * dy
    return math.atan2(dy, dx), p[0] * dy - p[1] * dx, min(t0, t1), max(t0, t1)


def _drop_covered(hidden, visible, tol):
    """Hidden lines lying exactly under visible ones (e.g. a back edge right behind a front edge) are left out.
    Visible lines are grouped by the infinite line they're on and sorted along it, so finding whether a hidden
    line is covered is a binary search — fast even with tens of thousands of edges (big STEP models)."""
    import bisect
    ang_q, off_q = 1e-6, max(tol * 10, 1e-9)
    groups = {}
    for c in visible:
        if c[0] != "line":
            continue
        lp = _line_param(c[1], c[2])
        if lp is not None:
            k = (int(round(lp[0] / ang_q)), int(round(lp[1] / off_q)))
            groups.setdefault(k, []).append((lp[2], lp[3]))
    index = {}
    for k, iv in groups.items():
        iv.sort()
        starts = [a for a, _b in iv]
        best, run = [], -1e300
        for _a, b in iv:
            run = max(run, b)
            best.append(run)                 # furthest reach of any interval starting at or before this one
        index[k] = (starts, best)
    circ = {}
    for c in visible:
        if c[0] == "circle":
            circ.setdefault((round(c[1][0] / off_q), round(c[1][1] / off_q)), []).append(c[2])
    out = []
    for c in hidden:
        if c[0] == "line":
            lp = _line_param(c[1], c[2])
            if lp is not None:
                k0, k1 = int(round(lp[0] / ang_q)), int(round(lp[1] / off_q))
                covered = False
                for da in (-1, 0, 1):
                    for do in (-1, 0, 1):
                        ix = index.get((k0 + da, k1 + do))
                        if ix is None:
                            continue
                        j = bisect.bisect_right(ix[0], lp[2] + tol) - 1
                        if j >= 0 and ix[1][j] >= lp[3] - tol:
                            covered = True
                            break
                    if covered:
                        break
                if covered:
                    continue
        elif c[0] == "circle":
            kx, ky = round(c[1][0] / off_q), round(c[1][1] / off_q)
            if any(abs(r - c[2]) < tol for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for r in circ.get((kx + dx, ky + dy), ())):
                continue
        out.append(c)
    return out


def hlr_key(shape, d, up, fast=False):
    _r, upv, dv = view_axes(d, up)
    return (id(shape), tuple(np.round(dv, 9)), tuple(np.round(upv, 9)), bool(fast))


def hlr_cached(shape, d, up):
    """The exact view if it has been worked out already, else None."""
    hit = _HLR_CACHE.get(hlr_key(shape, d, up))
    return hit[1] if hit is not None and hit[0] is shape else None


def hlr_store(shape, d, up, res, fast=False):
    if len(_HLR_CACHE) > 96:
        _HLR_CACHE.clear()
    _HLR_CACHE[hlr_key(shape, d, up, fast)] = (shape, res)
