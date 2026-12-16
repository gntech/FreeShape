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
