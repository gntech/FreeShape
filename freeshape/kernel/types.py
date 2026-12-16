"""The kernel's own data types, the same whichever backend makes the geometry.

The app catches KernelError, keeps Planes in its documents and draws Meshes; a backend raises, takes and
returns these and never a type of its own in their place.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class KernelError(Exception):
    """A geometry operation failed (shown to the user as a red feature)."""


@dataclass
class Plane:
    """A sketch / datum plane: origin plus orthonormal x, y, normal axes."""
    origin: np.ndarray
    xdir: np.ndarray
    normal: np.ndarray

    @property
    def ydir(self) -> np.ndarray:
        # used for every sketch point drawn on screen, so remember it (re-worked out if the axes change)
        key = (np.asarray(self.normal, float).tobytes(), np.asarray(self.xdir, float).tobytes())
        hit = self.__dict__.get("_ydir")
        if hit is None or hit[0] != key:
            hit = (key, np.cross(self.normal, self.xdir))
            self.__dict__["_ydir"] = hit
        return hit[1]

    def to_world(self, u, v) -> np.ndarray:
        return self.origin + u * self.xdir + v * self.ydir

    def to_local(self, p) -> tuple[float, float]:
        d = np.asarray(p, float) - self.origin
        return float(d @ self.xdir), float(d @ self.ydir)

    def offset(self, dist: float, flip: bool = False) -> "Plane":
        n = -self.normal if flip else self.normal
        xd = self.xdir if not flip else self.xdir
        return Plane(self.origin + dist * self.normal, xd.copy(), n.copy())

    def to_dict(self):
        return {"o": self.origin.tolist(), "x": self.xdir.tolist(), "n": self.normal.tolist()}

    @staticmethod
    def from_dict(d):
        return Plane(np.array(d["o"], float), np.array(d["x"], float), np.array(d["n"], float))


def std_plane(name: str) -> Plane:
    """Onshape's default planes. Top = XY, Front = XZ, Right = YZ (Z up)."""
    o = np.zeros(3)
    if name == "Top":
        return Plane(o, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
    if name == "Front":
        return Plane(o, np.array([1.0, 0, 0]), np.array([0, -1.0, 0]))
    if name == "Right":
        return Plane(o, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    raise KeyError(name)


@dataclass
class Mesh:
    verts: np.ndarray        # (n,3) float32
    normals: np.ndarray      # (n,3) float32
    tris: np.ndarray         # (m,3) uint32
    tri_face: np.ndarray     # (m,) face index for each triangle
    face_ranges: list = field(default_factory=list)   # per face (tri_start, tri_end)
    edge_polys: list = field(default_factory=list)    # per edge (k,3) polyline
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))   # shape vertices, in order
    face_edges: list = field(default_factory=list)    # per face: indices (into edge_polys) of its boundary edges
