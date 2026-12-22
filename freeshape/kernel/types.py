"""The kernel's own data types and tables, the same whichever backend makes the geometry.

The app catches KernelError, keeps Planes in its documents and draws Meshes; a backend raises, takes and
returns these and never a type of its own in their place. The tables are plain data every backend shares.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class KernelError(Exception):
    """A geometry operation failed (shown to the user as a red feature)."""


class NotSupported(KernelError):
    """The geometry backend in use can't do this (yet): a red feature that says so, not a crash."""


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
    seam_polys: dict = field(default_factory=dict)    # edge index -> polyline of the seam edges (where a round face
    #                                                   closes on itself): edge_polys leaves them empty, so they can't
    #                                                   be picked; View ▸ Display ▸ Show seam edges draws these (#119)


# ------------------------------------------------------------------------------------------------ tables
# The numbers face_info() and edge_info() give as "type". Documents save them in their references to faces and
# edges, so they never change, whichever backend works the geometry out. (They began as OpenCascade's GeomAbs
# codes; tests/test_kernel_contract.py checks they still agree.)
SURFACE_CODE = {"plane": 0, "cylinder": 1, "cone": 2, "sphere": 3, "torus": 4, "bezier": 5, "bspline": 6,
                "revolution": 7, "extrusion": 8, "offset": 9, "other": 10}
CURVE_CODE = {"line": 0, "circle": 1, "ellipse": 2, "hyperbola": 3, "parabola": 4, "bezier": 5, "bspline": 6,
              "offset": 7, "other": 8}

# STL import: more triangles than this make a solid too heavy to model with (simplify the mesh first). Backends read it
# from here when they import, so it can be changed in one place.
STL_MAX_TRIANGLES = 200_000

# STL resolution: (largest distance from the true surface in mm, largest angle between neighbouring facets in °)
STL_RESOLUTIONS = {"coarse": (0.2, 30.0), "medium": (0.05, 17.0), "fine": (0.01, 6.0)}

SWEEP_CONTROLS = [("none", "Normal to the path"), ("keep", "Keep profile orientation"),
                  ("lock_direction", "Lock to a direction"), ("lock_faces", "Lock to faces"),
                  ("guide", "Follow a guide curve")]


MAX_FIT_POINTS = 2000      # the most points a fitted surface takes

# ISO 261 coarse pitches
ISO_PITCH = {"M1.6": 0.35, "M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25,
             "M10": 1.5, "M12": 1.75, "M14": 2.0, "M16": 2.0, "M20": 2.5, "M24": 3.0}


# ------------------------------------------------------------------------------------------------ stored shapes
# Shapes stored in documents (shape_to_brep) start with a tag naming the backend's format, so one backend never
# misreads another's. OpenCascade's are stored without one, as they always were, so every version of FreeShape can
# read them; its tag is only read (some files were saved with it for a while).
SHAPE_TAGS = {"occ": b"FSHAPE occ-brep-zlib 1\n", "springrep": b"FSHAPE springrep-codec 1\n"}


def tag_shape_blob(fmt: str, payload: bytes) -> bytes:
    return SHAPE_TAGS[fmt] + payload


def untag_shape_blob(data: bytes, fmt: str) -> bytes:
    """The payload of a stored shape in format `fmt`; KernelError if it was stored in another backend's format."""
    for name, tag in SHAPE_TAGS.items():
        if data.startswith(tag):
            if name != fmt:
                raise KernelError(f"This shape was stored by the {name} geometry kernel; the {fmt} kernel can't "
                                  "read it")
            return data[len(tag):]
    if data.startswith(b"FSHAPE "):
        raise KernelError("This shape was stored in a format this version of FreeShape doesn't know")
    if fmt != "occ":
        raise KernelError(f"This shape was stored by the occ geometry kernel; the {fmt} kernel can't read it")
    return data                                          # no tag: OpenCascade's
