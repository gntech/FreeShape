"""What a geometry backend must supply: the kernel's core, in terms any B-rep kernel can meet.

FreeShape reaches geometry only through `freeshape.kernel` (tests/test_kernel_isolation.py keeps it that way).
The OpenCascade backend (occ.py) supplies every name the app uses; another backend starts with this core:
enough to sketch, extrude, revolve, combine, round off, measure, draw and exchange a part. A backend is a
module whose functions match the Kernel protocol below (PEP 544 lets a module satisfy a protocol); the
contract tests (tests/test_kernel_contract.py) hold every installed backend to it.

Shapes are opaque handles. The app never looks inside one: it asks the backend about it (faces, same,
face_info, ...) and passes it back in. A handle of one backend means nothing to another.

The data types every backend shares (one KernelError, one Plane, one Mesh) are in types.py.

Saved documents keep face_info/edge_info's "type" codes (types.SURFACE_CODE / CURVE_CODE), so every backend
reports its surfaces and curves in those codes.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from .types import CURVE_CODE, SURFACE_CODE, Mesh, Plane  # noqa: F401  (the codes: face_info/edge_info "type")

Shape = Any         # a backend's handle: a solid, a compound of them, a face, an edge, a vertex, ...
Point = Any         # three numbers: a sequence or an array


@runtime_checkable
class Kernel(Protocol):
    """The core every backend supplies. Failures raise types.KernelError with a message for the user."""

    # ------------------------------------------------------------------------------------------ construction
    def box(self, dx: float, dy: float, dz: float, corner: Point | None = None) -> Shape:
        """A solid dx × dy × dz box, its lowest corner at `corner` (the origin if None)."""

    def cylinder(self, base: Point, direction: Point, radius: float, height: float) -> Shape:
        """A solid cylinder standing on `base`, its axis along `direction`."""

    def sphere(self, radius: float, centre: Point) -> Shape:
        """A solid ball."""

    def cone(self, base: Point, direction: Point, r1: float, r2: float, height: float) -> Shape:
        """A solid (truncated) cone along `direction`: radius r1 at `base`, r2 at the far end (either may be 0)."""

    def sketch_regions(self, plane: Plane, curves: list) -> list:
        """The bounded regions a sketch's curves split its plane into, as faces: overlapping outlines give each
        piece separately (A and B overlapping give A−B, A∩B, B−A). curves: dicts in sketch (u, v) coordinates,
        {'type': 'line', 'p1', 'p2'}, {'type': 'circle', 'c', 'r'}, {'type': 'arc', 'p1', 'pm', 'p2'} (through
        pm), and others a backend may not support yet (it leaves those out)."""

    def extrude(self, profile_faces: list, direction: Point, depth: float, symmetric: bool = False,
                depth2: float = 0.0) -> Shape:
        """Planar faces swept along `direction` by `depth` (symmetric: half each way; depth2: also that far
        back). Several faces give their solids fused."""

    def revolve(self, profile_faces: list, axis_p: Point, axis_d: Point, angle_deg: float, symmetric: bool = False,
                back: float = 0.0) -> Shape:
        """Planar faces turned about the axis by `angle_deg` (right-hand rule; 360 for a whole turn). symmetric:
        half each way; back: start that many degrees behind the profile."""

    # ------------------------------------------------------------------------------------------ booleans
    def fuse(self, a: Shape, b: Shape, check: bool = False, single: bool = False,
             volume_check: bool = False) -> Shape:
        """a ∪ b."""

    def cut(self, a: Shape, b: Shape, check: bool = False, volume_check: bool = False) -> Shape:
        """a − b."""

    def common(self, a: Shape, b: Shape, check: bool = False, volume_check: bool = False) -> Shape:
        """a ∩ b."""

    def fuse_all(self, shapes: list) -> Shape | None:
        """Every shape fused into one (None for none)."""

    # ------------------------------------------------------------------------------------------ blends
    def fillet(self, shape: Shape, edge_list: list, radius: float, radius2: float | None = None,
               propagate: bool = True) -> Shape:
        """The edges rounded (with the smooth chains they belong to, when propagate). radius2: varying from
        radius at each edge's start to radius2 at its end."""

    def chamfer(self, shape: Shape, edge_list: list, dist: float, mode: str = "equal", dist2: float | None = None,
                angle: float | None = None, flip: bool = False, propagate: Any = None) -> Shape:
        """The edges bevelled. mode 'equal': dist on both faces; 'two': dist and dist2; 'angle': dist at `angle`
        degrees."""

    # ------------------------------------------------------------------------------------------ topology
    def faces(self, shape: Shape) -> list:
        """The shape's faces, each once, in a stable order."""

    def edges(self, shape: Shape) -> list:
        """The shape's edges, each once (a seam too), in a stable order."""

    def solids(self, shape: Shape) -> list:
        """The shape's solids."""

    def compound(self, shapes: list) -> Shape:
        """The shapes held together as one, unchanged."""

    def shape_type(self, shape: Shape) -> str:
        """compound, compsolid, solid, shell, face, wire, edge or vertex."""

    def same(self, a: Shape, b: Shape) -> bool:
        """The same piece of topology (its orientation may differ)."""

    def shape_key(self, shape: Shape) -> int:
        """A hash agreeing with same(): handles that are the same give the same key."""

    def is_null(self, shape: Shape) -> bool:
        """An empty shape."""

    def vertex_points(self, shape: Shape) -> np.ndarray:
        """(n, 3) positions of the shape's vertices, in a stable order."""

    # ------------------------------------------------------------------------------------------ measuring
    def bbox(self, shape: Shape) -> tuple[np.ndarray, np.ndarray]:
        """(lowest corner, highest corner) of a box round the shape (it may be a little loose)."""

    def volume(self, shape: Shape) -> float:
        """The exact volume."""

    def mass_props(self, shape: Shape) -> dict:
        """{'volume', 'area', 'centroid'} (centroid: of the volume)."""

    def area_centroid(self, shape: Shape) -> tuple[float, np.ndarray]:
        """(area, centroid of the area) of a face or of a shape's faces."""

    def face_info(self, face: Shape) -> dict:
        """A face's geometric signature, kept in documents to find it again after a rebuild: 'kind': 'face',
        'area', 'c' (area centroid), 'type' (a SURFACE_CODE); a plane adds 'n' (its outward normal); a cylinder
        'r', 'axis', 'axis_p'."""

    def edge_info(self, edge: Shape) -> dict:
        """An edge's signature: 'kind': 'edge', 'len', 'c' (centroid), 'type' (a CURVE_CODE); a line adds 'd',
        'p0', 'p1' (its direction and ends); a circle 'r', 'center', 'axis'."""

    def discretize_edge(self, e: Shape, defl: float = 0.01, ang_defl: float = 0.1) -> np.ndarray:
        """(k, 3) points along an edge, start to end, within `defl` of it and turning at most `ang_defl` radians
        between points."""

    def planar_face_plane(self, face: Shape, outward: bool = False) -> Plane | None:
        """The plane a flat face lies in, None for a curved one. outward: its normal the way the face looks."""

    def is_valid(self, shape: Shape) -> bool:
        """The shape passes the backend's validity checks."""

    # ------------------------------------------------------------------------------------------ moving
    def translate(self, shape: Shape, v: Point) -> Shape:
        """A copy moved by v."""

    def rotate(self, shape: Shape, p: Point, d: Point, angle_deg: float) -> Shape:
        """A copy turned about the axis through p along d (right-hand rule)."""

    def mirror(self, shape: Shape, plane: Plane) -> Shape:
        """A copy mirrored in the plane."""

    # ------------------------------------------------------------------------------------------ drawing
    def tessellate(self, shape: Shape, lin_defl: float | None = None, ang_defl: float = 0.2) -> Mesh:
        """Triangles for display, face by face (Mesh.face_ranges in faces() order), with each edge's polyline.
        lin_defl None: 0.1 % of the shape's size."""

    # ------------------------------------------------------------------------------------------ exchange
    def export_step(self, shapes: list, path: str) -> None:
        """The shapes written to a STEP file."""

    def shape_to_brep(self, shape: Shape, triangles: bool = True) -> bytes:
        """The shape stored exactly, as documents keep it: the backend's own format behind its tag
        (types.SHAPE_TAGS; OpenCascade's has none), so no backend misreads another's. triangles=False may leave out display meshes."""

    def shape_from_brep(self, data: bytes) -> Shape:
        """A shape shape_to_brep stored; KernelError for one stored in another backend's format."""

    def import_step(self, path: str) -> list:
        """A STEP file's solids; the whole of what it holds, as one shape in a list, when it has none."""


CORE = tuple(sorted(n for n in Kernel.__dict__ if not n.startswith("_") and callable(Kernel.__dict__[n])))
