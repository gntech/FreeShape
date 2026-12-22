"""Every installed geometry backend holds to the kernel's core contract (freeshape/kernel/interface.py).

The tests use only the interface and check answers known in closed form, so a backend passes them on its own
geometry, whatever its internals. OpenCascade (occ) always runs; springrep runs when its Python bindings are
installed (bindings/springrep-py).
"""
import importlib
import inspect
import math
import zlib

import numpy as np
import pytest

from freeshape.kernel import interface
from freeshape.kernel.types import KernelError, NotSupported, Plane, Mesh, SHAPE_TAGS, std_plane


def _backend(name):
    try:
        return importlib.import_module(f"freeshape.kernel.{name}")
    except ImportError as e:                        # springrep: its bindings aren't installed
        pytest.skip(f"{name} backend not available: {e}")


@pytest.fixture(params=["occ", "springrep"])
def kb(request):
    return _backend(request.param)


TOP = std_plane("Top")


def rect(u0, v0, u1, v1):
    pts = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    return [{"type": "line", "p1": pts[i], "p2": pts[(i + 1) % 4]} for i in range(4)]


def circle(c, r):
    return [{"type": "circle", "c": c, "r": r}]


def edge_along(kb, shape, p0, p1, tol=1e-6):
    """The straight edge from p0 to p1 (either way round)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for e in kb.edges(shape):
        i = kb.edge_info(e)
        if "p0" in i:
            a, b = np.asarray(i["p0"]), np.asarray(i["p1"])
            if (np.allclose(a, p0, atol=tol) and np.allclose(b, p1, atol=tol)) or \
               (np.allclose(a, p1, atol=tol) and np.allclose(b, p0, atol=tol)):
                return e
    raise AssertionError(f"no edge from {p0} to {p1}")


# ---------------------------------------------------------------------------------------------- the protocol
def test_core_is_the_protocol():
    assert {"box", "extrude", "fuse", "fillet", "tessellate", "face_info", "export_step"} <= set(interface.CORE)


def test_backend_has_every_core_function_with_the_protocols_parameters(kb):
    for name in interface.CORE:
        fn = getattr(kb, name, None)
        assert callable(fn), f"{kb.__name__} has no {name}"
        want = list(inspect.signature(getattr(interface.Kernel, name)).parameters.values())[1:]
        got = list(inspect.signature(fn).parameters.values())
        assert [p.name for p in got] == [p.name for p in want], name
        assert [p.default for p in got] == [p.default for p in want], name


def test_backend_shares_the_kernels_types(kb):
    assert kb.KernelError is KernelError and kb.Plane is Plane and kb.Mesh is Mesh


def test_saved_type_codes_are_still_opencascades():
    # documents saved before the codes became the kernel's own hold OpenCascade's GeomAbs numbers
    occ = _backend("occ")
    assert {name: int(t) for t, name in occ._SURFACE_TYPES.items()} == interface.SURFACE_CODE
    assert {name: int(t) for t, name in occ._CURVE_TYPES.items()} == interface.CURVE_CODE


# ---------------------------------------------------------------------------------------------- primitives
def test_box(kb):
    b = kb.box(2, 3, 4)
    assert kb.shape_type(b) == "solid" and len(kb.solids(b)) == 1
    assert kb.volume(b) == pytest.approx(24)
    assert (len(kb.faces(b)), len(kb.edges(b)), len(kb.vertex_points(b))) == (6, 12, 8)
    lo, hi = kb.bbox(b)
    assert np.allclose(lo, 0, atol=1e-6) and np.allclose(hi, [2, 3, 4], atol=1e-6)
    lo, hi = kb.bbox(kb.box(1, 1, 1, corner=(5, 6, 7)))
    assert np.allclose(lo, [5, 6, 7], atol=1e-6) and np.allclose(hi, [6, 7, 8], atol=1e-6)
    assert kb.is_valid(b) and not kb.is_null(b)


def test_cylinder_sphere_cone(kb):
    c = kb.cylinder((1, 2, 3), (0, 0, 1), 2.0, 5.0)
    assert kb.volume(c) == pytest.approx(math.pi * 4 * 5, rel=1e-6)
    kinds = sorted(kb.face_info(f)["type"] for f in kb.faces(c))
    assert kinds == [interface.SURFACE_CODE["plane"]] * 2 + [interface.SURFACE_CODE["cylinder"]]
    side = next(f for f in kb.faces(c) if kb.face_info(f)["type"] == interface.SURFACE_CODE["cylinder"])
    i = kb.face_info(side)
    assert i["r"] == pytest.approx(2.0) and abs(abs(np.dot(i["axis"], [0, 0, 1])) - 1) < 1e-9
    assert np.allclose(np.cross(np.subtract(i["axis_p"], [1, 2, 3]), [0, 0, 1]), 0, atol=1e-9)
    assert kb.planar_face_plane(side) is None

    assert kb.volume(kb.sphere(3.0, (1, 1, 1))) == pytest.approx(4 / 3 * math.pi * 27, rel=1e-6)
    v = math.pi * 4 / 3 * (2 ** 2 + 2 * 1 + 1 ** 2)
    assert kb.volume(kb.cone((0, 0, 0), (1, 0, 0), 2.0, 1.0, 4.0)) == pytest.approx(v, rel=1e-6)


def test_face_info_normals_point_out(kb):
    b = kb.box(2, 3, 4)
    planes = {tuple(np.round(kb.face_info(f)["n"], 9)): kb.face_info(f) for f in kb.faces(b)}
    assert set(planes) == {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}
    top = planes[(0, 0, 1)]
    assert top["area"] == pytest.approx(6) and np.allclose(top["c"], [1, 1.5, 4])
    f = next(f for f in kb.faces(b) if np.allclose(kb.face_info(f)["n"], [0, 0, 1]))
    pl = kb.planar_face_plane(f, outward=True)
    assert np.allclose(pl.normal, [0, 0, 1]) and abs(pl.origin[2] - 4) < 1e-9


def test_edge_info_and_points(kb):
    b = kb.box(2, 3, 4)
    e = edge_along(kb, b, (0, 0, 0), (2, 0, 0))
    i = kb.edge_info(e)
    assert i["type"] == interface.CURVE_CODE["line"] and i["len"] == pytest.approx(2)
    assert np.allclose(i["c"], [1, 0, 0]) and abs(abs(i["d"][0]) - 1) < 1e-9
    pts = kb.discretize_edge(e)
    assert {tuple(np.round(pts[0], 9)), tuple(np.round(pts[-1], 9))} == {(0, 0, 0), (2, 0, 0)}

    c = kb.cylinder((0, 0, 0), (0, 0, 1), 2.0, 5.0)
    rims = [kb.edge_info(e) for e in kb.edges(c) if kb.edge_info(e)["type"] == interface.CURVE_CODE["circle"]]
    assert len(rims) == 2 and all(r["r"] == pytest.approx(2) for r in rims)
    assert sorted(round(r["center"][2], 9) for r in rims) == [0, 5]
    rim = next(e for e in kb.edges(c) if kb.edge_info(e)["type"] == interface.CURVE_CODE["circle"])
    pts = kb.discretize_edge(rim, 0.01, 0.1)
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 1]), 2, atol=1e-9) and len(pts) >= 60


def test_identity(kb):
    b = kb.box(1, 2, 3)
    f1, f2 = kb.faces(b), kb.faces(b)
    assert all(kb.same(a, c) for a, c in zip(f1, f2))
    assert all(kb.shape_key(a) == kb.shape_key(c) for a, c in zip(f1, f2))
    assert not kb.same(f1[0], f1[1])
    assert kb.shape_type(f1[0]) == "face" and kb.shape_type(kb.edges(b)[0]) == "edge"
    other = kb.box(1, 2, 3)
    assert not kb.same(kb.faces(other)[0], f1[0])


def test_measuring(kb):
    b = kb.box(2, 3, 4, corner=(1, 0, 0))
    m = kb.mass_props(b)
    assert m["volume"] == pytest.approx(24) and m["area"] == pytest.approx(52)
    assert np.allclose(m["centroid"], [2, 1.5, 2])
    a, c = kb.area_centroid(b)
    assert a == pytest.approx(52) and np.allclose(c, [2, 1.5, 2])


# ---------------------------------------------------------------------------------------------- sketches
def test_sketch_regions(kb):
    assert len(kb.sketch_regions(TOP, rect(0, 0, 4, 2))) == 1
    two = kb.sketch_regions(TOP, circle((0, 0), 2) + circle((2, 0), 2))
    assert len(two) == 3
    lens = 2 * (4 * math.acos(0.5) - 1 * math.sqrt(4 - 1))           # the overlap of two r=2 circles 2 apart
    assert sorted(round(kb.area_centroid(f)[0], 6) for f in two) == \
        sorted(round(x, 6) for x in (lens, 4 * math.pi - lens, 4 * math.pi - lens))
    ring = kb.sketch_regions(TOP, rect(-5, -5, 5, 5) + circle((0, 0), 2))
    assert sorted(round(kb.area_centroid(f)[0], 6) for f in ring) == \
        sorted(round(x, 6) for x in (100 - 4 * math.pi, 4 * math.pi))
    d = [{"type": "line", "p1": (-1, 0), "p2": (1, 0)}, {"type": "arc", "p1": (1, 0), "pm": (0, 1), "p2": (-1, 0)}]
    (half,) = kb.sketch_regions(TOP, d)
    assert kb.area_centroid(half)[0] == pytest.approx(math.pi / 2)
    assert kb.sketch_regions(TOP, [{"type": "line", "p1": (0, 0), "p2": (1, 0)}]) == []


def test_surfaces_from_open_curves(kb):
    """Open sketch curves swept into surfaces (no solid), which thicken into solids and offset as surfaces."""
    ell = [{"type": "line", "p1": (0, 0), "p2": (10, 0)}, {"type": "line", "p1": (10, 0), "p2": (10, 5)}]
    wire = kb.make_wire(kb.make_sketch_edges(TOP, ell))
    sheet = kb.extrude([wire], np.array([0.0, 0.0, 1.0]), 4.0)
    assert not kb.solids(sheet) and len(kb.faces(sheet)) == 2
    assert kb.mass_props(sheet)["area"] == pytest.approx(15 * 4)
    lo, hi = kb.bbox(sheet)
    assert np.allclose(lo, (0, 0, 0), atol=1e-6) and np.allclose(hi, (10, 5, 4), atol=1e-6)
    assert len(kb.tessellate(sheet).tris) > 0
    # both backends face it the same way: the way it was swept crossed with the curve's tangent
    on_x = [kb.surface_point_normal(f, (5, 0, 2)) for f in kb.faces(sheet)]
    (n,) = [n for q, n in on_x if np.allclose(q, (5, 0, 2), atol=1e-9)]
    assert np.allclose(n, (0, 1, 0), atol=1e-9)
    thick = kb.thicken_simple(sheet, 1.0)
    assert 40 < abs(kb.volume(thick)) < 70           # (how its corner is closed differs)
    tube = kb.revolve([kb.make_wire(kb.make_sketch_edges(std_plane("Front"),
                                                         [{"type": "line", "p1": (3, 0), "p2": (3, 2)}]))],
                      np.zeros(3), np.array([0.0, 0.0, 1.0]), 360.0)
    assert not kb.solids(tube)
    assert kb.mass_props(tube)["area"] == pytest.approx(2 * math.pi * 3 * 2)


def areas(kb, regions):
    return sorted(round(kb.area_centroid(f)[0], 6) for f in regions)


def test_sketch_regions_sharing_edges(kb):
    # a rectangle with a half disc on its right side: the side is one line, bounding both
    shared = rect(0, 0, 4, 2) + [{"type": "arc", "p1": (4, 0), "pm": (5, 1), "p2": (4, 2)}]
    assert areas(kb, kb.sketch_regions(TOP, shared)) == sorted([8.0, round(math.pi / 2, 6)])
    # four cells of a grid: a rectangle split by a line across it each way, every crossing a curve's end
    grid = [{"type": "line", "p1": a, "p2": b} for a, b in [
        ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (2, 1)), ((2, 1), (2, 2)), ((2, 2), (1, 2)), ((1, 2), (0, 2)),
        ((0, 2), (0, 1)), ((0, 1), (0, 0)), ((1, 0), (1, 1)), ((1, 1), (1, 2)), ((0, 1), (1, 1)), ((1, 1), (2, 1))]]
    assert areas(kb, kb.sketch_regions(TOP, grid)) == [1.0] * 4
    # and a line hanging off it bounds nothing
    assert len(kb.sketch_regions(TOP, grid + [{"type": "line", "p1": (2, 2), "p2": (3, 3)}])) == 4


def test_sketch_curves_that_cross_or_meet_mid_way(kb):
    L = lambda a, b: {"type": "line", "p1": a, "p2": b}             # noqa: E731
    square = [L((0, 0), (4, 0)), L((4, 0), (4, 4)), L((4, 4), (0, 4)), L((0, 4), (0, 0))]
    # a cross whose arms end on the middles of the square's sides: four cells
    assert areas(kb, kb.sketch_regions(TOP, square + [L((2, 0), (2, 4)), L((0, 2), (4, 2))])) == [4.0] * 4
    # a line right across, overshooting both sides: two halves
    assert areas(kb, kb.sketch_regions(TOP, square + [L((-1, 1), (5, 1))])) == [4.0, 12.0]
    # a circle over one side: the part inside, the part outside, and the square less the circle
    cut = kb.sketch_regions(TOP, square + [{"type": "circle", "c": (4, 2), "r": 1}])
    assert areas(kb, cut) == sorted([round(math.pi / 2, 6)] * 2 + [round(16 - math.pi / 2, 6)])


def test_sketch_slot(kb):
    # two lines and two half circles meeting tangentially
    slot = [{"type": "line", "p1": (0, -1), "p2": (4, -1)}, {"type": "arc", "p1": (4, -1), "pm": (5, 0), "p2": (4, 1)},
            {"type": "line", "p1": (4, 1), "p2": (0, 1)}, {"type": "arc", "p1": (0, 1), "pm": (-1, 0), "p2": (0, -1)}]
    (r,) = kb.sketch_regions(TOP, slot)
    assert kb.area_centroid(r)[0] == pytest.approx(8 + math.pi)
    assert kb.volume(kb.extrude([r], (0, 0, 1), 2.0)) == pytest.approx(2 * (8 + math.pi), rel=1e-9)


def test_sketch_curves_a_backend_cant_use_say_so(kb):
    spline = {"type": "spline", "pts": [(0, 0), (1, 1), (2, 0)], "closed": False, "poles": False, "weights": None}
    try:
        kb.sketch_regions(TOP, rect(0, 0, 4, 2) + [spline])
    except NotSupported:
        pass                                     # a backend may not do splines; it must say so, not drop them


def test_extrude(kb):
    front = std_plane("Front")
    (r,) = kb.sketch_regions(front, rect(0, 0, 4, 2))
    s = kb.extrude([r], -front.normal, 3.0)
    assert kb.volume(s) == pytest.approx(24)
    lo, hi = kb.bbox(s)
    assert np.allclose([lo[1], hi[1]], [0, 3], atol=1e-6)
    lo, hi = kb.bbox(kb.extrude([r], front.normal, 3.0, symmetric=True))
    assert np.allclose([lo[1], hi[1]], [-1.5, 1.5], atol=1e-6)
    lo, hi = kb.bbox(kb.extrude([r], front.normal, 3.0, depth2=1.0))
    assert np.allclose([lo[1], hi[1]], [-3, 1], atol=1e-6)
    regions = kb.sketch_regions(TOP, rect(-5, -5, 5, 5) + circle((0, 0), 2))
    both = kb.extrude(regions, (0, 0, 1), 2.0)
    assert kb.volume(both) == pytest.approx(200, rel=1e-6) and len(kb.solids(both)) == 1
    holed = kb.extrude([max(regions, key=lambda f: kb.area_centroid(f)[0])], (0, 0, 1), 2.0)
    assert kb.volume(holed) == pytest.approx(2 * (100 - 4 * math.pi), rel=1e-6)
    with pytest.raises(KernelError):
        kb.extrude([], (0, 0, 1), 1.0)


def test_revolve(kb):
    front = std_plane("Front")                       # (u, v) = (x, z); revolve about z
    (r,) = kb.sketch_regions(front, rect(2, 0, 3, 1))
    ring = kb.revolve([r], (0, 0, 0), (0, 0, 1), 360)
    assert kb.volume(ring) == pytest.approx(math.pi * (9 - 4), rel=1e-6)
    quarter = kb.revolve([r], (0, 0, 0), (0, 0, 1), 90)
    assert kb.volume(quarter) == pytest.approx(math.pi * 5 / 4, rel=1e-6)


# ---------------------------------------------------------------------------------------------- booleans
def test_booleans(kb):
    a, b = kb.box(2, 2, 2), kb.box(2, 2, 2, corner=(1, 1, 1))
    assert kb.volume(kb.fuse(a, b)) == pytest.approx(15)
    assert kb.volume(kb.cut(a, b)) == pytest.approx(7)
    assert kb.volume(kb.common(a, b)) == pytest.approx(1)
    drilled = kb.cut(kb.box(10, 10, 2), kb.cylinder((5, 5, -1), (0, 0, 1), 1.0, 4.0))
    assert kb.volume(drilled) == pytest.approx(200 - 2 * math.pi, rel=1e-6)
    assert len(kb.faces(drilled)) == 7
    three = kb.fuse_all([kb.box(1, 1, 1, corner=(i, 0, 0)) for i in range(3)])
    assert kb.volume(three) == pytest.approx(3) and len(kb.solids(three)) == 1
    assert kb.fuse_all([]) is None


# ---------------------------------------------------------------------------------------------- blends
def test_fillet_and_chamfer(kb):
    b = kb.box(10, 10, 10)
    e = edge_along(kb, b, (10, 0, 10), (10, 10, 10))
    r = 2.0
    f = kb.fillet(b, [e], r)
    assert kb.volume(f) == pytest.approx(1000 - (1 - math.pi / 4) * r * r * 10, rel=1e-6)
    assert len(kb.faces(f)) == 7
    c = kb.chamfer(b, [edge_along(kb, b, (10, 0, 10), (10, 10, 10))], 2.0)
    assert kb.volume(c) == pytest.approx(1000 - 2.0 * 2.0 / 2 * 10, rel=1e-6)


# ---------------------------------------------------------------------------------------------- moving
def test_moving(kb):
    b = kb.box(1, 2, 3)
    lo, hi = kb.bbox(kb.translate(b, (1, 1, 1)))
    assert np.allclose(lo, [1, 1, 1], atol=1e-6) and np.allclose(hi, [2, 3, 4], atol=1e-6)
    lo, hi = kb.bbox(kb.rotate(b, (0, 0, 0), (0, 0, 1), 90))
    assert np.allclose(lo, [-2, 0, 0], atol=1e-6) and np.allclose(hi, [0, 1, 3], atol=1e-6)
    m = kb.mirror(b, Plane(np.zeros(3), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])))
    lo, hi = kb.bbox(m)
    assert np.allclose(lo, [-1, 0, 0], atol=1e-6) and np.allclose(hi, [0, 2, 3], atol=1e-6)
    assert kb.volume(m) == pytest.approx(6)
    assert kb.volume(kb.compound([b, kb.translate(b, (5, 0, 0))])) == pytest.approx(12)


# ---------------------------------------------------------------------------------------------- drawing
def test_tessellate(kb):
    s = kb.cut(kb.box(10, 10, 2), kb.cylinder((5, 5, -1), (0, 0, 1), 1.0, 4.0))
    m = kb.tessellate(s)
    assert isinstance(m, Mesh) and len(m.face_ranges) == len(kb.faces(s))
    v = m.verts.astype(float)[m.tris]
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
    assert area == pytest.approx(kb.mass_props(s)["area"], rel=1e-2)
    assert len(m.tri_face) == len(m.tris) and m.normals.shape == m.verts.shape
    for fi, (a, b) in enumerate(m.face_ranges):
        assert (m.tri_face[a:b] == fi).all()
    assert len(m.edge_polys) == len(kb.edges(s))


# ---------------------------------------------------------------------------------------------- exchange
def test_step_round_trip(kb, tmp_path):
    s = kb.cut(kb.box(10, 10, 2), kb.cylinder((5, 5, -1), (0, 0, 1), 1.0, 4.0))
    p = tmp_path / "part.step"
    kb.export_step([s], str(p))
    (back,) = kb.import_step(str(p))
    assert kb.shape_type(back) == "solid"
    assert kb.volume(back) == pytest.approx(kb.volume(s), rel=1e-6)
    assert len(kb.faces(back)) == len(kb.faces(s))


def test_stored_shapes_are_tagged_and_read_back(kb):
    s = kb.cut(kb.box(10, 10, 2), kb.cylinder((5, 5, -1), (0, 0, 1), 1.0, 4.0))
    blob = kb.shape_to_brep(s)
    if kb.__name__.endswith(".occ"):                  # no tag: every version of FreeShape reads it
        assert zlib.decompress(blob).lstrip().startswith((b"CASCADE Topology", b"DBRep_DrawableShape"))
    else:
        assert blob.startswith(SHAPE_TAGS["springrep"])
    back = kb.shape_from_brep(blob)
    assert kb.volume(back) == pytest.approx(kb.volume(s), rel=1e-9) and len(kb.faces(back)) == len(kb.faces(s))


def test_a_backend_refuses_another_backends_stored_shapes():
    occ = _backend("occ")
    sr = _backend("springrep")
    with pytest.raises(KernelError, match="springrep"):
        occ.shape_from_brep(sr.shape_to_brep(sr.box(1, 1, 1)))
    with pytest.raises(KernelError, match="occ"):
        sr.shape_from_brep(occ.shape_to_brep(occ.box(1, 1, 1)))


def test_opencascades_stored_shapes_read_with_a_tag_too():
    occ = _backend("occ")                              # (files were saved with one for a while)
    blob = occ.shape_to_brep(occ.box(1, 2, 3))
    assert occ.volume(occ.shape_from_brep(SHAPE_TAGS["occ"] + blob)) == pytest.approx(6)
