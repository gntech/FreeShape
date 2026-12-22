"""Functions the app uses beyond the kernel's core, held to the same answers on every installed backend.

Each test checks an answer known in closed form (or a rule both backends share), so neither backend's result is
taken as the truth for the other.
"""
import importlib
import math

import numpy as np
import pytest

from freeshape.kernel.types import KernelError, Plane, std_plane


@pytest.fixture(params=["occ", "springrep"])
def kb(request):
    try:
        return importlib.import_module(f"freeshape.kernel.{request.param}")
    except ImportError as e:                        # springrep: its bindings aren't installed
        pytest.skip(f"{request.param} backend not available: {e}")


TOP, FRONT = std_plane("Top"), std_plane("Front")


def line(a, b):
    return {"type": "line", "p1": a, "p2": b}


def polygon(*pts):
    return [line(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]


def wire(kb, plane, curves):
    return kb.make_wire(kb.make_sketch_edges(plane, curves))


def area(kb, shape):
    return sum(kb.face_info(f)["area"] for f in kb.faces(shape))


# ------------------------------------------------------------------------------------------------ section view
def test_section_caps_of_a_box_with_a_hole(kb):
    part = kb.cut(kb.box(20, 10, 10), kb.cylinder((10, 5, -1), (0, 0, 1), 3, 12))
    caps = kb.section_caps(part, Plane(np.array([10.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])))
    assert sorted(round(kb.face_info(f)["area"], 6) for f in caps) == [20.0, 20.0]      # the hole parts the cut in two
    assert all(abs(kb.face_info(f)["c"][0] - 10) < 1e-9 for f in caps)
    assert all(len(kb.tessellate(f).tris) for f in caps)


def test_section_caps_missing_the_part_are_none(kb):
    assert kb.section_caps(kb.box(5, 5, 5), Plane(np.array([50.0, 0, 0]), np.array([0, 1.0, 0]),
                                                  np.array([1.0, 0, 0]))) == []


def test_section_caps_of_parts_side_by_side(kb):
    both = kb.compound([kb.box(5, 5, 5), kb.box(5, 5, 5, corner=(20, 0, 0))])
    caps = kb.section_caps(both, Plane(np.array([0, 0, 2.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])))
    assert [round(kb.face_info(f)["area"], 6) for f in caps] == [25.0, 25.0]


# ---------------------------------------------------------------------------------------- measuring and mates
def test_sphere_centre_and_radius(kb):
    ball = kb.cut(kb.sphere(5, (1, 2, 3)), kb.box(20, 20, 20, corner=(1, -8, -8)))      # half a ball
    f = next(f for f in kb.faces(ball) if kb.surface_type(f) == "sphere")
    assert np.allclose(kb.sphere_centre(f), (1, 2, 3)) and kb.sphere_radius(f) == pytest.approx(5)


def test_length_and_centroid_of_edges(kb):
    half, = kb.make_sketch_edges(TOP, [{"type": "arc", "p1": (3, 0), "pm": (0, 3), "p2": (-3, 0)}])
    n, c = kb.length_centroid(half)
    assert n == pytest.approx(3 * math.pi) and np.allclose(c, (0, 6 / math.pi, 0), atol=1e-6)
    n, c = kb.length_centroid(wire(kb, TOP, [line((0, 0), (4, 0)), line((4, 0), (4, 2))]))
    assert n == pytest.approx(6) and np.allclose(c, (8 / 3 + 0, 1 / 3, 0), atol=1e-9)


def test_tangent_at_the_middle_of_an_arc(kb):
    half, = kb.make_sketch_edges(TOP, [{"type": "arc", "p1": (3, 0), "pm": (0, 3), "p2": (-3, 0)}])
    p, v = kb.tangent_at_middle(half)
    assert np.allclose(p, (0, 3, 0), atol=1e-9)
    assert np.allclose(np.abs(v / np.linalg.norm(v)), (1, 0, 0), atol=1e-6)


def test_tangents_where_two_edges_are_closest(kb):
    if kb.__name__.endswith(".occ"):
        pytest.xfail("OpenCascade's gives a TypeError where edges are closest away from their ends")
    circle, = kb.make_sketch_edges(TOP, [{"type": "circle", "c": (0, 0), "r": 5}])
    d = math.sqrt(0.5)
    a, b = kb.tangents_at_closest(circle, kb.line_edge((10 * d, 10 * d, 0), (1, -1, 0), -4, 4))
    assert abs(float(a @ b)) == pytest.approx(1, abs=1e-6)              # nearest at 45°, where they run alongside
    assert np.allclose(np.abs(b), (d, d, 0), atol=1e-9)


# --------------------------------------------------------------------------------------------------- distances
def test_distance_from_a_plane_to_a_ball(kb):
    d, a, b = kb.min_distance(kb.plane_square(TOP, 1000), kb.sphere(5, (30, 40, 20)))
    assert d == pytest.approx(15) and np.allclose(a, (30, 40, 0), atol=1e-6) and np.allclose(b, (30, 40, 15), atol=1e-6)


@pytest.mark.parametrize("swap", [False, True])
def test_distance_from_the_middle_of_a_sketch_line(kb, swap):
    e = kb.line_edge((0, 0, 0), (1, 0, 0), -1e5, 1e5)
    pair = (e, kb.box(4, 4, 4, corner=(7, 3, 2)))
    d, *_ = kb.min_distance(*(pair[::-1] if swap else pair))
    assert d == pytest.approx(math.hypot(3, 2), abs=1e-6)


def test_distances_between_sketch_shapes(kb):
    region, = kb.sketch_regions(TOP, polygon((-100, -100), (100, -100), (100, 100), (-100, 100)))
    ring, = kb.make_sketch_edges(Plane(np.array([0, 0, 7.0]), TOP.xdir, TOP.normal), [{"type": "circle", "c": (3, 4), "r": 2}])
    assert kb.min_distance(region, ring)[0] == pytest.approx(7)
    post = kb.line_edge((3, 4, 0), (0, 0, 1), 0, 20)
    assert kb.min_distance(ring, post)[0] == pytest.approx(2)


# ------------------------------------------------------------------------------------------------------- wires
def test_a_wires_ends_and_edges(kb):
    ell = wire(kb, TOP, [line((0, 0), (4, 0)), line((4, 0), (4, 3))])
    assert not kb.wire_is_closed(ell) and kb.straight_line_ends(ell) is None
    assert [round(kb.edge_length(e), 9) for e in kb.wire_edges_in_order(ell)] == [4, 3]
    assert kb.wire_is_closed(wire(kb, TOP, polygon((0, 0), (4, 0), (4, 3))))
    a, b = kb.straight_line_ends(wire(kb, TOP, [line((1, 2), (5, 2))]))
    assert np.allclose(a, (1, 2, 0)) and np.allclose(b, (5, 2, 0))


def test_edge_key_matches_the_same_edge_run_backwards(kb):
    a, b, c = kb.make_sketch_edges(TOP, [line((0, 0), (4, 0)), line((4, 0), (0, 0)), line((0, 0), (4, 1))])
    assert kb.edge_key(a) == kb.edge_key(b) != kb.edge_key(c)


def test_wire_plane(kb):
    for f in kb.faces(kb.box(4, 5, 6)):                                 # the way its axis points, whichever side
        o, n = kb.wire_plane(kb.outer_wire(f))
        assert np.allclose(o, kb.face_info(f)["c"]) and np.allclose(n, np.abs(kb.face_info(f)["n"]), atol=1e-9)
    for f in kb.faces(kb.cylinder((0, 0, 0), (0, 0, 1), 3, 5)):         # a round one: the circle's axis
        if kb.surface_type(f) == "plane":
            assert np.allclose(kb.wire_plane(kb.outer_wire(f))[1], (0, 0, 1), atol=1e-9)
    for corner in ((4, 3), (4, -3)):
        ell = wire(kb, FRONT, [line((0, 0), (4, 0)), line((4, 0), corner)])
        assert np.allclose(kb.wire_plane(ell)[1], (0, 1, 0), atol=1e-9)
    ring = wire(kb, FRONT, [{"type": "circle", "c": (3, 2), "r": 2}])
    assert np.allclose(kb.wire_plane(ring)[1], FRONT.normal, atol=1e-9)
    straight = wire(kb, TOP, [line((0, 0), (4, 0))])
    assert np.allclose(kb.wire_plane(straight, (0, 0, 1))[1], (0, 0, 1))
    with pytest.raises(KernelError):
        kb.wire_plane(straight)


# ----------------------------------------------------------------------------------- surfaces swept from curves
PATH = [line((0, 0), (0, 10))]                                          # up from the origin, on Front


@pytest.mark.parametrize("curves, length", [
    ([line((-2, 0), (3, 0))], 5),
    ([line((-2, 0), (3, 0)), line((3, 0), (3, 4))], 9),
    ([{"type": "arc", "p1": (3, 0), "pm": (0, 3), "p2": (-3, 0)}], 3 * math.pi),
    ([{"type": "circle", "c": (0, 0), "r": 2}], 4 * math.pi),
])
def test_curves_swept_along_a_straight_path(kb, curves, length):
    out = kb.sweep_curves([wire(kb, TOP, curves)], wire(kb, FRONT, PATH))
    assert not kb.solids(out) and area(kb, out) == pytest.approx(10 * length, rel=1e-6)


def test_a_curve_swept_round_a_bend(kb):
    bend = wire(kb, FRONT, [line((0, 0), (0, 5)), {"type": "arc", "p1": (0, 5), "p2": (8, 13),
                                                   "pm": (8 - 8 * math.sqrt(0.5), 5 + 8 * math.sqrt(0.5))}])
    out = kb.sweep_curves([wire(kb, TOP, [{"type": "circle", "c": (0, 0), "r": 2}])], bend)
    assert area(kb, out) == pytest.approx(math.tau * 2 * (5 + 4 * math.pi), rel=1e-6)          # Pappus


def test_several_curves_swept_stay_separate_surfaces(kb):
    w = [wire(kb, TOP, [line((x, 0), (x, 3))]) for x in (0, 10)]
    out = kb.sweep_curves(w, wire(kb, FRONT, PATH))
    assert len(kb.faces(out)) == 2 and area(kb, out) == pytest.approx(60)


# ---------------------------------------------------------------------------- which way swept surfaces face
def facing(kb, sheet, at):
    f = min(kb.faces(sheet), key=lambda f: kb.point_distance(at, f))
    return kb.surface_point_normal(f, at)[1]


@pytest.mark.parametrize("depth", [4, -4])
def test_an_extruded_surface_faces_its_way_crossed_with_the_curve(kb, depth):
    sheet = kb.extrude([wire(kb, TOP, [line((0, 0), (6, 0))])], TOP.normal, depth)
    assert np.allclose(facing(kb, sheet, (3, 0, depth / 2)), np.cross((0, 0, depth / 4), (1, 0, 0)), atol=1e-9)


@pytest.mark.parametrize("axis", [(0, 0, 1), (0, 0, -1)])
@pytest.mark.parametrize("angle", [90, -90, 360])
def test_a_revolved_surface_faces_its_way_crossed_with_the_curve(kb, axis, angle):
    sheet = kb.revolve([wire(kb, FRONT, [line((5, 0), (5, 8))])], (0, 0, 0), axis, angle)
    going = np.cross(axis, (1, 0, 0)) * np.sign(angle)
    want = float(np.cross(going, (0, 0, 1)) @ (1, 0, 0))                # outward (1) or inward (-1)
    t = math.radians(min(angle, 180) / 2) * axis[2]
    out = np.array([math.cos(t), math.sin(t), 0])
    assert np.allclose(facing(kb, sheet, 5 * out + (0, 0, 4)), want * out, atol=1e-6)


@pytest.mark.parametrize("curve, at, want", [
    (line((-2, 0), (3, 0)), (0, 0, 5), (0, -1, 0)),
    (line((3, 0), (-2, 0)), (0, 0, 5), (0, 1, 0)),
    ({"type": "arc", "p1": (3, 0), "pm": (0, 3), "p2": (-3, 0)}, (0, 3, 5), (0, 1, 0)),
    ({"type": "circle", "c": (0, 0), "r": 2}, (0, 2, 5), (0, 1, 0)),
])
def test_a_swept_curve_faces_the_curve_crossed_with_the_path(kb, curve, at, want):
    sheet = kb.sweep_curves([wire(kb, TOP, [curve])], wire(kb, FRONT, PATH))
    assert np.allclose(facing(kb, sheet, at), want, atol=1e-6)


# ----------------------------------------------------------------------------------------------------- sketches
def test_a_spline_runs_as_the_cubic_through_its_end_points(kb):
    """Points of one cubic: the curve through them is that cubic, not one that straightens at its ends."""
    x = np.array([0.0, 1, 2, 3, 4])
    pts = [(float(a), 0.0) for a in x]                                  # evenly spaced along a line: stays on it
    assert np.allclose(kb.spline_sample(pts)[:, 1], 0, atol=1e-12)
    loop = [(0, 0), (30, 5), (20, 20), (3, 10)]
    region, = kb.sketch_regions(TOP, [{"type": "spline", "pts": loop, "closed": True}])
    p = kb.spline_sample(loop, True, 512)
    shoelace = abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])) / 2
    assert kb.face_info(region)["area"] == pytest.approx(shoelace, rel=1e-3) == pytest.approx(614.2, abs=0.3)


@pytest.mark.parametrize("arcs, areas", [
    ([{"type": "circle", "c": (0, 0), "r": 10}, {"type": "arc", "p1": (10, 0), "pm": (0, 10), "p2": (-10, 0)}],
     [50 * math.pi, 50 * math.pi]),
    ([{"type": "arc", "p1": (10, 0), "pm": (0, 10), "p2": (-10, 0)}] * 2, [50 * math.pi]),
])
def test_arcs_traced_over_each_other_still_bound_regions(kb, arcs, areas):
    got = kb.sketch_regions(TOP, arcs + [line((-10, 0), (10, 0))])
    assert sorted(kb.face_info(f)["area"] for f in got) == pytest.approx(areas)


@pytest.mark.parametrize("pts", [((0, 0), (10, 0), (10, 10), (0, 10)), ((0, 10), (10, 10), (10, 0), (0, 0))])
def test_a_thin_walls_side_does_not_depend_on_how_the_outline_was_drawn(kb, pts):
    def ring(side):
        outer, inner = kb.thin_outlines(wire(kb, TOP, polygon(*pts)), 2, side, TOP.normal)
        return [round(kb.face_info(kb.flat_face_in_wire(w, TOP.normal))["area"], 6) for w in (outer, inner)]
    assert ring("one") == [196, 100] and ring("other") == [100, 36]


def test_points_spaced_along_an_ellipse(kb):
    w = wire(kb, TOP, [{"type": "ellipse", "c": (0, 0), "major": (50, 0), "r": 5}])
    _f, length, closed = kb.wire_frames(w, [0])
    frames, _l, _c = kb.wire_frames(w, [length * k / 4 for k in range(4)])
    assert closed and np.allclose([p for p, _t in frames], [(50, 0, 0), (0, 5, 0), (-50, 0, 0), (0, -5, 0)], atol=1.5)
    eighth, = kb.wire_frames(w, [length / 8])[0]
    t = np.linspace(0, math.pi / 2, 20001)                              # half a quarter's length, measured by hand
    far = np.concatenate([[0], np.cumsum(np.hypot(50 * np.diff(np.cos(t)), 5 * np.diff(np.sin(t))))])
    a = np.interp(far[-1] / 2, far, t)
    assert np.allclose(eighth[0], (50 * math.cos(a), 5 * math.sin(a), 0), atol=1.5)


# ----------------------------------------------------------------------------------------- glued solids, drawings
def test_glued_solids_stay_glued_when_moved_and_stored(kb):
    glued = kb.glue_solids([kb.box(10, 10, 10), kb.box(10, 10, 10, corner=(10, 0, 0))])
    want = {"FACE": 11, "EDGE": 20}
    shifted = kb.translate(glued, (5, 0, 0))
    turned = kb.rotate(shifted, (0, 0, 0), (0, 0, 1), 30)
    for shape in (glued, shifted, turned, kb.shape_from_brep(kb.shape_to_brep(turned))):
        n = kb.topology_counts(shape)
        assert {k: n[k] for k in want} == want
        assert kb.volume(shape) == pytest.approx(2000)
    drilled = kb.cut(shifted, kb.cylinder((10, 5, -1), (0, 0, 1), 2, 12))
    assert kb.volume(drilled) == pytest.approx(1000 - 20 * math.pi + 1000 - 20 * math.pi)


def test_small_holes_in_a_long_beam_are_drawn_round(kb):
    beam = kb.box(10000, 100, 10)
    for x, r in ((100, 1.5), (5000, 5), (5000, 5.15)):
        depth = 12 if r != 5.15 else 6
        beam = kb.cut(beam, kb.cylinder((x, 50, 11 - depth), (0, 0, 1), r, depth))
    drawn = kb.hlr_project(beam, (0, 0, -1), (0, 1, 0))
    got = {round(c[2], 6) for c in drawn["visible"] + drawn["hidden"] if c[0] == "circle"}
    assert got == {1.5, 5.0, 5.15}


def test_refused_booleans_are_kernel_errors(kb):
    region, = kb.sketch_regions(TOP, polygon((0, 0), (5, 0), (5, 5), (0, 5)))
    sheet = kb.extrude([wire(kb, TOP, [line((0, 0), (6, 0))])], TOP.normal, 4)
    for a, b in ((kb.box(5, 5, 5), sheet), (region, kb.box(5, 5, 5))):
        try:
            kb.cut(a, b)
        except KernelError:
            pass                                                        # refusing is fine; crashing isn't


def test_springrep_says_what_to_use_instead_of_brep_files():
    kernel = pytest.importorskip("freeshape.kernel.springrep", reason="springrep bindings not installed")
    assert set(kernel.WHY_NOT) == {"import_brep", "export_brep"}
    assert all("STEP" in why for why in kernel.WHY_NOT.values())
