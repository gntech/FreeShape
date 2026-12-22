"""The geometry kernel on springrep, through the springrep-py bindings.

It supplies the core the contract tests hold every backend to (tests/test_kernel_contract.py) and nearly all of the
rest the app uses (tests/test_kernel_backend_parity.py).

Handles:
- Body: a springrep Brep (one solid, or several held together: a compound).
- Sub: one face, edge or vertex of a Body, by its index in the body's arena. Two Subs are the same when they
  are of one Body and have one index.
- SketchFace: a planar region of a sketch, not swept yet: the sketch's Plane and a springrep Region in its
  (u, v) coordinates.

springrep names every face after the operation that made it ("extrude3.c2", "fillet1.round_0"), and later
operations keep the names: face_names() gives them. The feature's number goes up with every operation, so a name
holds within one rebuild only; naming.py is what finds faces again after one.

Not supported yet (they raise NotSupported, a KernelError): splitting faces, fills through guide points, surfaces
fitted to points, sweeping along splines or with most sweep controls, sweeping a solid's edges into surfaces, and
OpenCascade's own .brep files.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import springrep_py as sr

from .types import (  # noqa: F401  (shared by every backend)
    KernelError, NotSupported, Plane, std_plane, Mesh, SURFACE_CODE, CURVE_CODE, STL_RESOLUTIONS, SWEEP_CONTROLS,
    MAX_FIT_POINTS, ISO_PITCH, tag_shape_blob, untag_shape_blob)
from .common import THREAD_H, angle_about, any_perpendicular, thread_depth, view_axes  # noqa: F401
from .common import _HLR_CACHE, _drop_covered, hlr_cached, hlr_key, hlr_store  # noqa: F401
from . import recipes as _R
from . import nurbs2d as _N

EDGE_ANGLE = 0.1
# What the app tells the user instead of the general "can't do this yet", for functions left out on purpose
WHY_NOT = {name: ".brep files are OpenCascade's own format, which the springrep geometry kernel can't "
                 f"{verb} - use STEP instead" for name, verb in (("import_brep", "read"), ("export_brep", "write"))}
_names = itertools.count(1)


def _feature(kind: str) -> str:
    """A fresh feature name for springrep's face names: box1, extrude2, ..."""
    return f"{kind}{next(_names)}"


def _k(fn):
    """springrep's errors as the kernel's."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except sr.SpringrepError as e:
            raise KernelError(str(e)) from e
    return wrapper


# ---------------------------------------------------------------------------------------------------- handles
class Body:
    """A springrep arena. made: for a sheet swept from sketch curves, how it was made (plane, (u, v) segments,
    sweep vector), so a split can cut with the solid on one side of it. pieces: for solids put together side by
    side (a compound), the solids as they were, so taking it apart gives the same ones back. glue: for glued
    solids (glue_solids), the faces where they touch, each (face, face, [(edge, edge), ...]): one face of each
    solid, the two counted once as the shared face they stand for."""
    __slots__ = ("b", "made", "pieces", "glue")

    def __init__(self, b, made=None, pieces=None, glue=None):
        self.b, self.made, self.pieces, self.glue = b, made, pieces, glue

    def __repr__(self):
        return f"<springrep Body {self.b!r}>"


class Sub:
    __slots__ = ("body", "kind", "i")

    def __init__(self, body: Body, kind: str, i: int):
        self.body, self.kind, self.i = body, kind, i

    def __repr__(self):
        return f"<springrep {self.kind} {self.i} of {self.body.b!r}>"


class SketchFace:
    __slots__ = ("plane", "region", "_loops")

    def __init__(self, plane: Plane, region):
        self.plane, self.region, self._loops = plane, region, None

    def loops(self):
        """The region's loops (outline first), each a list of segment tuples in (u, v)."""
        if self._loops is None:
            self._loops = self.region.loops()
        return self._loops

    def __repr__(self):
        return f"<springrep sketch region on {self.plane.origin.tolist()}>"


class SketchEdge:
    """One boundary segment of a sketch region: loop `loop`, segment `k`."""
    __slots__ = ("face", "loop", "k")

    def __init__(self, face: SketchFace, loop: int, k: int):
        self.face, self.loop, self.k = face, loop, k

    def seg(self):
        return self.face.loops()[self.loop][self.k]

    def points(self, ts):
        """World points and derivatives at parameters ts in [0, 1]."""
        p, d = _seg_points(self.seg(), np.asarray(ts, float))
        pl = self.face.plane
        x, y = np.asarray(pl.xdir, float), np.asarray(pl.ydir, float)
        return np.asarray(pl.origin, float) + np.outer(p[:, 0], x) + np.outer(p[:, 1], y), \
            np.outer(d[:, 0], x) + np.outer(d[:, 1], y)


class SketchWire:
    """One loop of a sketch region."""
    __slots__ = ("face", "loop")

    def __init__(self, face: SketchFace, loop: int):
        self.face, self.loop = face, loop


class Group:
    """Shapes held together that aren't all solids (sketch regions, say): a compound."""
    __slots__ = ("items",)

    def __init__(self, items):
        self.items = list(items)


class Extended:
    """A curved face's whole surface, made big enough to cut right through a part: held as the solid it bounds
    (a long cylinder, a cone, a sphere). Its faces are the curved ones; cutting with it keeps what is inside the
    solid and what is outside."""
    __slots__ = ("body",)

    def __init__(self, body: Body):
        self.body = body


def _body(shape, what="a solid") -> Body:
    if isinstance(shape, Body):
        return shape
    raise KernelError(f"springrep backend: expected {what}, got {type(shape).__name__}")


def _frame(origin, z, x):
    return sr.Frame(tuple(map(float, origin)), tuple(map(float, z)), tuple(map(float, x)))


def _plane_frame(plane: Plane, shift=0.0):
    return _frame(np.asarray(plane.origin, float) + shift * np.asarray(plane.normal, float), plane.normal, plane.xdir)


def _x_for(z):
    """Any unit direction square to z."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = a - (a @ z) * z
    return x / np.linalg.norm(x)


# ---------------------------------------------------------------------------------------------------- construction
@_k
def box(dx, dy, dz, corner=None):
    o = np.zeros(3) if corner is None else np.asarray(corner, float)
    return Body(sr.block(_frame(o, (0, 0, 1), (1, 0, 0)), (float(dx), float(dy), float(dz)), _feature("box")))


@_k
def cylinder(base, direction, radius, height):
    return Body(sr.cylinder(_frame(base, direction, _x_for(direction)), float(radius), float(height),
                            _feature("cylinder")))


@_k
def sphere(radius, centre):
    return Body(sr.sphere(_frame(centre, (0, 0, 1), (1, 0, 0)), float(radius), _feature("sphere")))


@_k
def cone(base, direction, r1, r2, height):
    return Body(sr.cone(_frame(base, direction, _x_for(direction)), float(r1), float(r2), float(height),
                        _feature("cone")))


# ---------------------------------------------------------------------------------------------------- sketches
def _arc_through(p1, pm, p2):
    """(centre, radius, start angle, sweep) of the circle arc from p1 through pm to p2; None if they're in line."""
    (ax, ay), (bx, by), (cx, cy) = p1, pm, p2
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-14:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    a0 = math.atan2(ay - uy, ax - ux)
    dm = (math.atan2(by - uy, bx - ux) - a0) % math.tau
    d2 = (math.atan2(cy - uy, cx - ux) - a0) % math.tau
    sweep = d2 if dm < d2 else -(math.tau - d2)
    return (ux, uy), r, a0, sweep


class _Seg:
    """An open sketch curve in (u, v), as a region segment either way round."""
    __slots__ = ("kind", "data", "start", "end", "name")

    def __init__(self, kind, data, start, end, name):
        self.kind, self.data, self.start, self.end, self.name = kind, data, start, end, name

    def reversed(self):
        if self.kind == "line":
            a, b = self.data
            return _Seg("line", (b, a), self.end, self.start, self.name)
        if self.kind == "nurbs":
            return _Seg("nurbs", self.data.reversed(), self.end, self.start, self.name)
        c, r, a0, sw = self.data
        return _Seg("arc", (c, r, a0 + sw, -sw), self.end, self.start, self.name)

    def leaving(self):
        """(direction angle in [0, 2π), signed curvature) as the segment leaves its start: tangent arms are told
        apart by which way they turn."""
        if self.kind == "line":
            (ax, ay), (bx, by) = self.data
            return math.atan2(by - ay, bx - ax) % math.tau, 0.0
        if self.kind == "nurbs":
            _p, d1, d2 = self.data.ders(0.0)
            d1, d2 = d1[0], d2[0]
            sp = math.hypot(*d1)
            return math.atan2(d1[1], d1[0]) % math.tau, float(d1[0] * d2[1] - d1[1] * d2[0]) / sp ** 3
        _c, r, a0, sw = self.data
        heading = a0 + (math.pi / 2 if sw > 0 else -math.pi / 2)
        return heading % math.tau, (1.0 if sw > 0 else -1.0) / r

    def tuple(self):
        if self.kind == "line":
            return ("line", self.data[0], self.data[1], self.name)
        if self.kind == "nurbs":
            return self.data.tuple(self.name)
        c, r, a0, sw = self.data
        return ("arc", c, r, a0, sw, self.name)


def _free_curve(c):
    """A spline or ellipse sketch curve dict as a plane NURBS curve; None if it's too small to be one."""
    t = c["type"]
    if t == "spline":
        if c.get("poles"):
            return _N.on_poles(c["pts"], c.get("closed", False), c.get("weights"))
        return _N.through(c["pts"], c.get("closed", False))
    if t in ("ellipse", "ellipse_arc"):
        ax = np.asarray(c["major"], float)
        if np.linalg.norm(ax) < 1e-7 or abs(float(c["r"])) < 1e-7:
            return None
        t1, t2 = (0.0, math.tau) if t == "ellipse" else (float(c["t1"]), float(c["t2"]))
        return _N.ellipse_arc(c["c"], ax, abs(float(c["r"])), t1, t2)
    raise NotSupported(f"springrep backend: {t} curves in sketches aren't supported yet")


def _text_placed(c):
    """A sketch text curve's glyph contours where the text sits: [[("line", a, b) or ("nurbs", curve)]]."""
    from . import fonts
    key = c["key"]
    a = math.radians(float(c.get("angle", 0.0)))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    p = np.asarray(c["p"], float)

    def at(q):
        return tuple(map(float, R @ np.asarray(q, float) + p))
    out = []
    for contour in fonts.text_contours(*key):
        segs = []
        for sg in contour:
            if sg[0] == "line":
                segs.append(("line", at(sg[1]), at(sg[2])))
            else:
                ctrl = [at(q) for q in sg[1]]
                deg = len(ctrl) - 1
                segs.append(("nurbs", _N.Nurbs(deg, [0.0] * (deg + 1) + [1.0] * (deg + 1), ctrl)))
        out.append(segs)
    return out


def text_outlines(text, font="Arial", size=10.0, bold=False, italic=False) -> list:
    """The text's outlines as 2D polylines (bottom-left at the origin), for drawing in the sketch."""
    from . import fonts
    out = []
    for contour in fonts.text_contours(text, font, size, bold, italic):
        pts = [contour[0][1] if contour[0][0] == "line" else contour[0][1][0]]
        for sg in contour:
            if sg[0] == "line":
                pts.append(sg[2])
            else:
                deg = len(sg[1]) - 1
                c = _N.Nurbs(deg, [0.0] * (deg + 1) + [1.0] * (deg + 1), sg[1])
                pts.extend(map(tuple, c.at(np.linspace(0.0, 1.0, 9))[1:]))
        out.append(np.array(pts, float))
    return out


def text_extent(text, font="Arial", size=10.0, bold=False, italic=False):
    """(lo, hi) corners of the box around the text, in its own coordinates (bottom-left of the first letter
    at the origin). Empty text gets a small box so it can still be found and clicked."""
    loops = text_outlines(text, font, size, bold, italic)
    if not loops:
        return np.array([0.0, 0.0]), np.array([size * 0.6, size * 0.7])
    pts = np.vstack(loops)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return np.array([min(lo[0], 0.0), min(lo[1], 0.0)]), np.array([hi[0], max(hi[1], size * 0.7)])


def _letter_holes_dropped(faces_, curves):
    """The regions without the empty middles of letters (the inside of an "o", "e", "A" …): a region inside a
    glyph's outline where the glyph has no material. Extruding text then gives letters, not discs."""
    polys = [np.array([q for sg in contour for q in ((sg[1],) if sg[0] == "line" else
                                                     map(tuple, sg[1].at(np.linspace(0.0, 1.0, 9))[:-1]))], float)
             for c in curves if c.get("type") == "text" for contour in _text_placed(c)]
    if not polys:
        return faces_
    out = []
    for f in faces_:
        q = _inside_point(f.region)
        if q is not None:
            winds = [_winding(pg, q) for pg in polys]
            if any(abs(w) > 0.5 for w in winds) and abs(sum(winds)) < 0.5:
                continue
        out.append(f)
    return out


def _inside_point(region):
    """A point just inside a region, beside its outline; None if none is found."""
    for sg in region.loops()[0]:
        p, d = _seg_points(sg, np.array([0.5]))
        n = np.array([-d[0][1], d[0][0]])
        ln = float(np.linalg.norm(n))
        if ln < 1e-15:
            continue
        for eps in (1e-3, 1e-5):
            q = p[0] + n / ln * eps * max(1.0, float(np.linalg.norm(d[0])))
            if region.contains(tuple(q)):
                return q
    return None


def _nurbs_seg(curve, name):
    a, b = tuple(map(float, curve.at(0.0))), tuple(map(float, curve.at(1.0)))
    if math.dist(a, b) < 1e-9:
        b = a                                               # closed: one node, the same object at both ends
    return _Seg("nurbs", curve, a, b, name)


def _sketch_curves(curves):
    """(closed circles as loops, open segments) of the sketch; NotSupported for curves this backend can't sweep.
    Closed free curves (a closed spline, an ellipse) come with the open segments, their start the same object as
    their end."""
    circles, segs = [], []
    for i, c in enumerate(curves):
        name = str(c.get("id", f"c{i}"))
        t = c.get("type")
        if t == "line":
            a, b = tuple(map(float, c["p1"])), tuple(map(float, c["p2"]))
            if math.dist(a, b) > 1e-7:
                segs.append(_Seg("line", (a, b), a, b, name))
        elif t == "circle":
            if c["r"] > 1e-7:
                circles.append([("circle", tuple(map(float, c["c"])), float(c["r"]), name)])
        elif t == "arc":
            p1, pm, p2 = (tuple(map(float, c[k])) for k in ("p1", "pm", "p2"))
            arc = _arc_through(p1, pm, p2)
            if arc is not None:
                segs.append(_Seg("arc", arc, p1, p2, name))
        elif t == "text":
            for ci, contour in enumerate(_text_placed(c)):
                for k, sg in enumerate(contour):
                    nm = f"{name}.{ci}.{k}"
                    if sg[0] == "line":
                        segs.append(_Seg("line", (sg[1], sg[2]), sg[1], sg[2], nm))
                    else:
                        segs.append(_nurbs_seg(sg[1], nm))
        else:
            fc = _free_curve(c)
            if fc is not None and fc.length() > 1e-7:
                segs.append(_nurbs_seg(fc, name))
    return circles, segs


def _arc_param(data, p):
    """Where point p (on the arc's circle) is along the arc (c, r, a0, sweep), 0 at its start, 1 at its end."""
    c, r, a0, sw = data
    ang = math.atan2(p[1] - c[1], p[0] - c[0])
    d = (ang - a0) % math.tau if sw > 0 else (a0 - ang) % math.tau
    if d > abs(sw) and (math.tau - d) * r < 1e-9 * max(1.0, r):
        d = 0.0                                             # just before the start: at it
    return d / abs(sw)


def _meetings(a: _Seg, b: _Seg, tol):
    """[(t on a, t on b)] where segments a and b meet (crossing or touching), params in [0, 1]."""
    out = []
    if a.kind == "nurbs" or b.kind == "nurbs":
        return _N.meetings(_seg_fn(a), _seg_fn(b), tol)
    if a.kind == "line" and b.kind == "line":
        (p, q), (r, s) = a.data, b.data
        d1, d2 = np.subtract(q, p), np.subtract(s, r)
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-14 * max(1.0, float(d1 @ d1 + d2 @ d2)):
            # parallel: lying along one line, each is split where the other ends on it
            l1, l2 = float(d1 @ d1), float(d2 @ d2)
            w = np.subtract(r, p)
            if l1 < 1e-300 or l2 < 1e-300 or abs(w[0] * d1[1] - w[1] * d1[0]) / math.sqrt(l1) > tol:
                return out
            for t in (float(np.subtract(r, p) @ d1) / l1, float(np.subtract(s, p) @ d1) / l1):
                out.append((t, float(np.subtract(p, r) @ d2 + t * (d1 @ d2)) / l2))
            for u in (float(np.subtract(p, r) @ d2) / l2, float(np.subtract(q, r) @ d2) / l2):
                out.append((float(np.subtract(r, p) @ d1 + u * (d2 @ d1)) / l1, u))
            return out
        w = np.subtract(r, p)
        t, u = (w[0] * d2[1] - w[1] * d2[0]) / den, (w[0] * d1[1] - w[1] * d1[0]) / den
        out.append((t, u))
    elif a.kind == "line" or b.kind == "line":
        flip = a.kind != "line"
        ln, arc = (b, a) if flip else (a, b)
        (p, q), (c, r, _a0, _sw) = ln.data, arc.data
        d = np.subtract(q, p)
        f = np.subtract(p, c)
        A, B, C = float(d @ d), 2 * float(f @ d), float(f @ f) - r * r
        disc = B * B - 4 * A * C
        if disc < -tol * tol * A:
            return out
        root = math.sqrt(max(disc, 0.0))
        for t in {(-B - root) / (2 * A), (-B + root) / (2 * A)}:
            pt = np.add(p, t * d)
            u = _arc_param(arc.data, pt)
            out.append((u, t) if flip else (t, u))
    else:
        (c1, r1, _, _), (c2, r2, _, _) = a.data, b.data
        dv = np.subtract(c2, c1)
        dist = float(np.linalg.norm(dv))
        if dist < tol and abs(r1 - r2) < tol:
            # along one circle: each is split where the other ends on it (as lines on one line are)
            for x, y, turned in ((a, b, False), (b, a, True)):
                for v, pt in ((0.0, y.start), (1.0, y.end)):
                    u = _arc_param(x.data, pt)
                    out.append((v, u) if turned else (u, v))
            return out
        if dist < tol or dist > r1 + r2 + tol or dist < abs(r1 - r2) - tol:
            return out
        x = (dist * dist + r1 * r1 - r2 * r2) / (2 * dist)
        h = math.sqrt(max(r1 * r1 - x * x, 0.0))
        m = np.add(c1, dv * (x / dist))
        perp = np.array([-dv[1], dv[0]]) / dist
        for pt in {tuple(m + h * perp), tuple(m - h * perp)}:
            out.append((_arc_param(a.data, pt), _arc_param(b.data, pt)))
    return out


def _seg_fn(s: _Seg):
    """s -> (points, derivatives) of a sketch segment, s in [0, 1]."""
    if s.kind == "nurbs":
        return lambda ts: s.data.ders(ts)[:2]
    tup = s.tuple()
    return lambda ts: _seg_points(tup, np.asarray(ts, float))


def _seg_at(s: _Seg, t):
    if s.kind == "line":
        (p, q) = s.data
        return tuple(np.add(p, t * np.subtract(q, p)))
    if s.kind == "nurbs":
        return tuple(map(float, s.data.at(t)))
    c, r, a0, sw = s.data
    return (c[0] + r * math.cos(a0 + sw * t), c[1] + r * math.sin(a0 + sw * t))


def _split_at_meetings(circles, segs, tol):
    """The sketch's curves split wherever one meets another away from its ends (crossings, and curves ending on
    another's middle), as OpenCascade's sketch faces are. A circle met by nothing stays a loop on its own."""
    whole = [_Seg("arc", (c[1], c[2], 0.0, math.tau), None, None, c[3]) for (c,) in circles]
    for w in whole:
        w.start = w.end = _seg_at(w, 0.0)
    allsegs = segs + whole
    cuts = [[] for _ in allsegs]
    lens = [_seg_len(x) for x in allsegs]

    def on(k, v):
        closed = allsegs[k].start is allsegs[k].end
        return closed or -tol <= v * lens[k] <= lens[k] + tol

    def inner(k, v):
        closed = allsegs[k].start is allsegs[k].end
        return closed or tol < v * lens[k] < lens[k] - tol
    for i in range(len(allsegs)):
        for j in range(i + 1, len(allsegs)):
            for t, u in _meetings(allsegs[i], allsegs[j], tol):
                if on(i, t) and on(j, u):
                    for k, v in ((i, t), (j, u)):
                        if inner(k, v):
                            cuts[k].append(min(max(v, 0.0), 1.0))
    new_circles, out = [], []
    for k, sg in enumerate(allsegs):
        closed = sg.start is sg.end
        ts = sorted(set(round(t, 12) for t in cuts[k]))
        if not ts:
            if closed and sg.kind == "nurbs":
                new_circles.append([sg.tuple()])
            elif closed:
                new_circles.append([("circle", sg.data[0], sg.data[1], sg.name)])
            else:
                out.append(sg)
            continue
        if closed and sg.kind == "nurbs":
            inner_ts = [t for t in ts if 1e-12 < t < 1 - 1e-12]
            bounds = [0.0] + inner_ts + [1.0]
            for t0, t1 in zip(bounds, bounds[1:]):
                piece = _nurbs_seg(sg.data.trimmed(t0, t1), sg.name)
                if _seg_len(piece) > tol:
                    out.append(piece)
            continue
        if closed:
            c, r, _a0, _sw = sg.data
            a0 = sg.data[2] + math.tau * ts[0]
            sg = _Seg("arc", (c, r, a0, math.tau), None, None, sg.name)
            ts = [t - ts[0] for t in ts[1:]]
        bounds = [0.0] + [t for t in ts if 1e-12 < t < 1 - 1e-12] + [1.0]
        for t0, t1 in zip(bounds, bounds[1:]):
            if sg.kind == "nurbs":
                out.append(_nurbs_seg(sg.data.trimmed(t0, t1), sg.name)) if (t1 - t0) > 1e-12 else None
                continue
            if sg.kind == "line":
                a, b = _seg_at(sg, t0), _seg_at(sg, t1)
                piece = _Seg("line", (a, b), a, b, sg.name)
            else:
                c, r, a0, sw = sg.data
                d = (c, r, a0 + sw * t0, sw * (t1 - t0))
                piece = _Seg("arc", d, None, None, sg.name)
                piece.start, piece.end = _seg_at(piece, 0.0), _seg_at(piece, 1.0)
            if _seg_len(piece) > tol:
                out.append(piece)
    return new_circles, out


def _seg_len(s: _Seg) -> float:
    if s.kind == "line":
        return math.dist(*s.data)
    if s.kind == "nurbs":
        return s.data.length()
    return s.data[1] * abs(s.data[3])


def _sketch_loops(curves, cells=False):
    """The loops bounding the faces the sketch's curves enclose, each a list of region segment tuples running
    counter-clockwise: the bounded faces of the planar graph whose nodes are the curves' ends. (Curves that cross
    inside themselves aren't split here: the region booleans in sketch_regions sort out loops that overlap.)
    cells: instead [(loop, signed area, component)] of every face round each connected piece of the drawing,
    the clockwise (negative) one of each piece its outline seen from outside; closed curves on their own are a
    piece each, given counter-clockwise only."""
    circles, segs = _sketch_curves(curves)
    scale = max([abs(x) for s in segs for x in (*s.start, *s.end)]
                + [abs(c[1][k]) + c[2] for (c,) in circles for k in (0, 1)] + [1.0])
    tol = 1e-6 * scale
    circles, segs = _split_at_meetings(circles, segs, tol)
    nodes: list = []

    def node(p):
        for k, q in enumerate(nodes):
            if math.dist(p, q) < tol:
                return k
        nodes.append(p)
        return len(nodes) - 1
    for sg in segs:                                       # ends of every curve first: meetings snap onto them
        node(sg.start), node(sg.end)
    ends = [(node(s.start), node(s.end)) for s in segs]
    for k, sg in enumerate(segs):                         # each piece's ends exactly at its nodes
        if sg.kind == "line":
            a, b = nodes[ends[k][0]], nodes[ends[k][1]]
            segs[k] = _Seg("line", (a, b), a, b, sg.name)
    alive = {k for k, (a, b) in enumerate(ends) if a != b}
    same_as: dict = {}                                    # a piece two overlapping curves both give: once
    for k in sorted(alive):
        middle = _seg_at(segs[k], 0.5)
        twins = same_as.setdefault((*sorted(ends[k]), segs[k].kind), [])
        if any(math.dist(middle, m) < 10 * tol for m in twins):
            alive.discard(k)
        else:
            twins.append(middle)
    while True:                                          # chains that lead nowhere bound nothing
        degree: dict = {}
        for k in alive:
            for n in ends[k]:
                degree[n] = degree.get(n, 0) + 1
        dead = {k for k in alive if any(degree[n] < 2 for n in ends[k])}
        if not dead:
            break
        alive -= dead
    # half-edges: (segment, forward); round each node, in counter-clockwise order of leaving
    arms: dict = {}
    for k in alive:
        for fwd in (True, False):
            s = segs[k] if fwd else segs[k].reversed()
            a = ends[k][0] if fwd else ends[k][1]
            ang, curv = s.leaving()
            arms.setdefault(a, []).append((round(ang, 9), curv, k, fwd))
    for a in arms:
        arms[a].sort()
    where = {(k, fwd): (a, i) for a, lst in arms.items() for i, (_x, _y, k, fwd) in enumerate(lst)}
    parent = list(range(len(nodes)))

    def _root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for k in alive:
        parent[_root(ends[k][0])] = _root(ends[k][1])
    loops, seen = [], set()
    for h in where:
        if h in seen:
            continue
        cycle, cur = [], h
        while cur not in seen:
            seen.add(cur)
            cycle.append(cur)
            k, fwd = cur
            v = ends[k][1] if fwd else ends[k][0]
            _a, i = where[(k, not fwd)]                  # the way back, round the node it ends at
            lst = arms[v]
            _x, _y, k2, f2 = lst[(i - 1) % len(lst)]     # the next arm clockwise: the face on our left
            cur = (k2, f2)
        if cur != h:
            continue                                     # (can't happen on a pruned graph; be safe)
        loop = [(segs[k] if fwd else segs[k].reversed()).tuple() for k, fwd in cycle]
        area = _loop_area(loop)
        if cells:
            if abs(area) > tol * tol:
                loops.append((loop, area, ("n", _root(ends[cycle[0][0]][0]))))
        elif area > tol * tol:                           # bounded faces run counter-clockwise; the outside doesn't
            loops.append(loop)
    if cells:
        circles = [[("arc", x[1], x[2], 0.0, math.tau, x[3]) if x[0] == "circle" else x for x in c] for c in circles]
        return [(_ccw(c), abs(_loop_area(c)), ("c", i)) for i, c in enumerate(circles)] + loops
    return circles + loops


def _seg_quad(s):
    """Gauss points and weights on [0, 1] for integrating along a segment tuple: per knot span of a free curve."""
    ts, w = (_GL_X + 1) / 2, _GL_W / 2
    if s[0] != "nurbs":
        return ts, w
    c = _seg_nurbs(s)
    a, b = c.domain
    br = np.unique(np.clip((c.knots - a) / (b - a), 0.0, 1.0))
    return (np.concatenate([x0 + (x1 - x0) * ts for x0, x1 in zip(br, br[1:])]),
            np.concatenate([(x1 - x0) * w for x0, x1 in zip(br, br[1:])]))


def _loop_area(loop) -> float:
    a = 0.0
    for s in loop:
        ts, w = _seg_quad(s)
        p, d = _seg_points(s, ts)
        a += 0.5 * float(np.sum(w * (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0])))
    return a


def _has_free(loop) -> bool:
    return any(x[0] == "nurbs" for x in loop)


def _loop_polygon(loop):
    pts = []
    for x in loop:
        pts.append(_seg_points(x, np.linspace(0.0, 1.0, 64 if x[0] != "line" else 2)[:-1])[0])
    return np.vstack(pts)


def _winding(poly, q) -> float:
    d = poly - np.asarray(q, float)
    a = np.arctan2(d[:, 1], d[:, 0])
    da = np.diff(np.concatenate([a, a[:1]]))
    return float(np.sum((da + math.pi) % math.tau - math.pi) / math.tau)


class FreeRegion:
    """A sketch region with spline or ellipse edges, which springrep's region booleans don't take: an outline
    (counter-clockwise) and holes (clockwise), as segment tuples. It sweeps as one profile."""
    __slots__ = ("_loops",)

    def __init__(self, loops):
        self._loops = [[(*x[:-1], [x[-1]] if isinstance(x[-1], str) else list(x[-1])) for x in lp] for lp in loops]

    def loops(self):
        return self._loops

    def is_empty(self):
        return False

    def pieces(self):
        return [self]

    def profiles(self):
        return [sr.Profile([_plain(lp) for lp in self._loops])]

    def contains(self, p):
        polys = [_loop_polygon(lp) for lp in self._loops]
        return abs(_winding(polys[0], p)) > 0.5 and all(abs(_winding(h, p)) < 0.5 for h in polys[1:])

    def combine(self, other, op):
        raise NotSupported("springrep backend: combining regions with spline or ellipse edges isn't supported yet")


def _free_regions(plane, curves):
    """The regions of a sketch with free curves: each bounded face of the drawing, with a hole for every piece of
    the drawing that sits inside it (and not inside a smaller face that does)."""
    found = _sketch_loops(curves, cells=True)
    faces = [(lp, a, comp) for lp, a, comp in found if a > 0]
    outlines = [(lp, comp) for lp, a, comp in found if a < 0 or comp[0] == "c"]
    polys = [_loop_polygon(lp) for lp, _a, _c in faces]
    holes = [[] for _ in faces]
    for lp, comp in outlines:
        q = _seg_points(lp[0], np.array([0.0]))[0][0]
        inside = [i for i, (_l, a, c) in enumerate(faces) if c != comp and abs(_winding(polys[i], q)) > 0.5]
        if inside:
            i = min(inside, key=lambda k: faces[k][1])
            holes[i].append([_seg_reversed(x) for x in reversed(_ccw(lp))])
    return [SketchFace(plane, FreeRegion([lp] + hs)) for (lp, _a, _c), hs in zip(faces, holes)]


@_k
def sketch_regions(plane: Plane, curves) -> list:
    if any(c.get("type") in ("spline", "ellipse", "ellipse_arc", "text") for c in curves):
        return _letter_holes_dropped(_free_regions(plane, curves), curves)
    cells = []                       # the arrangement so far: disjoint regions
    for loop in _sketch_loops(curves):
        region = sr.Region([loop])
        rest, nxt = region, []
        for c in cells:
            for piece in (c.combine(region, "intersect"), c.combine(region, "cut")):
                if not piece.is_empty():
                    nxt.append(piece)
            rest = rest.combine(c, "cut") if not rest.is_empty() else rest
        if not rest.is_empty():
            nxt.append(rest)
        cells = nxt
    return [SketchFace(plane, p) for c in cells for p in c.pieces()]


_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


@functools.lru_cache(maxsize=4096)
def _nurbs_of(deg, knots, ctrl, w):
    return _N.Nurbs(deg, knots, ctrl, w)


def _seg_nurbs(s):
    return _nurbs_of(s[1], s[2], s[3], s[4])


def _seg_points(s, ts):
    """Points and derivatives of a region segment tuple at parameters ts in [0, 1]."""
    if s[0] == "line":
        a, b = np.asarray(s[1]), np.asarray(s[2])
        return a + np.outer(ts, b - a), np.tile(b - a, (len(ts), 1))
    if s[0] == "nurbs":
        return _seg_nurbs(s).ders(np.asarray(ts, float))[:2]
    c, r, a0, sw = np.asarray(s[1]), s[2], s[3], s[4]
    ang = a0 + sw * ts
    p = c + r * np.column_stack([np.cos(ang), np.sin(ang)])
    d = r * sw * np.column_stack([-np.sin(ang), np.cos(ang)])
    return p, d


def _region_area_centroid(region):
    """(area, (u, v) centroid) of a region, by Green's theorem along its exact boundary."""
    A = Mu = Mv = 0.0
    for loop in region.loops():
        for s in loop:
            ts, w = _seg_quad(s)
            p, d = _seg_points(s, ts)
            x, y, dx, dy = p[:, 0], p[:, 1], d[:, 0], d[:, 1]
            A += 0.5 * np.sum(w * (x * dy - y * dx))
            Mu += 0.5 * np.sum(w * x * x * dy)
            Mv -= 0.5 * np.sum(w * y * y * dx)
    return A, (Mu / A, Mv / A) if A else (0.0, 0.0)


# ---------------------------------------------------------------------------------------------------- sweeps
def _is_sheet(b) -> bool:
    """Whether the arena is a sheet: faces in open shells, no solid."""
    return not b.solid_ids() and bool(b.face_ids())


def _seg_reversed(s):
    if s[0] == "line":
        return ("line", s[2], s[1], s[3])
    if s[0] == "nurbs":
        return _seg_nurbs(s).reversed().tuple(s[5])
    return ("arc", s[1], s[2], s[3] + s[4], -s[4], s[5])


def _seg_ends(s):
    if s[0] == "line":
        return np.asarray(s[1], float), np.asarray(s[2], float)
    if s[0] == "nurbs":
        p = _seg_nurbs(s).at(np.array([0.0, 1.0]))
        return p[0], p[1]
    c, r, a0, sw = np.asarray(s[1], float), s[2], s[3], s[4]
    return (c + r * np.array([math.cos(a0), math.sin(a0)]),
            c + r * np.array([math.cos(a0 + sw), math.sin(a0 + sw)]))


def _flat_run(prof):
    """A curve profile (a sketch edge, a sketch loop, or sketch edges chained) as (plane, segments joined end to
    end); None for anything that isn't sketch curves on one plane."""
    if isinstance(prof, SketchWire):
        return prof.face.plane, [tuple(x) for x in _plain(prof.face.loops()[prof.loop])]
    es = edges(prof) if isinstance(prof, (SketchEdge, Chain, Group)) else []
    if not es or not all(isinstance(e, SketchEdge) for e in es):
        return None
    pl = es[0].face.plane
    segs = []
    for e in es:
        q = e.face.plane
        if q is not pl:
            if abs(abs(float(np.asarray(q.normal) @ np.asarray(pl.normal))) - 1) > 1e-9 or \
                    abs(float((np.asarray(q.origin) - np.asarray(pl.origin)) @ np.asarray(pl.normal))) > 1e-7:
                return None
            segs.append(_seg_on(e.seg(), q, pl))
        else:
            segs.append(tuple(_plain([e.seg()])[0]))
    # ordered and turned to run end to end, from the first segment on
    tol = 1e-6 * max(1.0, max(float(np.abs(np.concatenate(_seg_ends(x))).max()) for x in segs))
    run, rest = [segs[0]], segs[1:]
    if rest:
        a, b = _seg_ends(segs[0])
        if min(np.linalg.norm(a - q) for x in rest for q in _seg_ends(x)) < \
                min(np.linalg.norm(b - q) for x in rest for q in _seg_ends(x)):
            run[0] = _seg_reversed(segs[0])
    while rest:
        head, tail = _seg_ends(run[0])[0], _seg_ends(run[-1])[1]
        for x in rest:
            a, b = _seg_ends(x)
            if np.linalg.norm(a - tail) < tol:
                run.append(x)
            elif np.linalg.norm(b - tail) < tol:
                run.append(_seg_reversed(x))
            elif np.linalg.norm(b - head) < tol:
                run.insert(0, x)
            elif np.linalg.norm(a - head) < tol:
                run.insert(0, _seg_reversed(x))
            else:
                continue
            rest.remove(x)
            break
        else:
            raise KernelError("The curves must join end to end to make one surface")
    return pl, run


def _swept_run(segs, sweep):
    """sweep(segments) of a curve profile. A whole circle goes to springrep as a circle: a full-turn arc is refused
    as meeting itself. Its circles run counterclockwise, so the sheet of a clockwise one is turned over."""
    if len(segs) == 1 and segs[0][0] == "arc" and abs(abs(segs[0][4]) - math.tau) < 1e-9:
        _, c, r, _a0, turn, *name = segs[0]
        sh = sweep([("circle", c, r, *name)])
        return sr.sheet_flipped(sh) if turn < 0 else sh
    return sweep(list(segs))


def _faced(sheet, plane, segs, going):
    """The sheet swept from segs on plane, turned to face the way going(point) crossed with the curve's direction."""
    fs = [(sheet, f) for f in sheet.face_ids()]
    for s in segs:
        (uv,), (duv,) = _seg_points(s, np.array([0.5]))
        q = np.asarray(plane.to_world(*uv), float)
        want = np.cross(going(q), duv[0] * np.asarray(plane.xdir) + duv[1] * np.asarray(plane.ydir))
        if np.linalg.norm(want) < 1e-9:
            continue                                       # on the axis, or along the sweep: no telling here
        at = tuple(map(float, q))
        f = min((f for _b, f in fs), key=lambda f: sheet.nearest(at, "faces", [f])[0])
        have = float(np.array(sheet.face_normal_near(f, at)) @ want)
        if abs(have) > 1e-6 * np.linalg.norm(want):
            return sr.sheet_flipped(sheet) if have < 0 else sheet
    return sheet


def _sheets(parts):
    """Swept results side by side: solids fused, sheets kept as they are, each its own piece."""
    if len(parts) == 1:
        return parts[0] if isinstance(parts[0], Body) else Body(parts[0])
    parts = [x.b if isinstance(x, Body) else x for x in parts]
    if all(not _is_sheet(x) for x in parts):
        return Body(sr.union_all(parts))
    b = parts[0]
    for x in parts[1:]:
        b = b.joined(x)
    return Body(b)


def _sweep_all(profile_faces, sweep_one, what, sweep_run=None):
    if not profile_faces:
        raise KernelError(f"Select sketch regions to {what}")
    parts = []
    for f in profile_faces:
        if isinstance(f, Sub) and f.kind == "face":
            f = _face_as_region(f)                        # a flat face of a solid sweeps as a region
        if not isinstance(f, SketchFace):
            fr = _flat_run(f) if sweep_run is not None else None
            if fr is None:
                raise KernelError(f"springrep backend: only sketch regions and sketch curves can be {what}d yet")
            parts.append(sweep_run(*fr))                  # curves sweep to a surface (a sheet)
            continue
        for prof in f.region.profiles():
            parts.append(sweep_one(f, prof))
    return _sheets(parts)


@_k
def extrude(profile_faces, direction, depth, symmetric=False, depth2=0.0):
    if abs(depth) < 1e-9 and abs(depth2) < 1e-9:
        raise KernelError("Depth must be non-zero")
    if abs(depth + (0.0 if symmetric else depth2)) < 2e-7:       # (the same limit as OpenCascade's: #179)
        raise KernelError("That depth is too small to make anything — use a bigger one")
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    lo, hi = (-depth / 2, depth / 2) if symmetric else (-depth2, depth) if depth2 else (0.0, depth)
    feat = _feature("extrude")

    def slant(plane):
        k = float(d @ np.asarray(plane.normal, float))
        if abs(k) < 1e-9:
            raise KernelError("The extrude direction lies in the sketch plane")
        return k

    def one(f, prof):
        k = slant(f.plane)
        a, b = sorted((k * lo, k * hi))
        return _sheared(sr.extrude(prof, _plane_frame(f.plane, a), b - a, feat), f.plane, d * k)

    def run(plane, segs):
        k = slant(plane)
        a, b = sorted((k * lo, k * hi))
        sh = _swept_run(segs, lambda run_: sr.sheet_extrude(run_, _plane_frame(plane, a), b - a, feat))
        out = k > 0 if hi > lo else k < 0                     # going along the plane's normal
        # facing as OpenCascade's does: the way it goes crossed with the curve's tangent (springrep's faces the
        # tangent crossed with the plane's normal)
        start = Plane(np.asarray(plane.origin, float) + (a / k) * d, plane.xdir, plane.normal)
        return Body(_sheared(sr.sheet_flipped(sh) if out else sh, plane, d * k),
                    made=(start, list(segs), ((b - a) / k) * d, out))
    return _sweep_all(profile_faces, one, "extrude", run)


def _sheared(b, plane, v):
    """Arena b, swept square to the plane, slanted so that going up the normal by n·v goes along v: each layer
    slides along the part of v in the plane. Unchanged when v is square to the plane."""
    n = np.asarray(plane.normal, float)
    h = float(v @ n)
    side = np.asarray(v, float) - h * n
    if np.linalg.norm(side) <= 1e-12 * max(1.0, abs(h)):
        return b
    M = np.eye(3) + np.outer(side, n) / h
    return b.affine(M.tolist(), tuple(-(float(n @ np.asarray(plane.origin, float)) / h) * side))


@_k
def revolve(profile_faces, axis_p, axis_d, angle_deg, symmetric=False, back=0.0):
    if abs(angle_deg) < 1e-6:                                    # (#179)
        raise KernelError("The angle must be more than 0°")
    whole = abs(angle_deg) >= 360 - 1e-9
    start = 0.0 if whole else -angle_deg / 2 if symmetric else -back
    turn = sr.Transform.rotation(tuple(map(float, axis_p)), tuple(map(float, axis_d)), math.radians(start))
    feat = _feature("revolve")

    def one(f, prof):
        pl = f.plane
        fr = sr.Frame(turn.point(pl.origin), turn.vector(pl.normal), turn.vector(pl.xdir))
        return sr.revolve(prof, fr, tuple(map(float, axis_p)), tuple(map(float, axis_d)),
                          math.tau if whole else math.radians(angle_deg), feat)

    def run(pl, segs):
        fr = sr.Frame(turn.point(pl.origin), turn.vector(pl.normal), turn.vector(pl.xdir))
        o, ax = np.array(turn.point(tuple(map(float, axis_p)))), np.array(turn.vector(tuple(map(float, axis_d))))
        sh = _swept_run(segs, lambda run_: sr.sheet_revolve(
            run_, fr, tuple(o), tuple(ax), math.tau if whole else math.radians(angle_deg), feat))
        way = 1.0 if whole or angle_deg > 0 else -1.0
        at = Plane(np.array(fr.origin), np.array(fr.x), np.array(fr.z))
        return _faced(sh, at, segs, lambda q: way * np.cross(ax, q - o))
    return _sweep_all(profile_faces, one, "revolve", run)


# ---------------------------------------------------------------------------------------------------- booleans
def _flat(shape):
    """A flat region (a sketch's, or a flat face of a solid) as a SketchFace; None for anything else."""
    if isinstance(shape, SketchFace):
        return shape
    if isinstance(shape, Sub) and shape.kind == "face" and planar_face_plane(shape) is not None:
        return _face_as_region(shape)
    return None


def _region_op(a, b, op):
    """A boolean of two flat regions on one plane, by springrep's region booleans: a region, or several side by
    side; None if they aren't both flat and coplanar."""
    fa, fb = _flat(a), _flat(b)
    if fa is None or fb is None:
        return None
    pa, pb = fa.plane, fb.plane
    if abs(abs(float(pa.normal @ pb.normal)) - 1) > 1e-9 or abs(float((pb.origin - pa.origin) @ pa.normal)) > 1e-7:
        raise NotSupported("springrep backend: booleans of flat regions on different planes aren't supported yet")
    rb = fb.region if pa is pb or (np.allclose(pa.origin, pb.origin) and np.allclose(pa.xdir, pb.xdir)
                                   and np.allclose(pa.normal, pb.normal)) else _region_on(fb, pa)
    r = fa.region.combine(rb, op)
    pieces = [] if r.is_empty() else r.pieces()
    out = [SketchFace(pa, x) for x in pieces]
    return out[0] if len(out) == 1 else Group(out)


@_k
def fuse(a, b, check=False, single=False, volume_check=False):
    flat = _region_op(a, b, "add")
    if flat is not None:
        return flat
    ba, bb = _body(a).b, _body(b).b
    _no_sheets(ba, bb)
    if len(ba.solid_ids()) > 1 or len(bb.solid_ids()) > 1:
        return Body(sr.union_all(_solid_list(ba) + _solid_list(bb)))
    return Body(sr.union(ba, bb))


def _no_sheets(*bs):
    if any(_is_sheet(b) for b in bs):
        raise NotSupported("springrep backend: booleans with surfaces (sheets) aren't supported by springrep yet")


def _solid_list(b):
    return [b] if len(b.solid_ids()) == 1 else [b.solid(i) for i in b.solid_ids()]


def _fused(b):
    """A body of several solids as one operand of a boolean. A compound may hold solids that touch, which in one
    springrep arena is a solid passing through itself; fused, they are a valid operand that takes away, or keeps,
    the same material."""
    return b if len(b.solid_ids()) < 2 else sr.union_all(_solid_list(b))


def _each_glued(a, b, op):
    """op(solid, b) for each solid of a glued body, gathered again (unglued: the caller glues them once more).
    springrep's booleans take solids that lie on each other's faces one at a time."""
    outs = [op(x, b) for x in a.pieces]
    kept = [o for o in outs if solids(o)]
    return compound(kept) if kept else outs[0]


@_k
def cut(a, b, check=False, volume_check=False):
    if isinstance(a, Body) and a.glue:
        return _each_glued(a, b, cut)
    flat = _region_op(a, b, "cut")
    if flat is not None:
        return flat
    ba, bb = _body(a).b, _body(b).b
    _no_sheets(ba, bb)
    return Body(sr.difference(ba, _fused(bb)))


@_k
def common(a, b, check=False, volume_check=False):
    if isinstance(a, Body) and a.glue:
        return _each_glued(a, b, common)
    flat = _region_op(a, b, "intersect")
    if flat is not None:
        return flat
    ba, bb = _body(a).b, _body(b).b
    _no_sheets(ba, bb)
    return Body(sr.intersection(ba, _fused(bb)))


def plain_cut(a, b):
    """a − b as it comes: springrep's cut makes no checks or repairs to leave out."""
    return cut(a, b)


def plain_common(a, b):
    """a ∩ b as it comes: springrep's common makes no checks or repairs to leave out."""
    return common(a, b)


def clean(shape):
    """springrep's booleans leave nothing to merge: the shape as it is."""
    return shape


@_k
def fuse_all(shapes):
    shapes = [s for s in shapes if s is not None]
    if not shapes:
        return None
    if len(shapes) == 1:
        return shapes[0]
    bs = [_body(s).b for s in shapes]
    if any(_is_sheet(b) for b in bs):
        return compound(shapes)                           # surfaces are kept side by side, as a compound
    return Body(sr.union_all(bs))


# ---------------------------------------------------------------------------------------------------- blends
def _edge_indices(shape, edge_list):
    body = _body(shape)
    out = []
    for e in edge_list:
        if not (isinstance(e, Sub) and e.kind == "edge" and e.body is body):
            raise KernelError("springrep backend: the edges must be edges of this solid")
        out.append(e.i)
    return body, out


def _me():
    import sys
    return sys.modules[__name__]


@_k
def fillet(shape, edge_list, radius, radius2=None, propagate=True):
    """Round the edges (and the smooth chains they belong to). radius2: a variable fillet whose radius changes
    evenly from `radius` at the start of each picked edge's chain to radius2 at the other end. propagate False
    (Tangent propagation off): round just the picked edges even where they carry on smoothly into others."""
    if not edge_list:
        raise KernelError("Select edges to fillet")
    if radius <= 0 or (radius2 is not None and radius2 <= 0):
        raise KernelError("Radius must be positive")
    if propagate is False and _R.has_smooth_neighbours(_me(), shape, edge_list):
        # springrep's fillet follows the smooth chain: cut the round along the picked edges instead
        if radius2 is not None:
            raise KernelError("A variable radius needs Tangent propagation — tick it, or use one radius")
        out = _R.chamfer_by_cut(_me(), shape, edge_list, radius, "round", smooth_ends=True)
        if out is None:
            raise KernelError("Without Tangent propagation only straight edges between flat faces can be rounded "
                              "on their own here — tick Tangent propagation to round the whole smooth chain")
        return out
    body, es = _edge_indices(shape, edge_list)
    feat = _feature("fillet")
    if radius2 is None:
        return _blend_or_largest(lambda k: Body(sr.fillet_edges(body.b, es, float(radius) * k, feat)), radius)
    starts = [np.array(body.b.vertex_point(body.b.edge_vertices(e)[0]), float) for e in es]
    mids = [edge_midpoint(Sub(body, "edge", e)) for e in es]

    def make(k):
        b = body.b
        for start, m in zip(starts, mids):
            here = Body(b)
            e = min(edges(here), key=lambda x: float(np.linalg.norm(edge_midpoint(x) - m)))
            b = sr.fillet_variable(b, e.i, tuple(start), float(radius) * k, float(radius2) * k, feat)
        return Body(b)
    return _blend_or_largest(make, max(radius, radius2))


def _nice_down(x):
    """Round down to a tidy number for the message (e.g. 39.06 -> 39, 2.47 -> 2.4)."""
    step = 1.0 if x >= 10 else 0.1 if x >= 1 else 0.01
    return math.floor(x / step) * step


def _blend_or_largest(make, size):
    """make(1.0): the blend at full size. If springrep finds it doesn't fit, the largest scale that does (a binary
    search) goes in the message, as OpenCascade's backend says it."""
    try:
        return make(1.0)
    except sr.SpringrepError as first:
        lo, hi = 0.0, 1.0
        for _ in range(8):
            mid = (lo + hi) / 2
            try:
                make(mid)
                lo = mid
            except sr.SpringrepError:
                hi = mid
        if lo <= 1e-6:
            raise KernelError(str(first)) from first
        raise KernelError(f"Fillet radius too large for these edges (the rounds would overlap or not fit) — the "
                          f"largest that works here is about {_nice_down(lo * size):g} mm") from first


@_k
def chamfer(shape, edge_list, dist, mode="equal", dist2=None, angle=None, flip=False, propagate=None):
    """Bevel the edges: 'equal' (dist on both faces), 'two' (dist on one face, dist2 on the other) or 'angle'
    (dist on one face, at `angle` degrees to it); flip swaps which face is measured from.
    propagate (Tangent propagation): True — the bevel follows each edge's smooth chain, or it's an error; False —
    just the picked edges, at any size; None (chamfers from before the option) — the chain if that works, else
    just the picked edges."""
    if not edge_list:
        raise KernelError("Select edges to chamfer")
    if dist <= 0 or (mode == "two" and (dist2 or 0) <= 0):
        raise KernelError("Distance must be positive")
    if mode == "angle" and not (0 < float(angle or 0) < 90):
        raise KernelError("Angle must be between 0° and 90°")
    me = _me()
    if propagate is False and _R.has_smooth_neighbours(me, shape, edge_list):
        # just these edges, though they carry on smoothly into others: springrep's chamfer follows the chain, so
        # cut the bevel along the picked edges instead
        out = _R.chamfer_by_cut(me, shape, edge_list, dist, mode, dist2, angle, flip, smooth_ends=True)
        if out is None:
            raise KernelError("Without Tangent propagation only straight edges between flat faces can be chamfered "
                              "on their own here — tick Tangent propagation to bevel the whole smooth chain")
        return out
    body, es = _edge_indices(shape, edge_list)
    feat = _feature("chamfer")

    def make(scale):
        d = float(dist) * scale
        if mode == "equal":
            return Body(sr.chamfer_edges(body.b, es, d, feat))
        # one edge at a time, measured from a face; the edges still to do found again by where their middles were
        mids = [edge_midpoint(Sub(body, "edge", e)) for e in es]
        b = body.b
        for m in mids:
            here = Body(b)
            e = min(edges(here), key=lambda x: float(np.linalg.norm(edge_midpoint(x) - m)))
            fs = b.edge_faces(e.i)
            first = fs[1] if flip and len(fs) > 1 else fs[0]
            if mode == "two":
                b = sr.chamfer_two(b, e.i, first, d, float(dist2) * scale, feat)
            else:
                b = sr.chamfer_angle(b, e.i, first, d, math.radians(float(angle)), feat)
        return Body(b)
    try:
        return make(1.0)
    except sr.SpringrepError as first:
        failed = first
    if propagate is None or not _R.has_smooth_neighbours(me, shape, edge_list):
        # a straight edge between flat faces that runs into a rounded corner: the bevel cut as a prism, carried
        # on through the corner (with Tangent propagation on and a chain beyond the picked edges, that would bevel
        # less than asked for: an error instead)
        try:
            out = _R.chamfer_by_cut(me, shape, edge_list, dist, mode, dist2, angle, flip)
        except (KernelError, sr.SpringrepError):
            out = None
        if out is not None:
            return out
    lo, hi = 0.0, 1.0
    for _ in range(8):
        mid = (lo + hi) / 2
        try:
            make(mid)
            lo = mid
        except sr.SpringrepError:
            hi = mid
    if lo <= 1e-6:
        raise KernelError(str(failed)) from failed
    chain = propagate is True and _R.has_smooth_neighbours(me, shape, edge_list)
    raise KernelError(f"Chamfer too large for these edges (the cuts would overlap or not fit) — the largest "
                      f"that works here is about {_nice_down(lo * float(dist)):g} mm"
                      + (". It carries on along the smooth chain from them (Tangent propagation): untick that "
                         "to bevel just the picked edges" if chain else "")) from failed


# ---------------------------------------------------------------------------------------------------- topology
def _face_edges(body: Body, f: int) -> list[int]:
    seen = {}
    for loop in body.b.face_loops(f):
        for e, _rev in loop:
            seen.setdefault(e, None)
    return list(seen)


def faces(shape):
    if isinstance(shape, Extended):
        return [f for f in faces(shape.body) if shape.body.b.face_surface(f.i)["kind"] != "plane"]
    if isinstance(shape, Group):
        return [f for x in shape.items for f in faces(x)]
    if isinstance(shape, Body):
        return [Sub(shape, "face", i) for i in shape.b.face_ids()]
    if isinstance(shape, SketchFace) or (isinstance(shape, Sub) and shape.kind == "face"):
        return [shape]
    return []


def edges(shape):
    if isinstance(shape, Body):
        return [Sub(shape, "edge", i) for i in shape.b.edge_ids()]
    if isinstance(shape, Sub):
        if shape.kind == "face":
            return [Sub(shape.body, "edge", e) for e in _face_edges(shape.body, shape.i)]
        if shape.kind == "edge":
            return [shape]
    if isinstance(shape, SketchFace):
        return [SketchEdge(shape, i, k) for i, loop in enumerate(shape.loops()) for k in range(len(loop))]
    if isinstance(shape, SketchWire):
        return [SketchEdge(shape.face, shape.loop, k) for k in range(len(shape.face.loops()[shape.loop]))]
    if isinstance(shape, (SketchEdge, Helix)):
        return [shape]
    if isinstance(shape, (Group, Chain)):
        return [e for x in shape.items for e in edges(x)]
    return []


def solids(shape):
    if not isinstance(shape, Body):
        return []
    ids = shape.b.solid_ids()
    if len(ids) == 1:
        return [shape]
    if shape.pieces is not None and len(shape.pieces) == len(ids):
        return list(shape.pieces)
    return [Body(shape.b.solid(i)) for i in ids]


def compound(shapes):
    shapes = [x for s in shapes for x in (s.items if isinstance(s, Group) else [s])]
    if not shapes or not all(isinstance(x, Body) for x in shapes):
        return Group(shapes)
    if len(shapes) == 1:
        return shapes[0]
    b = shapes[0].b
    for o in shapes[1:]:
        b = b.joined(o.b)
    pieces = [x for sh in shapes for x in solids(sh)]
    return Body(b, pieces=pieces if all(len(x.b.solid_ids()) == 1 for x in pieces) else None)


def glue_solids(shapes, tolerance: float = 0.0):
    """The solids as one compound whose touching faces are shared: where two solids lie on each other the faces
    are cut so the touching patch is a face of both, with the same edges and vertices, and counted once. The
    solids stay separate. springrep glues only faces that really touch, and refuses solids that overlap."""
    if tolerance > 0:
        raise NotSupported("The springrep geometry kernel glues only faces that touch exactly (no tolerance)")
    sols = [x for s in shapes for x in solids(s)]
    if len(sols) < 2:
        raise KernelError("Gluing needs at least two solids")
    try:
        b, parts, contacts = sr.imprint([x.b for x in sols])
    except sr.SpringrepError as e:
        raise KernelError(f"Couldn't glue these solids ({e})") from None
    return Body(b, pieces=[Body(x) for x in parts], glue=contacts)


def _glued_once(body):
    """How many faces, wires, edges and vertices of a glued body are a second copy of a shared one."""
    b, faces_, wires, edge_pairs = body.b, set(), 0, set()
    for fa, fb, es in body.glue or ():
        if fb not in faces_:
            faces_.add(fb)
            wires += len(b.face_loops(fb))
        edge_pairs.update((min(x, y), max(x, y)) for x, y in es)
    vert_pairs = set()
    for ea, eb in edge_pairs:
        (a0, a1), (b0, b1) = b.edge_vertices(ea), b.edge_vertices(eb)
        pa, pb0 = np.asarray(b.vertex_point(a0)), np.asarray(b.vertex_point(b0))
        same = np.linalg.norm(pa - pb0) < 1e-6
        vert_pairs.update([(a0, b0), (a1, b1)] if same else [(a0, b1), (a1, b0)])
    return len(faces_), wires, _merged(edge_pairs), _merged(vert_pairs)


def _merged(pairs):
    """How many items the pairs make redundant: the items they name less the groups the pairs join them into."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    n = 0
    for x, y in pairs:
        rx, ry = root(x), root(y)
        if rx != ry:
            parent[rx] = ry
            n += 1
    return n


def shape_type(shape) -> str:
    if isinstance(shape, Body):
        if _is_sheet(shape.b):
            return "shell" if len(shape.b.shell_faces()) == 1 else "compound"
        return "solid" if len(shape.b.solid_ids()) == 1 else "compound"
    if isinstance(shape, Sub):
        return shape.kind
    if isinstance(shape, SketchFace):
        return "face"
    if isinstance(shape, (SketchEdge, Helix)):
        return "edge"
    if isinstance(shape, SketchWire):
        return "wire"
    if isinstance(shape, Group):
        return "compound"
    if isinstance(shape, Point):
        return "vertex"
    if isinstance(shape, Chain):
        return "wire"
    return "shape"


def same(a, b) -> bool:
    if isinstance(a, Sub) and isinstance(b, Sub):
        return a.body is b.body and a.kind == b.kind and a.i == b.i
    if isinstance(a, SketchEdge) and isinstance(b, SketchEdge):
        return a.face is b.face and a.loop == b.loop and a.k == b.k
    if isinstance(a, SketchWire) and isinstance(b, SketchWire):
        return a.face is b.face and a.loop == b.loop
    if isinstance(a, Body) and isinstance(b, Body):
        return a.b is b.b                       # one arena, however often it's been wrapped
    return a is b


def shape_key(shape) -> int:
    if isinstance(shape, Sub):
        return hash((id(shape.body), shape.kind, shape.i))
    if isinstance(shape, SketchEdge):
        return hash((id(shape.face), "edge", shape.loop, shape.k))
    if isinstance(shape, SketchWire):
        return hash((id(shape.face), "wire", shape.loop))
    return hash(id(shape))


def is_null(shape) -> bool:
    return shape is None or (isinstance(shape, Body) and not shape.b.solid_ids())


def _vertex_ids(shape) -> list[int]:
    if isinstance(shape, Body):
        return list(shape.b.vertex_ids())
    if isinstance(shape, Sub):
        if shape.kind == "vertex":
            return [shape.i]
        es = [shape.i] if shape.kind == "edge" else _face_edges(shape.body, shape.i)
        seen = {}
        for e in es:
            for v in shape.body.b.edge_vertices(e):
                seen.setdefault(v, None)
        return list(seen)
    return []


def vertex_points(shape):
    if isinstance(shape, Point):
        return shape.p.reshape(1, 3)
    if isinstance(shape, (SketchFace, SketchWire, SketchEdge)):
        ends = [e.points([0.0])[0][0] for e in edges(shape)]
        return np.array(ends, float).reshape(-1, 3)
    if isinstance(shape, Helix):
        return shape.points([0.0, 1.0])[0]
    if isinstance(shape, (Chain, Group)):
        pts = [q for x in shape.items for q in vertex_points(x)]
        out = []
        for q in pts:
            if not any(np.linalg.norm(q - o) < 1e-9 for o in out):
                out.append(q)
        return np.array(out, float).reshape(-1, 3)
    body = shape if isinstance(shape, Body) else getattr(shape, "body", None)
    if body is None:
        return np.zeros((0, 3))
    return np.array([body.b.vertex_point(v) for v in _vertex_ids(shape)], float).reshape(-1, 3)


# ---------------------------------------------------------------------------------------------------- measuring
def bbox(shape):
    if isinstance(shape, Body):
        lo, hi = shape.b.bbox()
    elif isinstance(shape, Sub) and shape.kind == "face":
        lo, hi = shape.body.b.face_bbox(shape.i)
    elif isinstance(shape, Sub):
        p = vertex_points(shape) if shape.kind == "vertex" else discretize_edge(shape, 1e-4)
        lo, hi = p.min(axis=0), p.max(axis=0)
    elif isinstance(shape, (SketchFace, SketchWire, SketchEdge, Chain, Helix)) and edges(shape):
        pts = np.vstack([edge_points(e, 64) for e in edges(shape)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
    elif isinstance(shape, Point):
        lo, hi = shape.p, shape.p
    elif isinstance(shape, Group) and shape.items:
        boxes = [bbox(x) for x in shape.items]
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    else:
        return np.zeros(3), np.zeros(3)
    return np.asarray(lo, float), np.asarray(hi, float)


def volume(shape) -> float:
    return _body(shape).b.volume()


def area_centroid(shape):
    if isinstance(shape, SketchFace):
        a, (u, v) = _region_area_centroid(shape.region)
        return float(a), shape.plane.to_world(float(u), float(v))
    fs = faces(shape)
    if any(isinstance(f, SketchFace) for f in fs):
        ac = [area_centroid(f) for f in fs]
        areas, cents = np.array([a for a, _ in ac]), np.array([c for _, c in ac]).reshape(-1, 3)
        a = float(areas.sum())
        return a, (areas @ cents / a if a else np.zeros(3))
    areas = np.array([f.body.b.face_area(f.i) for f in fs])
    cents = np.array([f.body.b.face_centroid(f.i) for f in fs]).reshape(-1, 3)
    a = float(areas.sum())
    return a, (areas @ cents / a if a else np.zeros(3))


def mass_props(shape):
    b = _body(shape).b
    v, c, _inertia = b.mass_properties()
    return {"volume": v, "area": b.area(), "centroid": np.asarray(c, float)}


def is_valid(shape) -> bool:
    try:
        return not _body(shape).b.check()
    except KernelError:
        return False


_SURFACE_TYPE = {"plane": "plane", "cylinder": "cylinder", "cone": "cone", "sphere": "sphere", "torus": "torus",
                 "nurbs": "bspline", "ruled": "bspline", "revolution": "revolution", "extrusion": "extrusion"}


def _outward_normal(body: Body, f: int, s: dict):
    n = np.asarray(s["z"], float)
    return -n if body.b.face_reversed(f) else n


# A mirror puts this in front of the feature of each of its faces' names (and a second mirror takes it off), so a
# face that was mirrored an odd number of times is known as one. face_names() leaves it out.
_MIRRORED = "~"


def _mirrored_face(body: Body, f: int) -> bool:
    return any(n.startswith(_MIRRORED) for n in body.b.face_names(f))


def _as_before_150(body: Body, f: int, s: dict):
    """A flat face's normal as OpenCascade's plane axis gives it: out of the solid, but into it on a face that was
    mirrored. face_info()["n"] and planar_face_plane() give that, for the picks saved before #150 (see
    features.ref_outward); outward_normal() and outward=True give the way the face really looks."""
    n = _outward_normal(body, f, s)
    return -n if _mirrored_face(body, f) else n


def face_info(face) -> dict:
    if isinstance(face, SketchFace):
        a, c = area_centroid(face)
        return {"kind": "face", "area": a, "c": list(map(float, c)), "type": SURFACE_CODE["plane"],
                "n": list(map(float, face.plane.normal))}
    if not (isinstance(face, Sub) and face.kind == "face"):
        raise KernelError("springrep backend: face_info needs a face")
    b = face.body.b
    s = b.face_surface(face.i)
    info = {"kind": "face", "area": float(b.face_area(face.i)), "c": list(map(float, b.face_centroid(face.i))),
            "type": SURFACE_CODE[_SURFACE_TYPE.get(s["kind"], "other")]}
    if s["kind"] == "plane":
        info["n"] = _as_before_150(face.body, face.i, s).tolist()
    elif s["kind"] == "cylinder":
        info["r"] = s["radius"]
        info["axis"] = list(s["z"])
        info["axis_p"] = list(s["origin"])
    return info


def planar_face_plane(face, outward=False):
    if isinstance(face, SketchFace):
        return Plane(face.plane.origin.copy(), face.plane.xdir.copy(), face.plane.normal.copy())
    s = face.body.b.face_surface(face.i)
    if s["kind"] != "plane":
        return None
    n = _outward_normal(face.body, face.i, s) if outward else _as_before_150(face.body, face.i, s)
    # the frame sits on the face's centroid, its x-axis along the world's where it can be (as on OpenCascade)
    x = np.asarray(s["x"], float)
    for cand in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
        proj = cand - (cand @ n) * n
        if np.linalg.norm(proj) > 0.3:
            x = proj / np.linalg.norm(proj)
            break
    c = np.asarray(face.body.b.face_centroid(face.i), float)
    o = np.asarray(s["origin"], float)
    return Plane(c - ((c - o) @ n) * n, x, n)


_CURVE_TYPE = {"line": "line", "circle": "circle", "ellipse": "ellipse", "bspline": "bspline", "nurbs": "bspline",
               "intersection": "bspline"}


def _edge_centroid(b, e, t0, t1):
    """The centroid of an edge, by Gauss–Legendre along its parameter."""
    ts = t0 + (t1 - t0) * (_GL_X + 1) / 2
    w = _GL_W * (t1 - t0) / 2
    h = 1e-6 * (t1 - t0)
    p = np.array([b.edge_eval(e, t) for t in ts])
    dp = (np.array([b.edge_eval(e, t + h) for t in ts]) - np.array([b.edge_eval(e, t - h) for t in ts])) / (2 * h)
    speed = np.linalg.norm(dp, axis=1) * w
    return speed @ p / speed.sum()


def _sketch_edge_info(e: SketchEdge) -> dict:
    s = e.seg()
    ts, w = _seg_quad(s)
    p, d = e.points(ts)
    speed = np.linalg.norm(d, axis=1) * w
    length = float(speed.sum())
    info = {"kind": "edge", "len": length, "c": (speed @ p / length).tolist()}
    a, b = e.points([0.0, 1.0])[0]
    if s[0] == "line":
        info.update(type=CURVE_CODE["line"], d=((b - a) / np.linalg.norm(b - a)).tolist(), p0=a.tolist(), p1=b.tolist())
    elif s[0] == "nurbs":
        info.update(type=CURVE_CODE["bspline"])
    else:
        pl = e.face.plane
        n = np.asarray(pl.normal, float)
        info.update(type=CURVE_CODE["circle"], r=float(s[2]), center=pl.to_world(*s[1]).tolist(),
                    axis=(n if s[4] > 0 else -n).tolist())
    return info


def edge_info(edge) -> dict:
    if isinstance(edge, SketchEdge):
        return _sketch_edge_info(edge)
    if isinstance(edge, Helix):
        p, _d = edge.points(np.linspace(0.0, 1.0, 2001))
        return {"kind": "edge", "len": edge.length(), "c": p.mean(axis=0).tolist(), "type": CURVE_CODE["bspline"]}
    if not (isinstance(edge, Sub) and edge.kind == "edge"):
        raise KernelError("springrep backend: edge_info needs an edge")
    b = edge.body.b
    c = b.edge_curve(edge.i)
    kind = c["kind"]
    if kind == "degenerate":
        p = list(b.vertex_point(b.edge_vertices(edge.i)[0]))
        return {"kind": "edge", "len": 0.0, "c": p, "type": CURVE_CODE["other"]}
    t0, t1 = c["range"]
    v0, v1 = (b.vertex_point(v) for v in b.edge_vertices(edge.i))
    info = {"kind": "edge", "len": b.edge_length(edge.i), "type": CURVE_CODE[_CURVE_TYPE.get(kind, "other")]}
    if kind == "line":
        info["c"] = ((np.asarray(v0) + np.asarray(v1)) / 2).tolist()
        info["d"] = list(c["dir"])
        info["p0"], info["p1"] = list(v0), list(v1)
    else:
        info["c"] = _edge_centroid(b, edge.i, t0, t1).tolist()
        if kind == "circle":
            info["r"] = c["radius"]
            info["center"] = list(c["origin"])
            info["axis"] = list(c["z"])
    return info


def discretize_edge(e, defl=0.01, ang_defl=EDGE_ANGLE) -> np.ndarray:
    if isinstance(e, Helix):
        r = e.radius
        step = min(ang_defl, 2 * math.acos(max(-1.0, 1 - defl / r)) if defl < r else ang_defl)
        n = max(2, int(math.ceil(math.tau * e.turns / max(step, 1e-6))) + 1)
        return e.points(np.linspace(0.0, 1.0, n))[0]
    if isinstance(e, SketchEdge):
        s = e.seg()
        if s[0] == "line":
            n = 2
        elif s[0] == "nurbs":
            spans = len(np.unique(_seg_nurbs(s).knots)) - 1
            n = max(2, spans * 24 + 1)
        else:
            r, sw = s[2], abs(s[4])
            step = min(ang_defl, 2 * math.acos(max(-1.0, 1 - defl / r)) if defl < r else ang_defl)
            n = max(2, int(math.ceil(sw / max(step, 1e-6))) + 1)
        return e.points(np.linspace(0, 1, n))[0]
    return np.array(e.body.b.edge_points(e.i, float(defl), float(ang_defl)), float).reshape(-1, 3)


# ---------------------------------------------------------------------------------------------------- moving
def _pieces_too(body, move):
    """A body's pieces moved as it is (its faces and edges keep their numbers, so its glue stays as it was)."""
    return None if body.pieces is None else [move(x) for x in body.pieces]


def _moved(shape, t):
    if isinstance(shape, Body):
        made = shape.made
        if made is not None:
            pl, segs, v, out = made
            made = (Plane(np.array(t.point(pl.origin)), np.array(t.vector(pl.xdir)), np.array(t.vector(pl.normal))),
                    segs, np.array(t.vector(tuple(map(float, v)))), out)
        return Body(shape.b.transformed(t), made, _pieces_too(shape, lambda x: _moved(x, t)), shape.glue)
    if isinstance(shape, SketchFace):
        pl = shape.plane
        return SketchFace(Plane(np.array(t.point(pl.origin)), np.array(t.vector(pl.xdir)),
                                np.array(t.vector(pl.normal))), shape.region)
    if isinstance(shape, SketchWire):
        return SketchWire(_moved(shape.face, t), shape.loop)
    if isinstance(shape, Point):
        return Point(t.point(shape.p))
    if isinstance(shape, Helix):
        o = np.array(t.point(shape.origin))
        return Helix(o, np.array(t.vector(shape.z)), np.array(t.vector(shape.x)), shape.radius, shape.turns,
                     shape.pitch, shape.a0, shape.left)
    if isinstance(shape, _Loops):
        pl = shape.plane
        return _Loops(Plane(np.array(t.point(pl.origin)), np.array(t.vector(pl.xdir)),
                            np.array(t.vector(pl.normal))), shape.loops())
    if isinstance(shape, SketchEdge):
        return SketchEdge(_moved(shape.face, t), shape.loop, shape.k)
    if isinstance(shape, Sub):
        return Sub(_moved(shape.body, t), shape.kind, shape.i)
    if isinstance(shape, Chain):
        moved = {}                                # edges of one sketch or solid stay together
        out = []
        for e in shape.items:
            src = e.face if isinstance(e, SketchEdge) else e.body if isinstance(e, Sub) else None
            if src is None:
                out.append(_moved(e, t))
                continue
            if id(src) not in moved:
                moved[id(src)] = _moved(src, t)
            m = moved[id(src)]
            out.append(SketchEdge(m, e.loop, e.k) if isinstance(e, SketchEdge) else Sub(m, e.kind, e.i))
        return Chain(out)
    if isinstance(shape, Group):
        return compound([_moved(x, t) for x in shape.items])
    raise KernelError("springrep backend: only solids and sketch regions can be moved yet")


@_k
def translate(shape, v):
    return _moved(shape, sr.Transform.translation(tuple(map(float, v))))


@_k
def rotate(shape, p, d, angle_deg):
    return _moved(shape, sr.Transform.rotation(tuple(map(float, p)), tuple(map(float, d)), math.radians(angle_deg)))


@_k
def mirror(shape, plane: Plane):
    n = np.asarray(plane.normal, float)
    n = n / np.linalg.norm(n)
    m = np.eye(3) - 2 * np.outer(n, n)
    t = 2 * float(n @ np.asarray(plane.origin, float)) * n
    return _affine(shape, m, t)


# ---------------------------------------------------------------------------------------------------- drawing
def _display(b, lin_defl):
    """(face, positions f32 bytes, normals f32 bytes, triangles u32 bytes) for each face, as springrep's display
    gives them for a solid. A sheet springrep displays not, so its faces are meshed by its tessellator, the
    normals taken from each face at each node."""
    if b.solid_ids():
        return b.display(float(lin_defl))
    pos, tri, ranges = b.tessellate(float(lin_defl))
    P = np.frombuffer(pos, np.float64).reshape(-1, 3)
    T = np.frombuffer(tri, np.uint32).reshape(-1, 3)
    out = []
    for f, a, e in ranges:
        t = T[a:e]
        used, local = np.unique(t, return_inverse=True)
        v = P[used]
        nrm = np.array([b.face_normal_near(f, tuple(x)) for x in v], np.float32).reshape(-1, 3)
        out.append((f, v.astype(np.float32).tobytes(), nrm.tobytes(),
                    local.reshape(-1, 3).astype(np.uint32).tobytes()))
    return out


def default_deflection(shape) -> float:
    lo, hi = bbox(shape)
    return max(float(np.linalg.norm(hi - lo)) * 0.001, 1e-3)


def _region_mesh(face: SketchFace, lin_defl):
    """(verts, normals, tris) of a sketch region: the cap a short extrusion of it leaves on its own plane."""
    n = np.asarray(face.plane.normal, float)
    V, N, T, base = [], [], [], 0
    for prof in face.region.profiles():
        b = sr.extrude(prof, _plane_frame(face.plane), 1.0, "region")
        caps = set(b.faces_named("region.start"))
        for f, pos, _nor, tri in _display(b, float(lin_defl)):
            if f in caps:
                v = np.frombuffer(pos, np.float32).reshape(-1, 3)
                t = np.frombuffer(tri, np.uint32).reshape(-1, 3)[:, ::-1]     # the cap faces -n: turn it over
                V.append(v)
                N.append(np.tile(n.astype(np.float32), (len(v), 1)))
                T.append(t + base)
                base += len(v)
    if not V:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.concatenate(V), np.concatenate(N), np.concatenate(T).astype(np.uint32)


def _concat_meshes(meshes) -> Mesh:
    V, N, T, TF, ranges, polys, verts, fedges, seams = [], [], [], [], [], [], [], [], {}
    base = ntri = nface = nedge = 0
    for m in meshes:
        seams.update({e + nedge: q for e, q in m.seam_polys.items()})
        V.append(m.verts), N.append(m.normals), T.append(m.tris + base), TF.append(m.tri_face + nface)
        ranges += [(a + ntri, b + ntri) for a, b in m.face_ranges]
        polys += m.edge_polys
        verts.append(m.vertices)
        fedges += [[e + nedge for e in fe] for fe in m.face_edges]
        base += len(m.verts)
        ntri += len(m.tris)
        nface += len(m.face_ranges)
        nedge += len(m.edge_polys)
    return Mesh(np.concatenate(V), np.concatenate(N), np.concatenate(T).astype(np.uint32),
                np.concatenate(TF), ranges, polys, np.concatenate(verts).reshape(-1, 3), fedges, seams)


@_k
def tessellate(shape, lin_defl=None, ang_defl=0.2) -> Mesh:
    if lin_defl is None:
        lin_defl = default_deflection(shape)
    if isinstance(shape, Group):
        if not shape.items:
            return Mesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32),
                        np.zeros(0, np.int32))
        return _concat_meshes([tessellate(x, lin_defl, ang_defl) for x in shape.items])
    if isinstance(shape, SketchFace):
        v, nrm, t = _region_mesh(shape, lin_defl)
        es = edges(shape)
        return Mesh(v, nrm, t, np.zeros(len(t), np.int32), [(0, len(t))],
                    [discretize_edge(e, lin_defl).astype(np.float32) for e in es],
                    vertex_points(shape).astype(np.float32), [list(range(len(es)))])
    if isinstance(shape, Sub) and shape.kind == "face":
        return _face_mesh(shape, lin_defl)
    if isinstance(shape, (SketchEdge, SketchWire, Chain, Point, Helix)) or (isinstance(shape, Sub) and shape.kind != "face"):
        es = [] if isinstance(shape, Point) else edges(shape)        # curves and points: lines, no triangles
        return Mesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32),
                    np.zeros(0, np.int32), [], [discretize_edge(e, lin_defl).astype(np.float32) for e in es],
                    vertex_points(shape).astype(np.float32).reshape(-1, 3), [])
    body = _body(shape)
    b = body.b
    per_face = {f: (pos, nor, tri) for f, pos, nor, tri in _display(b, float(lin_defl))}
    V, N, T, TF, ranges = [], [], [], [], []
    base = ntri = 0
    face_ids = b.face_ids()
    for fi, f in enumerate(face_ids):
        pos, nor, tri = per_face.get(f, (b"", b"", b""))
        v = np.frombuffer(pos, np.float32).reshape(-1, 3)
        t = np.frombuffer(tri, np.uint32).reshape(-1, 3)
        V.append(v)
        N.append(np.frombuffer(nor, np.float32).reshape(-1, 3))
        T.append(t + base)
        TF.append(np.full(len(t), fi, np.int32))
        ranges.append((ntri, ntri + len(t)))
        base += len(v)
        ntri += len(t)
    edge_ids = b.edge_ids()
    polys = [np.array(b.edge_points(e, float(lin_defl), EDGE_ANGLE), np.float32).reshape(-1, 3) for e in edge_ids]
    # seam edges aren't shown or pickable, as in Onshape; their lines are kept apart, for Show seam edges
    seams = {}
    for k in seam_edge_indices(body):
        seams[k], polys[k] = polys[k], np.zeros((0, 3), np.float32)
    at = {e: k for k, e in enumerate(edge_ids)}
    return Mesh(np.concatenate(V) if V else np.zeros((0, 3), np.float32),
                np.concatenate(N) if N else np.zeros((0, 3), np.float32),
                np.concatenate(T).astype(np.uint32) if T else np.zeros((0, 3), np.uint32),
                np.concatenate(TF) if TF else np.zeros(0, np.int32), ranges, polys,
                vertex_points(body).astype(np.float32),
                [[at[e] for e in _face_edges(body, f)] for f in face_ids], seams)


# ---------------------------------------------------------------------------------------------------- exchange
@_k
def export_step(shapes, path):
    text = compound(list(shapes)).b.to_step("FreeShape")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


@_k
def import_step(path):
    with open(path, "rb") as fh:
        body = Body(sr.read_step(fh.read(), _feature("import")))
    return solids(body) or [body]


# ---------------------------------------------------------------------------------------------------- beyond the core
def face_names(face) -> list[str]:
    """The names springrep gives a face: "feature.face" for the operation that made it and any it came through."""
    return [n[len(_MIRRORED):] if n.startswith(_MIRRORED) else n for n in face.body.b.face_names(face.i)]


def faces_named(shape, name: str) -> list:
    """The faces of a solid that carry `name`."""
    body = _body(shape)
    found = set(body.b.faces_named(name)) | set(body.b.faces_named(_MIRRORED + name))
    return [Sub(body, "face", i) for i in sorted(found)]


@_k
def shape_to_brep(shape, triangles=True) -> bytes:
    """A solid stored exactly (springrep's own encoding), behind its format tag; shape_from_brep reads it back.
    Glued solids are stored one by one, and glued again when read."""
    body = _body(shape)
    if body.glue:
        return tag_shape_blob("springrep", sr.to_bytes_all([x.b for x in body.pieces]))
    return tag_shape_blob("springrep", body.b.to_bytes())


@_k
def shape_from_brep(data: bytes):
    bodies = sr.from_bytes(untag_shape_blob(data, "springrep"))
    if not bodies:
        raise KernelError("Stored part copy is unreadable")
    if len(bodies) > 1:
        return glue_solids([Body(b) for b in bodies])
    return Body(bodies[0])


def pack_import(items):
    """(base64 of the parts in springrep's encoding, [{name, color, faces}]) for an import result. Each part is
    stored on its own, so parts that touch stay apart."""
    import base64
    raw = tag_shape_blob("springrep", sr.to_bytes_all([_body(s).b for s, *_ in items]))
    meta = [{"name": nm, "color": list(c) if c else None,
             "faces": {str(k): list(v) for k, v in (fc or {}).items()}} for _s, nm, c, fc in items]
    return base64.b64encode(raw).decode(), meta


_SAVED_KEYS: dict = {}
_SAVED_PARTS: dict = {}


def saved_import_key(brep_b64: str) -> str:
    """Cache key of a saved import's geometry (worked out once per string)."""
    import hashlib
    hit = _SAVED_KEYS.get(id(brep_b64))
    if hit is None or hit[0] is not brep_b64:
        if len(_SAVED_KEYS) > 32:
            _SAVED_KEYS.clear()
        hit = (brep_b64, "b" + hashlib.sha1(brep_b64.encode()).hexdigest())
        _SAVED_KEYS[id(brep_b64)] = hit
    return hit[1]


@_k
def unpack_import(brep_b64: str, meta):
    """The parts of a saved import: [(solid, name, colour, face colours)]. Remembered by their geometry."""
    import base64
    key = saved_import_key(brep_b64)
    parts = _SAVED_PARTS.get(key)
    if parts is None:
        parts = [Body(b) for b in sr.from_bytes(untag_shape_blob(base64.b64decode(brep_b64), "springrep"))]
        if len(_SAVED_PARTS) > 32:
            _SAVED_PARTS.clear()
        _SAVED_PARTS[key] = parts
    if len(parts) != len(meta):
        raise KernelError("The imported geometry saved in this file is damaged")
    return [(s, m.get("name"), tuple(m["color"]) if m.get("color") else None,
             {int(k): tuple(v) for k, v in (m.get("faces") or {}).items()}) for s, m in zip(parts, meta)]


def adopt_import(step_key, brep_b64):
    """A STEP just converted to saved geometry: nothing is cached on disk here, so only the key is needed."""
    return saved_import_key(brep_b64)


def outer_wire(face):
    """The outer boundary of a face."""
    if isinstance(face, SketchFace):
        return SketchWire(face, 0)
    return SketchWire(_face_as_region(face), 0)


def face_loops(face) -> int:
    if isinstance(face, SketchFace):
        return len(face.loops())
    if isinstance(face, Sub) and face.kind == "face":
        return len(face.body.b.face_loops(face.i))
    return 0


def edge_midpoint(edge) -> np.ndarray:
    """The point at the middle of an edge's parameter range."""
    if isinstance(edge, SketchEdge):
        return edge.points([0.5])[0][0]
    t0, t1 = edge.body.b.edge_curve(edge.i)["range"]
    return np.array(edge.body.b.edge_eval(edge.i, (t0 + t1) / 2))


def seam_edge_indices(shape) -> set:
    """Indices (in edges() order) of the seams: edges a face meets itself along, as round a cylinder."""
    body = _body(shape)
    out = set()
    for k, e in enumerate(body.b.edge_ids()):
        fs = body.b.edge_faces(e)
        if len(fs) != len(set(fs)):
            out.add(k)
    return out


def edge_line(edge):
    """(point, direction) if the edge is straight, else None."""
    if isinstance(edge, SketchEdge):
        i = _sketch_edge_info(edge)
        return (np.array(i["p0"]), np.array(i["d"])) if "d" in i else None
    c = edge.body.b.edge_curve(edge.i)
    if c["kind"] != "line":
        return None
    return np.array(c["origin"], float), np.array(c["dir"], float)


def intersects(a, b) -> bool:
    la, ha = bbox(a)
    lb, hb = bbox(b)
    if np.any(ha < lb - 1e-6) or np.any(hb < la - 1e-6):
        return False
    try:
        return volume(common(a, b)) > 1e-9
    except KernelError:
        return False


@_k
def export_stl(shapes, path, defl=0.05, angle=17.0):
    """Binary STL, its facets within defl (mm) of the true surface. (springrep's display mesh keeps its own turn
    limit: `angle` isn't used yet.)"""
    import struct
    if defl <= 0 or angle <= 0:
        raise KernelError("The STL deviation and angle must be more than 0")
    m = tessellate(compound(list(shapes)) if len(shapes) != 1 else shapes[0], float(defl))
    v = m.verts.astype(np.float32)[m.tris]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, v
    with open(path, "wb") as fh:
        fh.write(b"FreeShape springrep STL".ljust(80, b" "))
        fh.write(struct.pack("<I", len(v)))
        fh.write(rec.tobytes())


def smooth_edges(shape, edge_list) -> list:
    """Which of these edges of `shape` are smooth joins (the faces either side meet with no corner, within 1e-3
    radians), in the same order."""
    body = _body(shape)
    out = []
    for e in edge_list:
        if not (isinstance(e, Sub) and e.body is body and e.kind == "edge"):
            out.append(False)
            continue
        fs = body.b.edge_faces(e.i)
        if len(fs) != 2 or fs[0] == fs[1]:
            out.append(False)                           # a seam, or an edge of one face
            continue
        p = edge_midpoint(e)
        n0, n1 = (np.asarray(body.b.face_normal_near(f, tuple(p)), float) for f in fs)
        out.append(float(np.arccos(np.clip(n0 @ n1, -1.0, 1.0))) < 1e-3)
    return out



def edge_context(shape, edge) -> dict:
    """{"convex": True (outside corner) | False (inside corner) | None (smooth, open or unknown),
        "adj": [outward normal of each face meeting at the edge, at its middle]}."""
    if not (isinstance(edge, Sub) and edge.kind == "edge"):
        return {"convex": None, "adj": []}
    body = edge.body
    b = body.b
    fs = list(dict.fromkeys(b.edge_faces(edge.i)))
    (pt,), (tan,) = _edge_at(edge, [0.5])
    if np.linalg.norm(tan) < 1e-12:
        return {"convex": None, "adj": []}
    tan = tan / np.linalg.norm(tan)
    normals = [np.asarray(b.face_normal_near(f, tuple(map(float, pt))), float) for f in fs]
    out = {"convex": None, "adj": [n.tolist() for n in normals]}
    if len(fs) != 2:
        return out
    step = min(max(edge_length(edge) * 1e-3, 1e-4), 0.05)
    u = np.cross(normals[1], tan)
    if np.linalg.norm(u) < 1e-9:
        return out
    u = u / np.linalg.norm(u)
    u2 = None
    for sign in (1.0, -1.0):                    # the way from the edge into the second face
        if classify(Sub(body, "face", fs[1]), pt + sign * step * u, step * 0.1) == "in":
            u2 = sign * u
            break
    if u2 is None:
        return out
    k = float(normals[0] @ u2)               # face 2 runs away below face 1 (convex) or rises above it (concave)
    if abs(k) > 0.02:                        # (about 1°; flatter than that is a smooth join, not a corner)
        out["convex"] = k < 0
    return out


def face_context(shape, face) -> dict:
    """{"outline": "convex" | "concave" | "mixed" | None}: what the edges round the face's outside make with the
    faces next to it — a box's top is convex all round, a pocket's floor concave all round."""
    if not (isinstance(face, Sub) and face.kind == "face"):
        return {"outline": None}
    loops = face.body.b.face_loops(face.i)
    kinds = set()
    for e, _rev in (loops[0] if loops else []):
        c = edge_context(shape, Sub(face.body, "edge", e))["convex"]
        if c is not None:
            kinds.add(c)
    if not kinds:
        return {"outline": None}
    return {"outline": "mixed" if len(kinds) == 2 else ("convex" if True in kinds else "concave")}


# ---------------------------------------------------------------------------------------------------- more of the app's
def equal(a, b) -> bool:
    """same(a, b) with the same orientation: springrep's handles carry none of their own, so the same."""
    return same(a, b)


def _newell(points):
    """(origin, unit normal, x direction) of the plane of a closed polygon, its normal by the right-hand rule."""
    P = np.asarray(points, float)
    n = np.zeros(3)
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        n += np.cross(a, b)
    if np.linalg.norm(n) < 1e-12:
        raise KernelError("The points don't span a flat face")
    n /= np.linalg.norm(n)
    x = P[1] - P[0]
    x -= (x @ n) * n
    return P[0], n, x / np.linalg.norm(x)


@_k
def polygon_face(points, only_plane=True):
    """The flat face inside the closed polygon through `points` (in order)."""
    o, n, x = _newell(points)
    pl = Plane(o, x, n)
    uv = [tuple(pl.to_local(q)) for q in points]
    loop = [("line", uv[i], uv[(i + 1) % len(uv)], f"e{i}") for i in range(len(uv))]
    return SketchFace(pl, sr.Region([loop]))


def outline_face(segments):
    """A flat face from a closed chain of segments, each a list of 3D points: two make a straight line (left out
    if they're the same point), more a smooth curve through them."""
    segs = [np.asarray(w, float).reshape(-1, 3) for w in segments]
    pts = np.vstack(segs)
    o, n, x = _newell(pts)
    if np.abs((pts - o) @ n).max() > 1e-6 * max(float(np.ptp(pts, axis=0).max()), 1.0):
        raise KernelError("The outline isn't flat or crosses itself")
    pl = Plane(o, x, n)
    loop = []
    for i, w in enumerate(segs):
        uv = [tuple(map(float, pl.to_local(q))) for q in w]
        if len(uv) == 2:
            if math.dist(*uv) > 1e-9:
                loop.append(("line", uv[0], uv[1], f"e{i}"))
            continue
        c = _N.through(uv)
        if c is not None:
            loop.append(c.tuple(f"e{i}"))
    if not loop:
        raise KernelError("The outline's segments don't join up end to end")
    ends = [_seg_ends(x) for x in loop]
    tol = 1e-6 * max(float(np.ptp(pts, axis=0).max()), 1.0)
    if any(np.linalg.norm(ends[k][1] - ends[(k + 1) % len(ends)][0]) > tol for k in range(len(ends))):
        raise KernelError("The outline's segments don't join up end to end")
    loop = _ccw(loop)
    if any(x[0] == "nurbs" for x in loop):
        return SketchFace(pl, FreeRegion([loop]))
    return SketchFace(pl, sr.Region([loop]))


def polygon_face_or_none(points):
    """polygon_face(), or None when the polygon isn't flat or crosses itself."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return None
    try:
        o, n, _x = _newell(pts)
        if np.abs((pts - o) @ n).max() > 1e-7 * max(float(np.ptp(pts, axis=0).max()), 1.0):
            return None                                     # not flat
        return polygon_face(pts)
    except (KernelError, sr.SpringrepError):
        return None


@_k
def prism_from_points(points, vec):
    """A solid: the flat polygon through `points` (in order) swept along `vec`."""
    v = np.asarray(vec, float)
    return extrude([polygon_face(points)], v, float(np.linalg.norm(v)))


def touches_or_intersects(a, b) -> bool:
    la, ha = bbox(a)
    lb, hb = bbox(b)
    if np.any(ha < lb - 1e-6) or np.any(hb < la - 1e-6):
        return False
    try:
        return len(solids(fuse(a, b))) < len(solids(a)) + len(solids(b))
    except KernelError:
        return False


@_k
def interior_point(face) -> np.ndarray:
    """A point well inside a face."""
    if isinstance(face, SketchFace):
        a, c = area_centroid(face)
        u, v = face.plane.to_local(c)
        if face.region.contains((u, v)):
            return np.asarray(c, float)
        lo, hi = bbox(face)
        best = None
        for t in np.linspace(0.05, 0.95, 19):
            for w in np.linspace(0.05, 0.95, 19):
                q = lo + (hi - lo) * np.array([t, w, 0.5])
                uv = face.plane.to_local(q)
                if face.region.contains(uv):
                    d = np.linalg.norm(q - c)
                    if best is None or d < best[0]:
                        best = (d, face.plane.to_world(*uv))
        if best is None:
            raise KernelError("springrep backend: no point found inside this region")
        return np.asarray(best[1], float)
    b = face.body.b
    for f, pos, _nor, tri in _display(b, default_deflection(face.body)):
        if f == face.i:
            v = np.frombuffer(pos, np.float32).reshape(-1, 3).astype(float)
            t = v[np.frombuffer(tri, np.uint32).reshape(-1, 3)]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            return t[int(np.argmax(area))].mean(0)
    lo, hi = bbox(face)
    return (lo + hi) / 2


def surface_type(face) -> str:
    """plane, cylinder, cone, sphere, torus, bspline, revolution, extrusion or other."""
    if isinstance(face, SketchFace):
        return "plane"
    return _SURFACE_TYPE.get(face.body.b.face_surface(face.i)["kind"], "other")


def face_axis(face):
    """(point, unit direction) of the axis a round face turns about, or None for a face without one."""
    if isinstance(face, SketchFace):
        return None
    s = face.body.b.face_surface(face.i)
    if s["kind"] in ("cylinder", "cone", "torus"):
        return np.array(s["origin"], float), np.array(s["z"], float)
    if s["kind"] == "revolution":
        raise NotSupported("springrep backend: the axis of a surface of revolution isn't supported yet")
    return None


def outward_normal(face):
    """The way a flat face looks, out of its solid; None if it isn't flat."""
    if isinstance(face, SketchFace):
        return np.asarray(face.plane.normal, float)
    s = face.body.b.face_surface(face.i)
    return _outward_normal(face.body, face.i, s) if s["kind"] == "plane" else None


@_k
def ray_hits(shape, origin, direction):
    """Distances along a ray (origin, direction) at which it crosses the shape's faces, nearest first: a solid's,
    one face's, a flat region's or an extended face's."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    if isinstance(shape, SketchFace):
        n = np.asarray(shape.plane.normal, float)
        dn = float(d @ n)
        if abs(dn) < 1e-12:
            return []
        t = float((np.asarray(shape.plane.origin, float) - o) @ n) / dn
        q = shape.plane.to_local(o + t * d)
        return [t * float(np.linalg.norm(d))] if shape.region.contains((float(q[0]), float(q[1]))) else []
    if isinstance(shape, Extended):
        return ray_hits(shape.body, o, d)
    if isinstance(shape, Sub) and shape.kind == "face":
        return [t for t, f in shape.body.b.ray_hits(tuple(o), tuple(d)) if f == shape.i]
    return [t for t, _f in _body(shape).b.ray_hits(tuple(o), tuple(d))]


@_k
def point_in_solid(shape, pt) -> bool:
    return _body(shape).b.side(tuple(map(float, pt))) == "inside"


@_k
def shell(shape, remove_faces, thickness, outward=False):
    if thickness <= 0:
        raise KernelError("Thickness must be positive")
    body = _body(shape)
    open_ = []
    for f in remove_faces:
        if not (isinstance(f, Sub) and f.kind == "face" and f.body is body):
            raise KernelError("springrep backend: the faces must be faces of this solid")
        open_.append(f.i)
    try:
        return Body(sr.shell(body.b, open_, float(thickness), _feature("shell"), outward))
    except sr.SpringrepError as exc:
        failed = exc
    out = None
    if not outward and len(remove_faces) == 1:
        # rounds next to the opening, or no bigger than the wall (their inside would need a negative radius):
        # the cavity made another way, its corners sharp there (as OpenCascade's backend does it)
        for recipe in (_R.shell_at_fillet, _R.shell_sharp_inside):
            try:
                out = recipe(_me(), shape, remove_faces[0], float(thickness))
            except (KernelError, sr.SpringrepError):
                out = None
            if out is not None:
                return out
    raise KernelError("Shell failed — try a smaller thickness, or shelling before any fillets next to the removed "
                      f"faces ({failed})") from failed


# transform handles: 4x4 numpy matrices (p ↦ M·p)
def translation(v):
    M = np.eye(4)
    M[:3, 3] = np.asarray(v, float)
    return M


def rotation(p, d, angle_rad):
    d = np.asarray(d, float) / np.linalg.norm(d)
    K_ = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    R = np.eye(3) + math.sin(angle_rad) * K_ + (1 - math.cos(angle_rad)) * K_ @ K_
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(p, float) - R @ np.asarray(p, float)
    return M


def mirroring(p, n):
    """Mirror in the plane through p with normal n."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    M = np.eye(4)
    M[:3, :3] = np.eye(3) - 2 * np.outer(n, n)
    M[:3, 3] = 2 * float(n @ np.asarray(p, float)) * n
    return M


def compose(a, b):
    """The transform that applies b, then a."""
    return np.asarray(a, float) @ np.asarray(b, float)


def to_world_axes(origin, z, x):
    """The transform taking the world axes onto the axes at origin with Z along z and X along x."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    M[:3, 3] = np.asarray(origin, float)
    return M


def from_plane_axes(origin, normal, xdir):
    """The transform taking a plane's axes (origin, X along xdir, Z along normal) onto the world axes."""
    return np.linalg.inv(to_world_axes(origin, normal, xdir))


def from_face_plane_axes(face):
    """from_plane_axes() for the plane a flat face lies on, in that plane's own axes; None if it isn't flat."""
    if isinstance(face, SketchFace):
        pl = face.plane
        return from_plane_axes(pl.origin, pl.normal, pl.xdir)
    s = face.body.b.face_surface(face.i)
    return from_plane_axes(s["origin"], s["z"], s["x"]) if s["kind"] == "plane" else None


@_k
def transformed(shape, trsf):
    """A copy of the shape moved by a transform handle."""
    M = np.asarray(trsf, float)
    if isinstance(shape, Group):
        return compound([transformed(x, M) for x in shape.items])
    if isinstance(shape, Sub) and shape.kind == "face":
        return transformed(_face_as_region(shape), M)          # a flat face, moved, is a region of its own
    return _affine(shape, M[:3, :3], M[:3, 3])


def transform_matrix(shape, M):
    """A copy of the shape moved by a 4x4 rigid transform (numpy)."""
    return transformed(shape, M)


def located(shape, M):
    """The shape placed by a 4x4 rigid transform."""
    M = np.asarray(M, float)
    return shape if np.allclose(M, np.eye(4), atol=1e-12) else transformed(shape, M)


def transform(shape, translate_v=(0, 0, 0), axis_p=(0, 0, 0), axis_d=(0, 0, 1), angle_deg=0.0):
    M = translation(translate_v)
    if abs(angle_deg) > 1e-12:
        M = compose(M, rotation(axis_p, axis_d, math.radians(angle_deg)))
    return transformed(shape, M)


# ---------------------------------------------------------------------------------------------------- loose wires and points
class Point:
    """A vertex on its own, at a point."""
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = np.asarray(p, float)


class Helix:
    """A helix curve (springrep has no free-standing one): about the axis through `origin` along unit `z`, from
    origin + radius·x turned by a0 radians, rising `pitch` a turn for `turns` turns (left: turning clockwise)."""
    __slots__ = ("origin", "z", "x", "radius", "turns", "pitch", "a0", "left")

    def __init__(self, origin, z, x, radius, turns, pitch, a0=0.0, left=False):
        self.origin, self.z, self.x = (np.asarray(v, float) for v in (origin, z, x))
        self.radius, self.turns, self.pitch, self.a0, self.left = float(radius), float(turns), float(pitch), \
            float(a0), bool(left)

    def points(self, ts):
        """World points and derivatives at ts in [0, 1]."""
        ts = np.asarray(ts, float)
        y = np.cross(self.z, self.x)
        sgn = -1.0 if self.left else 1.0
        span = math.tau * self.turns
        ang = self.a0 + sgn * span * ts
        rise = self.pitch * self.turns
        c, s_ = np.cos(ang), np.sin(ang)
        p = self.origin + self.radius * (np.outer(c, self.x) + np.outer(s_, y)) + np.outer(rise * ts, self.z)
        d = self.radius * sgn * span * (np.outer(-s_, self.x) + np.outer(c, y)) + np.outer(np.full(len(ts), rise),
                                                                                           self.z)
        return p, d

    def length(self):
        return self.turns * math.hypot(math.tau * self.radius, self.pitch)

    def mapped(self, M, t):
        M = np.asarray(M, float)
        z, x = M @ self.z, M @ self.x
        left = self.left != (float(np.linalg.det(M)) < 0)          # a mirror turns it the other way
        return Helix(M @ self.origin + np.asarray(t, float), z / np.linalg.norm(z), x / np.linalg.norm(x),
                     self.radius * float(np.linalg.norm(M @ self.x)), self.turns,
                     self.pitch * float(np.linalg.norm(M @ self.z)), self.a0, left)


def helix_wire(origin, axis, radius, turns, pitch, start_dir=None, start_angle=0.0, left=False):
    """A helix starting at origin + radius·start_dir (turned by start_angle°), climbing along axis."""
    if radius <= 0:
        raise KernelError("Radius must be more than 0")
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.asarray(start_dir, float) if start_dir is not None else np.cross(z, [0, 0, 1] if abs(z[2]) < .9 else [1, 0, 0])
    x = x - (x @ z) * z
    return Helix(origin, z, x / np.linalg.norm(x), radius, turns, pitch, math.radians(start_angle), left)


class _Loops:
    """The loops of curves that loose sketch edges belong to: no region, just a plane and the segments."""
    __slots__ = ("plane", "_loops")

    def __init__(self, plane: Plane, loops):
        self.plane, self._loops = plane, loops

    def loops(self):
        return self._loops


_XY = std_plane("Top")


def _seg_name(n):
    if isinstance(n, list):
        return n[0] if n else ""
    return n


def _plain(loop):
    """A loop as the region constructor takes it (the loops a region gives name each piece by a list)."""
    return [(*s[:-1], _seg_name(s[-1])) for s in loop]


def _ccw(loop):
    """The loop running counter-clockwise."""
    if _loop_area(loop) >= 0:
        return loop
    return [_seg_reversed(s) for s in reversed(loop)]


@_k
def _loop_wire(loop, plane=_XY):
    """A closed wire of one loop of (u, v) segments: the outline of a region of its own."""
    return SketchWire(SketchFace(plane, sr.Region([_ccw(_plain(loop))])), 0)


def rounded_polygon_wire(points, radii=None):
    """Closed polygon wire in the XY plane with optionally rounded corners. radii[i] is the radius of the corner
    points[i]."""
    pts = [np.asarray(p, float)[:2] for p in points]
    n = len(pts)
    radii = list(radii) if radii is not None else [0.0] * n
    corners = []
    for i, p in enumerate(pts):
        to_prev, to_next = pts[i - 1] - p, pts[(i + 1) % n] - p
        len_prev, len_next = np.linalg.norm(to_prev), np.linalg.norm(to_next)
        v1, v2 = to_prev / len_prev, to_next / len_next
        alpha = math.acos(max(-1.0, min(1.0, float(v1 @ v2))))
        r = float(radii[i])
        if r <= 1e-9 or alpha > math.pi - 1e-6 or alpha < 1e-6:
            corners.append((p, None, p))
            continue
        d = min(r / math.tan(alpha / 2), 0.499 * len_prev, 0.499 * len_next)
        r = d * math.tan(alpha / 2)
        bisector = (v1 + v2) / np.linalg.norm(v1 + v2)
        corners.append((p + v1 * d, p + bisector * (r / math.sin(alpha / 2) - r), p + v2 * d))
    loop = []
    for i in range(n):
        a, mid, b = corners[i]
        if mid is not None:
            c, r, a0, sw = _arc_through(tuple(a), tuple(mid), tuple(b))
            loop.append(("arc", c, r, a0, sw, f"corner{i}"))
        nxt = corners[(i + 1) % n][0]
        if np.linalg.norm(nxt - b) > 1e-9:
            loop.append(("line", tuple(map(float, b)), tuple(map(float, nxt)), f"side{i}"))
    if len(loop) < 2 and not (loop and loop[0][0] == "arc"):
        raise KernelError("The profile outline could not be built — check its sizes")
    return _loop_wire(loop)


def circle_wire(radius):
    """A circle about the origin in the XY plane."""
    return _loop_wire([("arc", (0.0, 0.0), float(radius), 0.0, math.tau, "circle")])


def _wire_loop_in(wire: SketchWire, plane: Plane):
    """The wire's loop in plane's (u, v) coordinates (the planes must be one)."""
    pl = wire.face.plane
    if not (np.allclose(pl.normal, plane.normal, atol=1e-9) and np.allclose(pl.xdir, plane.xdir, atol=1e-9)
            and abs(float(np.asarray(pl.origin - plane.origin) @ plane.normal)) < 1e-9):
        raise NotSupported("springrep backend: wires on different planes can't make one face yet")
    return [_seg_on(s, pl, plane) for s in _plain(wire.face.loops()[wire.loop])]


@_k
def wire_face(wire):
    """The face bounded by a planar closed wire (even if the wire is reversed)."""
    if isinstance(wire, SketchFace):
        return wire
    if isinstance(wire, Chain):
        return _chain_face(wire)
    if not isinstance(wire, SketchWire):
        raise KernelError("springrep backend: wire_face needs a closed wire")
    if wire.loop == 0 and len(wire.face.loops()) == 1:
        return wire.face
    return SketchFace(wire.face.plane, sr.Region([_ccw(_plain(wire.face.loops()[wire.loop]))]))


face_from_wire = wire_face


@_k
def face_with_hole(outer, hole=None):
    """The flat face inside the wire `outer`, less the inside of the wire `hole`."""
    face = wire_face(outer)
    if hole is None:
        return face
    cut_ = face.region.combine(sr.Region([_ccw(_wire_loop_in(hole, face.plane))]), "cut")
    pieces = cut_.pieces() if not cut_.is_empty() else []
    if len(pieces) != 1:
        raise KernelError("The wall is too thick for this profile")
    return SketchFace(face.plane, pieces[0])


@_k
def prism(shape, vec):
    """A sketch region swept straight along vector vec, square to its plane or at a slant."""
    if isinstance(shape, Group):
        return fuse_all([prism(x, vec) for x in shape.items])
    if isinstance(shape, Sub) and shape.kind == "face":
        shape = _face_as_region(shape)
    v = np.asarray(vec, float)
    feat = _feature("extrude")
    if not isinstance(shape, SketchFace):
        fr = _flat_run(shape)
        if fr is None:
            raise NotSupported(f"springrep backend: only flat regions and sketch curves can be swept into prisms "
                               f"yet, not {shape_type(shape)}s")
        pl, segs = fr
        h = float(v @ np.asarray(pl.normal, float))
        if abs(h) < 1e-9:
            raise KernelError("The prism direction lies in the curves' plane")
        sh = _swept_run(segs, lambda run_: sr.sheet_extrude(run_, _plane_frame(pl, min(0.0, h)), abs(h), feat))
        return Body(_sheared(sr.sheet_flipped(sh) if h > 0 else sh, pl, v), made=(pl, list(segs), v, h > 0))
    pl = shape.plane
    n = np.asarray(pl.normal, float)
    h = float(v @ n)
    if abs(h) < 1e-9:
        raise KernelError("The prism direction lies in the face's plane")
    lo = min(0.0, h)
    parts = [sr.extrude(prof, _plane_frame(pl, lo), abs(h), feat) for prof in shape.region.profiles()]
    b = parts[0] if len(parts) == 1 else sr.union_all(parts)
    return Body(_sheared(b, pl, v))


def swept_together(profile_faces, sweep):
    """Each profile swept (sweep(face) -> shape) and the results joined."""
    parts = [sweep(f) for f in profile_faces]
    if len(parts) == 1:
        return parts[0]
    if all(isinstance(p, Body) for p in parts):
        return fuse_all(parts)
    return compound(parts)


def wires(shape):
    return explore(shape, "wire")


def explore(shape, kind):
    """The shape's sub-shapes of one kind (solid, shell, face, wire, edge, vertex)."""
    if kind == "solid":
        return solids(shape)
    if kind == "face":
        return faces(shape)
    if kind == "edge":
        return edges(shape)
    if isinstance(shape, Group):
        return [x for s in shape.items for x in explore(s, kind)]
    if kind == "vertex":
        if isinstance(shape, Point):
            return [shape]
        if isinstance(shape, (Body, Sub)):
            body = shape if isinstance(shape, Body) else shape.body
            return [Sub(body, "vertex", v) for v in _vertex_ids(shape)]
        return [Point(p) for p in vertex_points(shape)]
    if kind == "wire":
        if isinstance(shape, (SketchWire, Chain)):
            return [shape]
        if isinstance(shape, SketchFace):
            return [SketchWire(shape, i) for i in range(len(shape.loops()))]
        if isinstance(shape, Sub) and shape.kind == "face":
            rf = _face_as_region(shape)
            return [SketchWire(rf, i) for i in range(len(rf.loops()))]
        if isinstance(shape, (Body, Sub)):
            raise NotSupported("springrep backend: a solid's wires aren't supported yet")
        return []
    if kind == "shell":
        raise NotSupported("springrep backend: shells aren't supported yet")
    raise KernelError(f"Unknown kind of shape: {kind}")


def _as(kind, shape):
    if shape_type(shape) != kind and not (kind == "solid" and isinstance(shape, Body)):
        raise KernelError(f"Expected a {kind}, got a {shape_type(shape)}")
    return shape


def as_face(shape):
    return _as("face", shape)


def as_wire(shape):
    return _as("wire", shape)


def as_solid(shape):
    return _as("solid", shape)


def as_edge(shape):
    return _as("edge", shape)


def reversed_shape(shape):
    """springrep's solids always face out: turning one inside out gives it back as it is."""
    if isinstance(shape, Body):
        return shape
    raise NotSupported("springrep backend: only solids can be reversed yet")


def unify(shape, concat_bsplines=True):
    """springrep's booleans leave no coplanar faces or collinear edges to merge."""
    return shape


@_k
def extent_along(shape, d) -> float:
    """The length the shape covers along the unit direction d."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    if isinstance(shape, Body):
        M = to_world_axes((0, 0, 0), d, _x_for(d))[:3, :3].T          # d → Z
        lo, hi = shape.b.affine(M.tolist(), (0.0, 0.0, 0.0)).bbox()
        return float(hi[2] - lo[2])
    pts = np.vstack([discretize_edge(e, 1e-4) for e in edges(shape)] or [vertex_points(shape)])
    s = pts @ d
    return float(s.max() - s.min()) if len(s) else 0.0


def material_at(shape, point) -> bool:
    return point_in_solid(shape, point)


def vertex_at(p):
    """A vertex at point p."""
    return Point(p)


def _sketch_seg(c, name):
    """A sketch curve dict as one region segment tuple (in (u, v)); None if it's too small to be one."""
    t = c["type"]
    if t == "line":
        a, b = tuple(map(float, c["p1"])), tuple(map(float, c["p2"]))
        return ("line", a, b, name) if math.dist(a, b) > 1e-7 else None
    if t == "circle":
        return ("arc", tuple(map(float, c["c"])), float(c["r"]), 0.0, math.tau, name) if c["r"] >= 1e-7 else None
    if t == "arc":
        p1, pm, p2 = (tuple(map(float, c[k])) for k in ("p1", "pm", "p2"))
        if min(math.dist(p1, pm), math.dist(p2, pm), math.dist(p1, p2)) < 1e-7:
            return None
        arc = _arc_through(p1, pm, p2)
        return None if arc is None else ("arc", *arc, name)
    if t == "text":
        raise NotSupported(f"springrep backend: {t} curves in sketches aren't supported yet")
    fc = _free_curve(c)
    return None if fc is None else fc.tuple(name)


def spline_sample(pts, closed=False, n=64, poles=False, weights=None) -> np.ndarray:
    """Points along the spline through `pts` (or with them as control points), for drawing (n per span, so it
    stays smooth however long)."""
    c = _N.on_poles(pts, closed, weights) if poles else _N.through(pts, closed)
    if c is None:
        return np.array([[float(x), float(y)] for x, y in pts]).reshape(-1, 2)
    spans = max(1, len(pts) - (0 if closed else 1))
    return c.at(np.linspace(0.0, 1.0, max(n // 2, 16) * spans + 1))


def make_sketch_edges(plane: Plane, curves) -> list:
    """curves: list of dicts {'type': 'line'|'circle'|'arc', ...} in sketch (u, v) coordinates."""
    out = []
    for i, c in enumerate(curves):
        name = str(c.get("id", f"c{i}"))
        if c.get("type") == "text":
            loops = [[("line", sg[1], sg[2], f"{name}.{ci}.{k}") if sg[0] == "line" else
                      sg[1].tuple(f"{name}.{ci}.{k}") for k, sg in enumerate(contour)]
                     for ci, contour in enumerate(_text_placed(c))]
            holder = _Loops(plane, loops)
            out += [SketchEdge(holder, i_, k) for i_, lp in enumerate(loops) for k in range(len(lp))]
            continue
        s = _sketch_seg(c, name)
        if s is not None:
            out.append(SketchEdge(_Loops(plane, [[s]]), 0, 0))
    return out


def snap_features(shape):
    """3D points a drawing dimension can attach to: (vertices Nx3, [(centre, axis, radius, full, from_face)]).
    Vertices only on full circles or seams come out as NaN rows, so the rest keep their indices."""
    body = _body(shape)
    b = body.b
    real = set()
    for e in b.edge_ids():
        fs = b.edge_faces(e)
        if len(fs) != len(set(fs)):
            continue                                       # a seam
        v0, v1 = b.edge_vertices(e)
        c = b.edge_curve(e)
        if v0 == v1 or c["kind"] == "degenerate":
            continue                                       # a full loop has no real corner
        real.update((v0, v1))
    verts = [np.array(b.vertex_point(v), float) if v in real else np.full(3, np.nan) for v in b.vertex_ids()]
    circles, seen = [], {}
    for e in b.edge_ids():
        c = b.edge_curve(e)
        if c["kind"] != "circle":
            continue
        ctr, ax, r = np.array(c["origin"], float), np.array(c["z"], float), float(c["radius"])
        t0, t1 = c["range"]
        full = abs((t1 - t0) - math.tau) < 1e-7
        k = (tuple(np.round(ctr, 6)), round(r, 6))
        if k in seen:
            if full:
                j = seen[k]
                circles[j] = (*circles[j][:3], True, False)
            continue
        seen[k] = len(circles)
        circles.append((ctr, ax, r, full, False))
    for f in b.face_ids():
        s = b.face_surface(f)
        if s["kind"] != "cylinder":
            continue
        ax = np.array(s["z"], float)
        p0 = np.array(s["origin"], float)
        ctr = p0 - ax * float(p0 @ ax)
        r = float(s["radius"])
        full = any(len(b.edge_faces(e)) != len(set(b.edge_faces(e))) for e in _face_edges(body, f))
        k = ("cyl", tuple(np.round(ctr, 6)), tuple(np.round(np.abs(ax), 6)), round(r, 6))
        if k in seen:
            continue
        seen[k] = len(circles)
        circles.append((ctr, ax, r, full, True))
    return (np.array(verts) if verts else np.zeros((0, 3))), circles


def _edge_at(edge, ts):
    """(points, derivatives) at parameters ts in [0, 1] of the edge's range."""
    ts = np.asarray(ts, float)
    if isinstance(edge, (SketchEdge, Helix)):
        return edge.points(ts)
    if not (isinstance(edge, Sub) and edge.kind == "edge"):
        raise KernelError("springrep backend: expected an edge")
    b = edge.body.b
    c = b.edge_curve(edge.i)
    if c["kind"] == "degenerate":
        p = np.array(b.vertex_point(b.edge_vertices(edge.i)[0]), float)
        return np.tile(p, (len(ts), 1)), np.zeros((len(ts), 3))
    t0, t1 = c["range"]
    h = 1e-6 * (t1 - t0)
    u = t0 + (t1 - t0) * ts
    p = np.array([b.edge_eval(edge.i, float(t)) for t in u], float).reshape(-1, 3)
    lo, hi = np.maximum(u - h, t0), np.minimum(u + h, t1)
    d = (np.array([b.edge_eval(edge.i, float(t)) for t in hi]) - np.array([b.edge_eval(edge.i, float(t)) for t in lo]))
    return p, d.reshape(-1, 3) / (hi - lo)[:, None]


def _is_line(edge) -> bool:
    if isinstance(edge, SketchEdge):
        return edge.seg()[0] == "line"
    if isinstance(edge, Helix):
        return False
    return edge.body.b.edge_curve(edge.i)["kind"] == "line"


def edge_points(edge, n=16) -> np.ndarray:
    """Points on an edge evenly in its parameter: the two ends for a line, n + 1 points for a curve."""
    n = 1 if _is_line(edge) else n
    return _edge_at(edge, np.linspace(0.0, 1.0, n + 1))[0]


def edge_ends(edge):
    """[(point, derivative)] at the edge's start, end and the middle of its parameter range."""
    p, d = _edge_at(edge, [0.0, 1.0, 0.5])
    return [(p[i], d[i]) for i in range(3)]


def is_degenerated(edge) -> bool:
    """An edge with no length: the pole of a sphere."""
    return isinstance(edge, Sub) and edge.body.b.edge_curve(edge.i)["kind"] == "degenerate"


def is_seam(edge, face) -> bool:
    """The edge where a face closes on itself (the seam of a cylinder)."""
    if not (isinstance(edge, Sub) and isinstance(face, Sub)):
        return False
    fs = edge.body.b.edge_faces(edge.i)
    return fs.count(face.i) > 1


def edge_length(edge) -> float:
    """The edge's arc length."""
    if isinstance(edge, SketchEdge):
        return _sketch_edge_info(edge)["len"]
    if isinstance(edge, Helix):
        return edge.length()
    return float(edge.body.b.edge_length(edge.i))


_CURVE_TYPE_NAME = {"line": "line", "circle": "circle", "ellipse": "ellipse", "bspline": "bspline",
                    "nurbs": "bspline", "intersection": "bspline"}


def curve_type(edge) -> str:
    """line, circle, ellipse, bspline or other."""
    if isinstance(edge, SketchEdge):
        k = edge.seg()[0]
        return "line" if k == "line" else "bspline" if k == "nurbs" else "circle"
    if isinstance(edge, Helix):
        return "bspline"
    return _CURVE_TYPE_NAME.get(edge.body.b.edge_curve(edge.i)["kind"], "other")


def line_direction(edge) -> np.ndarray:
    """The direction of a straight edge's line."""
    ln = edge_line(edge)
    if ln is None:
        raise KernelError("The edge isn't straight")
    return np.asarray(ln[1], float)


def signed_volume(shape) -> float:
    """The volume (springrep's solids are never inside out)."""
    return volume(shape)


def volume_centroid(shape) -> np.ndarray:
    return mass_props(shape)["centroid"]


def optimal_bbox(shapes):
    """(low, high) corners of the box round the shapes."""
    boxes = [bbox(s) for s in shapes]
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def span_along(shape, origin, d):
    """The range (low, high) the shape covers along the direction d through origin."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    o = float(np.asarray(origin, float) @ d)
    if isinstance(shape, Body):
        M = to_world_axes((0, 0, 0), d, _x_for(d))[:3, :3].T          # d → Z
        lo, hi = shape.b.affine(M.tolist(), (0.0, 0.0, 0.0)).bbox()
        return float(lo[2]) - o, float(hi[2]) - o
    pts = np.vstack([discretize_edge(e, 1e-4) for e in edges(shape)] or [vertex_points(shape)])
    s = pts @ d - o
    return float(s.min()), float(s.max())


def box_on_axes(corner, z, x, dx, dy, dz):
    """A box with a corner at `corner`, along the axes X = x, Z = z (Y = Z × X)."""
    return transformed(box(dx, dy, dz), to_world_axes(corner, z, x))


def plane_axis(face, outward=False):
    """(point, normal) of the plane a flat face lies on (outward: pointing out of the material); None if the face
    isn't flat."""
    if isinstance(face, SketchFace):
        return np.asarray(face.plane.origin, float), np.asarray(face.plane.normal, float)
    s = face.body.b.face_surface(face.i)
    if s["kind"] != "plane":
        return None
    n = _outward_normal(face.body, face.i, s) if outward else np.asarray(s["z"], float)
    return np.asarray(s["origin"], float), n


def face_middle(face):
    """(point, outward normal) at a point well inside the face."""
    p = interior_point(face)
    if isinstance(face, SketchFace):
        return p, np.asarray(face.plane.normal, float)
    return p, np.asarray(face.body.b.face_normal_near(face.i, tuple(map(float, p))), float)


def ray_crossings(shape, o, d):
    """Distances along the ray from o along d where it crosses the shape's faces, behind o left out."""
    return [t for t in ray_hits(shape, o, d) if t >= -1e-9]


def segment_edge(a, b):
    """The straight edge from point a to point b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 1e-12:
        raise KernelError("The edge has no length")
    x = (b - a) / L
    return SketchEdge(_Loops(Plane(a, x, any_perpendicular(x)), [[("line", (0.0, 0.0), (L, 0.0), "segment")]]), 0, 0)


# ---------------------------------------------------------------------------------------------------- distances
def _selection(shape):
    """(body, kind, ids) of a solid or of faces / edges / a vertex of one, for springrep's distance search."""
    if isinstance(shape, Body):
        return shape, "solid", []
    if isinstance(shape, Sub):
        return shape.body, {"face": "faces", "edge": "edges", "vertex": "vertices"}[shape.kind], [shape.i]
    return None


def _samples(shape, defl=1e-4):
    """Points along a helix or other curve springrep doesn't hold (for distances to it)."""
    return np.vstack([discretize_edge(e, defl) for e in edges(shape)])


def _held(shape):
    """The shape as parts of springrep bodies, [(body, kind, ids)], for its distance search: a sketch region as a
    flat sheet, a sketch curve as an edge of one swept from it. None for a shape with a helix in it."""
    sel = _selection(shape)
    if sel is not None:
        return [sel]
    if isinstance(shape, SketchFace):
        flat = _sheet_of(shape)
        return [(Body(flat), "faces", flat.face_ids())]
    if isinstance(shape, SketchEdge):
        pl, seg = shape.face.plane, _plain([shape.seg()])[0]
        high = max(edge_length(shape), 1e-3)
        b = _swept_run([seg], lambda run_: sr.sheet_extrude(run_, _plane_frame(pl), high, "curve"))
        o, n = np.asarray(pl.origin, float), np.asarray(pl.normal, float)
        body = Body(b)
        low = [e.i for e in edges(body) if all(abs(float((q - o) @ n)) < 1e-6 * high
                                               for q in _edge_at(e, [0.0, 0.5, 1.0])[0])]
        return [(body, "edges", low)]
    if isinstance(shape, (Group, Chain, SketchWire)):
        out = []
        for x in shape.items if not isinstance(shape, SketchWire) else edges(shape):
            got = _held(x)
            if got is None:
                return None
            out += got
        return out or None
    return None


def _sketch_nearest(shape, p):
    """(distance, nearest point) from p to a sketch region, wire, edge or a point."""
    p = np.asarray(p, float)
    if isinstance(shape, SketchFace):
        uv = shape.plane.to_local(p)
        if shape.region.contains(uv):
            q = shape.plane.to_world(*uv)
            return float(np.linalg.norm(p - q)), q
    if isinstance(shape, Point):
        return float(np.linalg.norm(shape.p - p)), shape.p
    best = None
    for e in edges(shape):
        q = _seg_nearest(e, p)
        d = float(np.linalg.norm(q - p))
        if best is None or d < best[0]:
            best = (d, q)
    return best


def _seg_nearest(e: SketchEdge, p):
    """The point of a sketch edge (a line or an arc) nearest p, exactly."""
    pl = e.face.plane
    u, v = pl.to_local(p)
    sg = e.seg()
    if sg[0] == "line":
        a, b = np.asarray(sg[1], float), np.asarray(sg[2], float)
        d = b - a
        t = min(max(float((np.array([u, v]) - a) @ d) / max(float(d @ d), 1e-300), 0.0), 1.0)
        return pl.to_world(*(a + t * d))
    if sg[0] == "nurbs":
        c = _seg_nurbs(sg)
        return pl.to_world(*c.at(c.nearest(np.array([u, v], float))[0]))
    c, r, a0, sw = sg[1], sg[2], sg[3], sg[4]
    ends = [pl.to_world(c[0] + r * math.cos(a0), c[1] + r * math.sin(a0)),
            pl.to_world(c[0] + r * math.cos(a0 + sw), c[1] + r * math.sin(a0 + sw))]
    if math.hypot(u - c[0], v - c[1]) > 1e-15:
        t = _arc_param((c, r, a0, sw), (u, v))
        if t <= 1.0:
            ang = a0 + sw * t
            ends.append(pl.to_world(c[0] + r * math.cos(ang), c[1] + r * math.sin(ang)))
    return min(ends, key=lambda q: float(np.linalg.norm(q - p)))


def _nearest(shape, p):
    sel = _selection(shape)
    if sel is not None:
        body, kind, ids = sel
        d, q = body.b.nearest(tuple(map(float, p)), kind, ids)
        return d, np.array(q, float)
    if isinstance(shape, Group):
        return min((_nearest(x, p) for x in shape.items), key=lambda r: r[0])
    return _sketch_nearest(shape, p)


def point_distance(p, shape, missing=1e9) -> float:
    """Distance from point p to the nearest point of a shape (`missing` if it can't be worked out)."""
    try:
        return _nearest(shape, p)[0]
    except (sr.SpringrepError, KernelError, ValueError):
        return missing


def min_distance(a, b):
    """(distance, point on a, point on b) between the nearest points of two shapes, or None."""
    try:
        if isinstance(a, Point):
            d, on_b = _nearest(b, a.p)
            return d, a.p, on_b
        if isinstance(b, Point):
            d, on_a = _nearest(a, b.p)
            return d, on_a, b.p
        ha, hb = _held(a), _held(b)
        if ha is not None and hb is not None:
            d, pa, pb = min((x.b.closest(y.b, k, i, m, j) for x, k, i in ha for y, m, j in hb), key=lambda r: r[0])
            return d, np.array(pa, float), np.array(pb, float)
        if ha is not None:
            r = min_distance(b, a)
            return None if r is None else (r[0], r[2], r[1])
        return min(((d, q, on_b) for q in _samples(a) for d, on_b in [_nearest(b, q)]), key=lambda r: r[0])
    except (sr.SpringrepError, KernelError, ValueError):
        return None


def closest_point(a, b):
    """The point on shape a nearest to shape b; None if it can't be found."""
    r = min_distance(a, b)
    return None if r is None else r[1]


def _scale_of(face) -> float:
    lo, hi = bbox(face)
    return max(1.0, float(np.linalg.norm(hi - lo)))


def classify(face, p, tol) -> str:
    """Where point p, dropped onto the face's surface, is on the face: "in", "on" (its boundary) or "out"."""
    tol = max(float(tol), 1e-9 * _scale_of(face))
    if isinstance(face, SketchFace):
        uv = face.plane.to_local(p)
        q = face.plane.to_world(*uv)
        if min(float(np.linalg.norm(q - e)) for e in _samples(face)) <= max(tol, 1e-6 * _scale_of(face)):
            return "on"
        return "in" if face.region.contains(uv) else "out"
    b = face.body.b
    q = b.face_project(face.i, tuple(map(float, p)))
    if b.nearest(q, "faces", [face.i])[0] > tol:
        return "out"
    es = _face_edges(face.body, face.i)
    return "on" if es and b.nearest(q, "edges", es)[0] <= tol else "in"


def face_contains(face, p, tol=1e-6) -> bool:
    """Is point p, dropped onto the face's surface, inside the face or on its boundary?"""
    return classify(face, p, tol) != "out"


def point_in_face(face, p, tol=1e-6) -> bool:
    """Is point p (on the face's surface) inside the face's boundary?"""
    try:
        return classify(face, p, tol) == "in"
    except (sr.SpringrepError, KernelError, ValueError):
        return False


def surface_normal_near(faces, point):
    """Outward normal, at the point, of the face nearest to it: (normal, distance); None if there is none."""
    best = None
    p = np.asarray(point, float)
    for f in faces:
        if isinstance(f, SketchFace):
            n = np.asarray(f.plane.normal, float)
            d = abs(float((p - f.plane.origin) @ n))
        else:
            q = np.array(f.body.b.face_project(f.i, tuple(map(float, p))), float)
            d = float(np.linalg.norm(p - q))
            n = np.array(f.body.b.face_normal_near(f.i, tuple(q)), float)
        if best is None or d < best[1]:
            best = (n, d)
    return best


def edges_on(shape, edge_list, tol=None):
    """For each edge, the edge of `shape` it lies along (the same curve, perhaps longer); None if any of them
    isn't one of shape's edges trimmed."""
    body = _body(shape)
    lo, hi = bbox(shape)
    tol = tol or max(1e-6, 1e-6 * float(np.linalg.norm(hi - lo)))
    cands = edges(body)
    out = []
    for e in edge_list:
        pts = np.asarray(discretize_edge(e), float)
        samples = [pts[0], pts[len(pts) // 2], pts[-1]]
        found = None
        for c in cands:
            clo, chi = bbox(c)
            if any(np.any(q < clo - tol) or np.any(q > chi + tol) for q in samples):
                continue
            if all(body.b.nearest(tuple(map(float, q)), "edges", [c.i])[0] <= tol for q in samples):
                found = c
                break
        if found is None:
            return None
        out.append(found)
    return out


# ---------------------------------------------------------------------------------------------------- wires of picked edges
class Chain:
    """Edges joined end to end: a wire, of any edges (a solid's, a sketch's), not lying in one plane."""
    __slots__ = ("items",)

    def __init__(self, items):
        self.items = list(items)


def _ends(e):
    p = edge_points(e, 1)
    return p[0], p[-1]


def _join_tol(edge_list) -> float:
    pts = np.vstack([np.vstack(_ends(e)) for e in edge_list])
    return max(1e-6, 1e-7 * float(np.linalg.norm(pts.max(0) - pts.min(0))))


def make_wire(edge_list):
    """Join edges into one wire, ordering them end-to-end (they may be picked in any order)."""
    if not edge_list:
        raise KernelError("Select a path")
    tol = 100 * _join_tol(edge_list)
    remaining = list(edge_list)
    chain = [remaining.pop(0)]
    head, tail = _ends(chain[0])
    changed = True
    while remaining and changed:
        changed = False
        for e in list(remaining):
            p, q = _ends(e)
            if np.linalg.norm(p - tail) < tol or np.linalg.norm(q - tail) < tol:
                chain.append(e)
                tail = q if np.linalg.norm(p - tail) < np.linalg.norm(q - tail) else p
            elif np.linalg.norm(p - head) < tol or np.linalg.norm(q - head) < tol:
                chain.insert(0, e)
                head = q if np.linalg.norm(p - head) < np.linalg.norm(q - head) else p
            else:
                continue
            remaining.remove(e)
            changed = True
    if remaining:
        raise KernelError("Path edges must connect end to end")
    return Chain(chain)


def chain_wire(edge_list):
    """The edges, end to end in the order given, as one wire; None if they don't join up."""
    if not edge_list:
        return None
    tol = _join_tol(edge_list) * 10
    for tail in reversed(_ends(edge_list[0])):          # the first edge either way round
        for e in edge_list[1:]:
            p, q = _ends(e)
            if np.linalg.norm(p - tail) < tol:
                tail = q
            elif np.linalg.norm(q - tail) < tol:
                tail = p
            else:
                break
        else:
            return Chain(edge_list)
    return None


def join_edges(edge_list, tol=1e-6):
    """Edges picked one by one, as wires: each run of edges that meet end to end becomes one wire. Edges that
    branch are left as their own wires."""
    left = list(edge_list)
    out = []
    if not left:
        return out
    tol = max(float(tol), _join_tol(left) * 10)
    while left:
        run = [left.pop(0)]
        head, tail = _ends(run[0])
        grown = True
        while grown and left and np.linalg.norm(head - tail) > tol:
            grown = False
            for i, e in enumerate(left):
                p, q = _ends(e)
                if np.linalg.norm(p - tail) < tol or np.linalg.norm(q - tail) < tol:
                    tail = q if np.linalg.norm(p - tail) < tol else p
                    run.append(left.pop(i))
                elif np.linalg.norm(p - head) < tol or np.linalg.norm(q - head) < tol:
                    head = q if np.linalg.norm(p - head) < tol else p
                    run.insert(0, left.pop(i))
                else:
                    continue
                grown = True
                break
        out.append(Chain(run))
    return out


# ---------------------------------------------------------------------------------------------------- faces
def cylinder_face_frame(face):
    """For a cylindrical face: (axis point, unit axis, radius, z-min, z-max along the axis, is_hole)."""
    if not isinstance(face, Sub) or face.kind != "face":
        raise KernelError("Pick a round (cylindrical) face")
    b = face.body.b
    s = b.face_surface(face.i)
    if s["kind"] != "cylinder":
        raise KernelError("Pick a round (cylindrical) face")
    p0, d, r = np.array(s["origin"], float), np.array(s["z"], float), float(s["radius"])
    pts = np.vstack([discretize_edge(e, r * 0.01) for e in edges(face)])
    zs = (pts - p0) @ d
    pt = interior_point(face)
    pt = np.array(b.face_project(face.i, tuple(map(float, pt))), float)
    n = np.array(b.face_normal_near(face.i, tuple(pt)), float)
    radial = pt - p0 - ((pt - p0) @ d) * d
    return p0, d, r, float(zs.min()), float(zs.max()), float(n @ radial) < 0


def face_geometry(face) -> dict:
    """{"type": "plane", "p", "n"}, {"type": "cylinder", "p", "d", "r"} or {"type": "other"}."""
    pl = planar_face_plane(face)
    if pl is not None:
        return {"type": "plane", "p": pl.origin, "n": pl.normal}
    s = face.body.b.face_surface(face.i)
    if s["kind"] == "cylinder":
        return {"type": "cylinder", "p": np.array(s["origin"], float), "d": np.array(s["z"], float),
                "r": float(s["radius"])}
    return {"type": "other"}


@_k
def plane_face(plane: Plane, around, size):
    """A square of a plane, 2·size across, centred where `around` projects onto it."""
    u0, v0 = plane.to_local(around)
    s = float(size)
    c = [(u0 - s, v0 - s), (u0 + s, v0 - s), (u0 + s, v0 + s), (u0 - s, v0 + s)]
    loop = [("line", c[i], c[(i + 1) % 4], f"side{i}") for i in range(4)]
    return SketchFace(Plane(np.asarray(plane.origin, float), np.asarray(plane.xdir, float),
                            np.asarray(plane.normal, float)), sr.Region([loop]))


def vertex_point(vertex) -> np.ndarray:
    return vertex_points(vertex)[0]


make_compound = compound


@_k
def scale(shape, centre, factor):
    """A copy of the shape scaled by `factor` the same in every direction, about `centre`."""
    f = float(factor)
    c = np.asarray(centre, float)
    return _affine(shape, f * np.eye(3), c - f * c)


def _affine(shape, M, t):
    """The shape mapped by x -> M x + t: solids, points and what's made of them."""
    M, t = np.asarray(M, float), np.asarray(t, float)
    if isinstance(shape, Body):
        b = shape.b.affine(M.tolist(), tuple(map(float, t)))
        if np.linalg.det(M) < 0:                 # a mirror: its faces are marked as such (see _mirrored_face)
            b = b.names_marked(_MIRRORED)
        made = shape.made
        if made is not None:                     # (how it was made carries over only where shapes stay as they are)
            pl, segs, v, out = made
            rigid = np.allclose(M.T @ M, np.eye(3), atol=1e-9) and np.linalg.det(M) > 0
            made = (Plane(M @ pl.origin + t, M @ pl.xdir, M @ pl.normal), segs, M @ np.asarray(v, float), out) \
                if rigid else None
        return Body(b, made, _pieces_too(shape, lambda x: _affine(x, M, t)), shape.glue)
    if isinstance(shape, Point):
        return Point(M @ np.asarray(shape.p, float) + t)
    if isinstance(shape, Helix):
        return shape.mapped(M, t)
    if isinstance(shape, Sub):
        return Sub(_affine(shape.body, M, t), shape.kind, shape.i)
    if isinstance(shape, Group):
        return Group([_affine(x, M, t) for x in shape.items])
    if isinstance(shape, (SketchFace, _Loops)):
        pl = shape.plane
        x, y = M @ pl.xdir, M @ pl.ydir                     # (u, v) stay; a mirror turns the normal round
        n = np.cross(x, y)
        moved = Plane(M @ pl.origin + t, x, n / np.linalg.norm(n))
        return SketchFace(moved, shape.region) if isinstance(shape, SketchFace) else _Loops(moved, shape.loops())
    if isinstance(shape, SketchEdge):
        return SketchEdge(_affine(shape.face, M, t), shape.loop, shape.k)
    if isinstance(shape, SketchWire):
        return SketchWire(_affine(shape.face, M, t), shape.loop)
    if isinstance(shape, Chain):
        done = {}                                 # edges of one sketch or solid stay together
        out = []
        for e in shape.items:
            src = e.face if isinstance(e, SketchEdge) else e.body if isinstance(e, Sub) else None
            if src is None:
                out.append(_affine(e, M, t))
                continue
            if id(src) not in done:
                done[id(src)] = _affine(src, M, t)
            m = done[id(src)]
            out.append(SketchEdge(m, e.loop, e.k) if isinstance(e, SketchEdge) else Sub(m, e.kind, e.i))
        return Chain(out)
    raise KernelError(f"springrep backend: expected a solid, got {type(shape).__name__}")


# ---------------------------------------------------------------------------------------------------- flat faces of solids as regions
def _edge_seg(b, e, rev, pl: Plane, name):
    """A solid's edge, along its face's loop, as a region segment tuple in the plane's (u, v)."""
    c = b.edge_curve(e)
    v0, v1 = (np.array(b.vertex_point(v), float) for v in b.edge_vertices(e))
    if rev:
        v0, v1 = v1, v0
    if c["kind"] == "line":
        return ("line", pl.to_local(v0), pl.to_local(v1), name)
    if c["kind"] == "circle":
        ctr, r = pl.to_local(c["origin"]), float(c["radius"])
        t0, t1 = c["range"]
        if abs((t1 - t0) - math.tau) < 1e-9:                       # a whole circle
            a0 = math.atan2(*reversed(np.subtract(pl.to_local(v0), ctr)))
            sw = math.tau if float(np.asarray(c["z"], float) @ pl.normal) > 0 else -math.tau
            return ("arc", ctr, r, a0, -sw if rev else sw, name)
        pm = pl.to_local(b.edge_eval(e, (t0 + t1) / 2))
        arc = _arc_through(pl.to_local(v0), pm, pl.to_local(v1))
        return ("arc", *arc, name)
    raise NotSupported(f"springrep backend: a face bounded by {c['kind']} edges can't be read as a flat region yet")


def _face_as_region(face) -> SketchFace:
    """A flat face of a solid as a sketch region on its plane (facing out of the material)."""
    if isinstance(face, SketchFace):
        return face
    if not (isinstance(face, Sub) and face.kind == "face"):
        raise KernelError("springrep backend: expected a face")
    key = (id(face.body), face.i)
    hit = _AS_REGION.get(key)
    if hit is not None and hit[0] is face.body:
        return hit[1]                       # the same region each time, so its wires compare the same
    pl = planar_face_plane(face, outward=True)
    if pl is None:
        raise NotSupported("springrep backend: only flat faces of solids can be read as regions yet")
    b = face.body.b
    loops = [_ccw([_edge_seg(b, e, rev, pl, f"e{e}") for e, rev in loop]) for loop in b.face_loops(face.i)]
    region = sr.Region([loops[0]])
    for hole in loops[1:]:
        region = region.combine(sr.Region([hole]), "cut")
    out = SketchFace(pl, region)
    if len(_AS_REGION) > 256:
        _AS_REGION.clear()
    _AS_REGION[key] = (face.body, out)
    return out


_AS_REGION: dict = {}


def offset_wire(wire, dist):
    """A planar closed wire grown (+) or shrunk (−) by dist; None if that can't be done."""
    if abs(dist) < 1e-9:
        return wire
    face = wire_face(wire)
    try:
        grown = face.region.offset(float(dist))
    except sr.SpringrepError:
        try:                                    # corners whose arcs shrink to nothing become sharp ones
            grown = _sharpened(face.region, float(dist)).offset(float(dist))
        except (sr.SpringrepError, KernelError):
            return None
    if grown.is_empty():
        return None
    return SketchWire(SketchFace(face.plane, grown), 0)


# ---------------------------------------------------------------------------------------------------- sweeps along paths
def _seg_on(s, src: Plane, dst: Plane):
    """A region segment tuple on plane src, as one on the coplanar plane dst (which may face the other way)."""
    flip = float(np.asarray(src.normal) @ np.asarray(dst.normal)) < 0

    def m(uv):
        return dst.to_local(src.to_world(*uv))
    if s[0] == "line":
        return ("line", m(s[1]), m(s[2]), _seg_name(s[3]))
    if s[0] == "nurbs":
        return ("nurbs", s[1], s[2], tuple(tuple(map(float, m(q)[:2])) for q in s[3]), s[4], _seg_name(s[5]))
    c, r, a0, sw = s[1], s[2], s[3], s[4]
    c2 = m(c)
    p0 = m((c[0] + r * math.cos(a0), c[1] + r * math.sin(a0)))
    return ("arc", c2, r, math.atan2(p0[1] - c2[1], p0[0] - c2[0]), -sw if flip else sw, _seg_name(s[5]))


def _region_on(face: SketchFace, dst: Plane):
    """The face's region drawn on the coplanar plane dst."""
    out = None
    for piece in face.region.pieces():
        loops = [_ccw([_seg_on(s, face.plane, dst) for s in loop]) for loop in piece.loops()]
        r = sr.Region([loops[0]])
        for hole in loops[1:]:
            r = r.combine(sr.Region([hole]), "cut")
        out = r if out is None else out.combine(r, "add")
    return out


def _path(spine):
    """The spine's edges end to end, each as (kind, start, start tangent, end, end tangent, length, centre)."""
    es = edges(spine)
    if not es:
        raise KernelError("Select a path")
    ends = [_ends(e) for e in es]
    tol = 10 * _join_tol(es)
    fwd = [True] * len(es)
    if len(es) > 1:                                          # the first edge runs toward the second
        a, b = ends[0]
        fwd[0] = min(np.linalg.norm(b - q) for q in ends[1]) <= min(np.linalg.norm(a - q) for q in ends[1])
    tail = ends[0][1] if fwd[0] else ends[0][0]
    for i in range(1, len(es)):
        a, b = ends[i]
        if np.linalg.norm(a - tail) < tol:
            fwd[i], tail = True, b
        elif np.linalg.norm(b - tail) < tol:
            fwd[i], tail = False, a
        else:
            raise KernelError("Path edges must connect end to end")
    out = []
    for e, f in zip(es, fwd):
        kind = curve_type(e)
        if kind not in ("line", "circle"):
            raise NotSupported(f"springrep backend: sweeping along {kind} edges isn't supported yet")
        p, d = _edge_at(e, [0.0, 1.0] if f else [1.0, 0.0])
        d = d if f else -d
        t0, t1 = d[0] / np.linalg.norm(d[0]), d[1] / np.linalg.norm(d[1])
        info = edge_info(e)
        out.append((kind, p[0], t0, p[1], t1, edge_length(e),
                    np.asarray(info["center"], float) if kind == "circle" else None,
                    float(info["r"]) if kind == "circle" else None))
    return out


def _corner(h1, h2):
    """(angle, axis) of the turn from heading h1 to h2; None if they're one."""
    ax = np.cross(h1, h2)
    s, c = float(np.linalg.norm(ax)), float(h1 @ h2)
    if s < 1e-9 and c > 0:
        return None
    return math.atan2(s, c), (ax / s if s > 1e-12 else any_perpendicular(h1))


@_k
def pipe_shell(spine, wire, support=None, binormal=None):
    """The closed wire swept along the spine into a solid, square to the path: straight legs, circular bends and
    sharp corners (mitered between straight legs). (support / binormal aren't needed: the profile keeps its
    turn about the path as it goes.)"""
    path = _path(spine)
    kind0, p0, t0 = path[0][:3]
    face = wire_face(wire) if not isinstance(wire, SketchFace) else wire
    pl = face.plane
    n = np.asarray(pl.normal, float)
    if abs(abs(float(n @ t0)) - 1) > 1e-7 or abs(float((p0 - pl.origin) @ n)) > 1e-6 * max(1.0, _scale_of(face)):
        raise NotSupported("springrep backend: the profile must lie at the path's start, square to it")
    x = np.asarray(pl.xdir, float)
    start = Plane(np.asarray(p0, float), x, np.asarray(t0, float))
    region = _region_on(face, start)
    legs = []
    for i, (kind, a, ta, b, tb, length, c, r) in enumerate(path):
        if i:
            turn = _corner(path[i - 1][4], ta)
            if turn is not None:
                both_straight = kind == "line" and path[i - 1][0] == "line"
                legs.append(("miter" if both_straight else "turn", turn[0], tuple(map(float, turn[1]))))
        if kind == "line":
            legs.append(("line", float(length)))
        else:
            toward = (c - a) / np.linalg.norm(c - a)
            legs.append(("arc", float(r), float(length / r), tuple(map(float, np.cross(ta, toward)))))
    closed = len(path) > 1 and np.linalg.norm(path[-1][3] - path[0][1]) < 10 * _join_tol(edges(spine))
    if closed:
        turn = _corner(path[-1][4], path[0][2])
        if turn is not None and path[-1][0] == "line" and path[0][0] == "line":
            legs.append(("miter", turn[0], tuple(map(float, turn[1]))))
    feat = _feature("sweep")
    parts = [sr.sweep_along(prof, _plane_frame(start), legs, feat) for prof in region.profiles()]
    return Body(parts[0] if len(parts) == 1 else sr.union_all(parts))


def _line_meet(a, b):
    """Where the lines of segments a and b cross; None if they're parallel."""
    p, r = np.asarray(a[1], float), np.subtract(a[2], a[1])
    q, t = np.asarray(b[1], float), np.subtract(b[2], b[1])
    den = r[0] * t[1] - r[1] * t[0]
    if abs(den) < 1e-14:
        return None
    k = ((q - p)[0] * t[1] - (q - p)[1] * t[0]) / den
    return tuple(map(float, p + k * r))


def _sharpened(region, d):
    """The region with each convex arc that offsetting by d would shrink to nothing, between two straight sides,
    replaced by the corner the sides meet at."""
    loops = []
    for loop in region.loops():
        loop = list(_plain(loop))
        changed = True
        while changed:
            changed = False
            for i, sg in enumerate(loop):
                n = len(loop)
                prev, nxt = loop[i - 1], loop[(i + 1) % n]
                if sg[0] == "arc" and sg[2] + d * (1 if sg[4] > 0 else -1) <= 1e-9 and prev[0] == nxt[0] == "line":
                    x = _line_meet(prev, nxt)
                    if x is None:
                        continue
                    loop[i - 1] = ("line", prev[1], x, prev[3])
                    loop[(i + 1) % n] = ("line", x, nxt[2], nxt[3])
                    del loop[i]
                    changed = True
                    break
        loops.append(loop)
    return sr.Region(loops)


@_k
def revolve_shape(shape, axis_p, axis_d, angle_rad):
    """A flat region (a sketch's, or a flat face of a solid) swept round the axis through axis_p along axis_d by
    angle_rad radians."""
    items = shape.items if isinstance(shape, Group) else [shape]
    faces_ = [_face_as_region(f) for x in items for f in faces(x)]
    if not faces_:
        raise NotSupported(f"springrep backend: only flat regions can be revolved yet, not "
                           f"{shape_type(shape)}s")
    whole = abs(angle_rad) >= math.tau - 1e-9
    feat = _feature("revolve")
    parts = [sr.revolve(prof, _plane_frame(f.plane), tuple(map(float, axis_p)), tuple(map(float, axis_d)),
                        math.tau if whole else float(angle_rad), feat)
             for f in faces_ for prof in f.region.profiles()]
    return Body(parts[0] if len(parts) == 1 else sr.union_all(parts))


@_k
def sweep(profile_faces, path_wire, control=None):
    """Each profile swept along the path (holes in a profile become tunnels), joined."""
    if not profile_faces:
        raise KernelError("Select a profile to sweep")
    mode = (control or {}).get("mode", "none")
    hx = _helix_of(path_wire)
    if hx is not None:
        if mode not in ("none", "lock_direction") or (mode == "lock_direction" and abs(abs(
                float(np.asarray(control["dir"], float) @ hx.z) / np.linalg.norm(control["dir"])) - 1) > 1e-9):
            raise NotSupported(f"springrep backend: the {mode} sweep control along a helix isn't supported yet")
        feat = _feature("sweep")
        parts = [sr.helix(prof, _plane_frame(f.plane), tuple(map(float, hx.origin)), tuple(map(float, hx.z)),
                          hx.pitch / math.tau, -1 if hx.left else 1, math.tau * hx.turns, feat)
                 for f in map(_face_as_region, profile_faces) for prof in f.region.profiles()]
        return Body(parts[0] if len(parts) == 1 else sr.union_all(parts))
    if mode == "keep":
        return _sweep_kept(profile_faces, path_wire)
    if mode != "none" and not _control_changes_nothing(path_wire, control):
        raise NotSupported(f"springrep backend: the {mode} sweep control isn't supported yet")
    return fuse_all([pipe_shell(path_wire, _face_as_region(f)) for f in profile_faces])


def _helix_of(path):
    """The helix a path is, if it is one."""
    if isinstance(path, Helix):
        return path
    es = edges(path) if isinstance(path, (Group, Chain)) else []
    return es[0] if len(es) == 1 and isinstance(es[0], Helix) else None


def _sweep_kept(profile_faces, path_wire):
    """Keep profile orientation: the profile slides along a path of straight legs without turning, a slanted
    prism along each leg."""
    path = _path(path_wire)
    if any(leg[0] != "line" for leg in path):
        raise NotSupported("springrep backend: keeping the profile's orientation along curved paths isn't "
                           "supported yet")
    p0 = np.asarray(path[0][1], float)
    parts = [prism(translate(_face_as_region(f), np.asarray(a, float) - p0), np.asarray(b, float) - np.asarray(a, float))
             for f in profile_faces for _k_, a, _ta, b, *_rest in path]
    return fuse_all(parts)


def _control_changes_nothing(path_wire, control) -> bool:
    """Whether a profile control turns the profile just as the plain sweep does: on a flat path (straight legs and
    bends in one plane), locking to the plane's normal or to flat faces the path lies on; a guide alongside a
    straight path at a fixed distance."""
    path = _path(path_wire)
    mode = control.get("mode")
    tangents = [np.asarray(leg[2], float) for leg in path] + [np.asarray(leg[4], float) for leg in path]

    def square_to_path(d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        if any(abs(float(t @ d)) > 1e-7 * max(1.0, float(np.linalg.norm(t))) for t in tangents):
            return False
        pts = np.array([leg[1] for leg in path] + [leg[3] for leg in path], float)
        return float(np.ptp(pts @ d)) < 1e-6 * max(1.0, float(np.ptp(pts, axis=0).max()))   # one plane
    if mode == "lock_direction":
        return square_to_path(control["dir"])
    if mode == "lock_faces":
        fs = faces(control["support"])
        planes = [planar_face_plane(f) for f in fs]
        return bool(fs) and all(pl is not None and square_to_path(pl.normal) for pl in planes)
    if mode == "guide":
        if len(path) != 1 or path[0][0] != "line":
            return False
        g = _path(control["guide"])
        if len(g) != 1 or g[0][0] != "line":
            return False
        d = np.asarray(path[0][2], float) / np.linalg.norm(path[0][2])
        dg = np.asarray(g[0][2], float) / np.linalg.norm(g[0][2])
        return abs(abs(float(d @ dg)) - 1) < 1e-9
    return False


def _sketch_network(wires):
    """Straight sketch curves of one plane, each once (a curve picked twice counts once), split where two
    cross: loose sketch edges. None when that changes nothing, or for curves that aren't all straight lines of
    one sketch plane."""
    es = [e for w in wires for e in edges(w)]
    if len(es) < 2 or not all(isinstance(e, SketchEdge) for e in es):
        return None
    pl = es[0].face.plane
    segs = []
    for e in es:
        if e.face.plane is not pl:
            return None
        sg = e.seg()
        if sg[0] != "line":
            return None
        a, b = np.asarray(sg[1], float), np.asarray(sg[2], float)
        if not any((np.allclose(a, p) and np.allclose(b, q)) or (np.allclose(a, q) and np.allclose(b, p))
                   for p, q, _n in segs):
            segs.append((a, b, _seg_name(sg[3])))
    cuts = [[] for _ in segs]
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            (p, r), (q, t) = (segs[i][0], segs[i][1] - segs[i][0]), (segs[j][0], segs[j][1] - segs[j][0])
            den = r[0] * t[1] - r[1] * t[0]
            if abs(den) < 1e-14:
                continue
            u = ((q - p)[0] * t[1] - (q - p)[1] * t[0]) / den
            v = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
            eps = 1e-9
            if -eps <= u <= 1 + eps and -eps <= v <= 1 + eps:
                if eps < u < 1 - eps:
                    cuts[i].append(u)
                if eps < v < 1 - eps:
                    cuts[j].append(v)
    if len(segs) == len(es) and not any(cuts):
        return None
    out = []
    for (a, b, name), cs in zip(segs, cuts):
        ts = [0.0] + sorted(cs) + [1.0]
        for t0, t1 in zip(ts, ts[1:]):
            out.append(SketchEdge(_Loops(pl, [[("line", tuple(a + t0 * (b - a)), tuple(a + t1 * (b - a)), name)]]),
                                  0, 0))
    return out


def split_network(wires):
    """Curves for a surface that branch: cut the network at every junction (a point where three or more curves
    meet), giving one wire per run between junctions — so a + of four arms gives four. Curves that don't branch
    come back unchanged (the same wires). (Curves that cross without meeting at an end aren't split yet.)"""
    es = _sketch_network(wires)
    split = es is not None
    es = es if split else [e for w in wires for e in edges(w)]
    if len(es) < 2:
        return wires
    tol = 10 * _join_tol(es)
    nodes = []

    def node(p):
        for k, q in enumerate(nodes):
            if np.linalg.norm(p - q) < tol:
                return k
        nodes.append(p)
        return len(nodes) - 1
    ends = [tuple(node(p) for p in _ends(e)) for e in es]
    at = {}
    for i, (a, b) in enumerate(ends):
        at.setdefault(a, []).append(i)
        if b != a:
            at.setdefault(b, []).append(i)
    if max(len(v) for v in at.values()) <= 2 and not split:
        return wires
    seen, out = set(), []

    def walk(i, v):
        run, cur = [i], i
        while True:
            a, b = ends[cur]
            v = b if a == v else a
            nb = [x for x in at[v] if x != cur]
            if len(at[v]) != 2 or not nb or nb[0] in seen or nb[0] in run:
                return run
            cur = nb[0]
            seen.add(cur)
            run.append(cur)
    for i in range(len(es)):
        if i in seen:
            continue
        seen.add(i)
        a, b = ends[i]
        run = [i] if a == b else list(reversed(walk(i, b)[1:])) + walk(i, a)
        out.append(Chain([es[k] for k in run]))
    return out or wires


def _face_mesh(face: Sub, lin_defl) -> Mesh:
    """One face of a solid, meshed on its own (its share of the solid's mesh)."""
    b = face.body.b
    for f, pos, nor, tri in _display(b, float(lin_defl)):
        if f == face.i:
            v = np.frombuffer(pos, np.float32).reshape(-1, 3)
            t = np.frombuffer(tri, np.uint32).reshape(-1, 3)
            break
    else:
        v, nor, t = np.zeros((0, 3), np.float32), b"", np.zeros((0, 3), np.uint32)
    es = _face_edges(face.body, face.i)
    return Mesh(v, np.frombuffer(nor, np.float32).reshape(-1, 3), t.astype(np.uint32), np.zeros(len(t), np.int32),
                [(0, len(t))],
                [np.array(b.edge_points(e, float(lin_defl), EDGE_ANGLE), np.float32).reshape(-1, 3) for e in es],
                vertex_points(face).astype(np.float32), [list(range(len(es)))])


# ---------------------------------------------------------------------------------------------------- smaller queries and makers
TOPOLOGY_KINDS = ("VERTEX", "EDGE", "WIRE", "FACE", "SHELL", "SOLID")


def edge_geometry(edge) -> dict:
    """{"type": "line", "p", "d"}, {"type": "circle", "p", "d", "r"} or {"type": "other"}."""
    i = edge_info(edge)
    if i["type"] == CURVE_CODE["line"]:
        return {"type": "line", "p": np.array(i["p0"], float), "d": np.array(i["d"], float)}
    if i["type"] == CURVE_CODE["circle"]:
        return {"type": "circle", "p": np.array(i["center"], float), "d": np.array(i["axis"], float),
                "r": float(i["r"])}
    return {"type": "other"}


def fillet_specs(shape, specs):
    """Round several edges at once, each with its own radius: specs = [(edge, radius, radius2 or None)]. The
    result, or None if it doesn't work. (A radius that varies isn't supported here yet.)"""
    if any(r2 is not None for _e, _r, r2 in specs):
        raise NotSupported("springrep backend: rounding several edges at once with a varying radius isn't "
                           "supported yet")
    try:
        body, es = _edge_indices(shape, [e for e, _r, _r2 in specs])
        return Body(sr.fillet_radii(body.b, [(e, float(r)) for e, (_x, r, _r2) in zip(es, specs)],
                                    _feature("fillet")))
    except (KernelError, sr.SpringrepError):
        return None


@_k
def _half_space(tool, away_from, around):
    """A flat cutting surface (a sketch region or a flat face) as a solid block on its far side from the point
    `away_from`, its face on the surface, big enough to take in the shape `around`; None for any other tool."""
    fl = _flat(tool) if not isinstance(tool, Body) else None
    if fl is None:
        return None
    n = np.asarray(fl.plane.normal, float)
    o = np.asarray(fl.plane.origin, float)
    side = -1.0 if float((np.asarray(away_from, float) - o) @ n) > 0 else 1.0
    lo, hi = bbox(around)
    size = 4 * float(np.linalg.norm(hi - lo)) + 4 * float(np.linalg.norm((lo + hi) / 2 - o)) + 10
    z = n * side
    c = o - ((o - (lo + hi) / 2) - ((o - (lo + hi) / 2) @ n) * n)      # the middle of the shape, on the plane
    x = _x_for(z)
    fr = _frame(c - x * size / 2 - np.cross(z, x) * size / 2, z, x)
    return Body(sr.block(fr, (size, size, size), "halfspace"))


def _cutter(tool, away_from, around):
    hs = _half_space(tool, away_from, around)
    if hs is not None:
        return hs
    if isinstance(tool, Extended):                  # the far side of a curved surface: in or out of its solid
        if not point_in_solid(tool.body, away_from):
            return tool.body
        lo, hi = bbox(compound([around, tool.body]))
        pad = float(np.linalg.norm(hi - lo)) + 1.0
        return cut(box_between(lo - pad, hi + pad), tool.body)
    if isinstance(tool, Group):
        parts = [_cutter(x, away_from, around) for x in tool.items]
        return fuse_all(parts)
    return tool


def keep_piece_from(long_body, tool, seed):
    """Cut `long_body` (a profile swept too far) with `tool` and keep the piece that contains `seed` (a point
    just past the profile): the sweep up to where it first meets the tool."""
    rest = cut(long_body, _cutter(tool, seed, long_body))
    if abs(volume(rest) - volume(long_body)) < 1e-9 * max(1.0, abs(volume(long_body))):
        raise KernelError("It never reaches that — check the direction (click the arrow to flip it) or pick another")
    for sol in solids(rest):
        if point_in_solid(sol, seed):
            return sol
    raise KernelError("Couldn't find where the extrude meets that")


def reaches_end(piece, end) -> bool:
    """Does a piece kept by keep_piece_from / keep_sheet_from run on to the far end of the long sweep (`end`: the
    profile moved there)? Then what should have stopped it covers only part of the profile, and the sweep went
    round it (#179)."""
    if shape_type(end) == "face":
        pts = [interior_point(f) for f in faces(piece) if planar_face_plane(f) is not None]
    else:
        lines = [np.asarray(discretize_edge(e), float).reshape(-1, 3) for e in edges(piece)]
        pts = [(q[(len(q) - 1) // 2] + q[(len(q) - 1) // 2 + 1]) / 2 if len(q) == 2 else q[len(q) // 2]
               for q in lines if len(q) > 1]
    return any(_nearest(end, q)[0] < 1e-5 for q in pts)


def keep_sheet_from(long_sheet, tool, start):
    """The surface version of keep_piece_from: a sheet (curves swept too far) cut by `tool`, keeping what is still
    joined to the start curves `start`. springrep cuts solids only, so the sheet is thickened a little, the slab
    cut, and the faces of the piece at the start that lie on the sheet kept."""
    b = _body(long_sheet, "a surface").b
    if not _is_sheet(b):
        raise KernelError("springrep backend: expected a surface")
    lo, hi = bbox(long_sheet)
    t = max(1e-4, 1e-4 * float(np.linalg.norm(hi - lo)))
    p0 = np.asarray(_edge_at(edges(start)[0], [0.5])[0][0], float)

    def on_sheet(sb):
        out = []
        for f in sb.face_ids():
            q = sb.face_project(f, sb.face_centroid(f))
            if b.nearest(q, "boundary")[0] < t / 10:
                out.append(f)
        return out
    # thickened in front or behind, whichever leaves the faces on the sheet with the sheet's own edges (the
    # other side's corners can split them)
    want = sum(len(lp) for f in b.face_ids() for lp in b.face_loops(f))
    best = None
    for front in (True, False):
        try:
            sl = sr.thicken(b, t if front else 0.0, 0.0 if front else t, "keep")
        except sr.SpringrepError:
            continue
        got = sum(len(lp) for f in on_sheet(sl) for lp in sl.face_loops(f))
        if best is None or abs(got - want) < best[0]:
            best = (abs(got - want), sl, front)
    if best is None:
        raise KernelError("Couldn't find where the surface meets that")
    _, sl, front = best
    slab = Body(sl)
    rest = cut(slab, _cutter(tool, p0, long_sheet))
    if len(solids(rest)) <= 1 and abs(volume(rest) - volume(slab)) < 1e-6 * volume(slab):
        raise KernelError("It never reaches that — check the direction (click the arrow to flip it) or pick another")
    keep = []
    for sol in solids(rest):
        sb = sol.b
        if sb.nearest(tuple(map(float, p0)), "boundary")[0] > t / 4:
            continue
        keep += [(sb, f) for f in on_sheet(sb)]
    if not keep:
        raise KernelError("Couldn't find where the surface meets that")
    got = sr.sheet_from_faces_of(keep, None)
    return Body(sr.sheet_flipped(got) if front else got)



def topology_counts(shape) -> dict:
    """How many distinct vertices, edges, wires, faces, shells and solids a shape has (shared ones once)."""
    if isinstance(shape, Body):
        b = shape.b
        n_sol = len(b.solid_ids())
        f2, w2, e2, v2 = _glued_once(shape) if shape.glue else (0, 0, 0, 0)
        return {"VERTEX": len(b.vertex_ids()) - v2, "EDGE": len(b.edge_ids()) - e2,
                "WIRE": sum(len(b.face_loops(f)) for f in b.face_ids()) - w2, "FACE": len(b.face_ids()) - f2,
                "SHELL": n_sol, "SOLID": n_sol}
    return {"VERTEX": len(vertex_points(shape)), "EDGE": len(edges(shape)),
            "WIRE": len(explore(shape, "wire")) if shape_type(shape) in ("face", "wire", "compound") else 0,
            "FACE": len(faces(shape)), "SHELL": 0, "SOLID": 0}


def rotate_point(q, axis_p, axis_d, angle_deg):
    """A point turned about an axis (right-hand rule)."""
    M = rotation(axis_p, axis_d, math.radians(angle_deg))
    return M[:3, :3] @ np.asarray(q, float) + M[:3, 3]


def box_between(lo, hi):
    """The box with opposite corners lo and hi."""
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return box(*(hi - lo), corner=lo)


@_k
def circle_face(centre, normal, xdir, radius):
    """A flat round face about `centre` in the plane square to `normal` (xdir: where its seam starts)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    x = np.asarray(xdir, float)
    x = x - (x @ n) * n
    pl = Plane(np.asarray(centre, float), x / np.linalg.norm(x), n)
    return SketchFace(pl, sr.Region([[("arc", (0.0, 0.0), float(radius), 0.0, math.tau, "circle")]]))


def plane_square(plane: Plane, half):
    """A square of a plane, 2·half across, centred on its origin."""
    return plane_face(plane, plane.origin, half)


def extend_edge(edge, big):
    """A straight edge as a line `big` long each way, an arc as its whole circle; any other edge as it is."""
    if not (isinstance(edge, Sub) and edge.kind == "edge"):
        return edge
    c = edge.body.b.edge_curve(edge.i)
    if c["kind"] == "line":
        (p, q) = _edge_at(edge, [0.0, 1.0])[0]
        d = (q - p) / max(float(np.linalg.norm(q - p)), 1e-300)
        return segment_edge(p - big * d, p + big * d)
    if c["kind"] == "circle":
        pl = Plane(np.asarray(c["origin"], float), np.asarray(c["x"], float), np.asarray(c["z"], float))
        return make_sketch_edges(pl, [{"type": "circle", "c": (0.0, 0.0), "r": float(c["radius"]), "id": "circle"}])[0]
    return edge


def extend_face(face, big):
    """A face grown to its whole surface: a plane `big` each way, a cylinder `big` along its axis each way, a
    sphere whole; any other face as it is."""
    if not (isinstance(face, Sub) and face.kind == "face"):
        return face
    s = face.body.b.face_surface(face.i)
    o, z = np.asarray(s.get("origin", (0, 0, 0)), float), np.asarray(s.get("z", (0, 0, 1)), float)
    if s["kind"] == "plane":
        return plane_square(planar_face_plane(face), big)
    if s["kind"] == "cylinder":
        cyl = cylinder(o - big * z, z, float(s["radius"]), 2 * big)
        return next(f for f in faces(cyl) if face_info(f)["type"] == SURFACE_CODE["cylinder"])
    if s["kind"] == "sphere":
        return faces(sphere(float(s["radius"]), o))[0]
    return face


def termination_plane(pl: Plane, offset=0.0, start_point=None, size=1e4):
    n = np.asarray(pl.normal, float)
    o = np.asarray(pl.origin, float)
    if abs(offset) > 1e-12:
        side = 1.0
        if start_point is not None and float((np.asarray(start_point, float) - o) @ n) < 0:
            side = -1.0
        o = o + n * side * float(offset)
    return plane_square(Plane(o, np.asarray(pl.xdir, float), n), size)


def faces_at_edge(shape, edge):
    """The faces either side of an edge of shape (one, for a seam)."""
    if not (isinstance(edge, Sub) and edge.kind == "edge"):
        return []
    body = edge.body
    if isinstance(shape, Body) and shape is not body:
        return []
    return [Sub(body, "face", f) for f in dict.fromkeys(body.b.edge_faces(edge.i))]


def moment_of_inertia(shape, axis_p, axis_d, dim) -> float:
    """The moment of inertia (unit density) about an axis of the shape's volume (dim 3)."""
    if dim != 3:
        raise NotSupported("springrep backend: moments of inertia of faces or edges aren't supported yet")
    v, c, inertia = _body(shape).b.mass_properties()
    d = np.asarray(axis_d, float) / np.linalg.norm(axis_d)
    r = np.asarray(c, float) - np.asarray(axis_p, float)
    r = r - (r @ d) * d
    return float(d @ np.asarray(inertia, float) @ d + v * (r @ r))


def combine(shapes):
    """Results of moving several profiles: solids are fused into one body; anything else kept side by side."""
    shapes = [s for s in shapes if s is not None]
    if not shapes:
        return None
    if all(solids(s) for s in shapes):
        return fuse_all(shapes)
    return shapes[0] if len(shapes) == 1 else compound(shapes)


def _arc_edge3(a, m, b, name="arc"):
    """The circular arc edge from a through m to b (3D points)."""
    a, m, b = (np.asarray(p, float) for p in (a, m, b))
    n = np.cross(m - a, b - a)
    if np.linalg.norm(n) < 1e-12:
        raise KernelError("The arc's points are in line")
    x = (b - a) / np.linalg.norm(b - a)
    pl = Plane(a, x, n / np.linalg.norm(n))
    arc = _arc_through(pl.to_local(a), pl.to_local(m), pl.to_local(b))
    return SketchEdge(_Loops(pl, [[("arc", *arc, name)]]), 0, 0)


def wire_from_segments(segments):
    """A wire from segments in order: ("line", a, b) or ("arc", a, through, b). Points are 3D."""
    es = [segment_edge(s[1], s[2]) if s[0] == "line" else _arc_edge3(s[1], s[2], s[3]) for s in segments]
    return Chain(es)


def face_edge_indices(shape, face_indices):
    """Indices (in edges(shape) order) of the edges bounding the given faces."""
    body = _body(shape)
    at = {e: k for k, e in enumerate(body.b.edge_ids())}
    fids = body.b.face_ids()
    return {at[e] for fi in face_indices if 0 <= fi < len(fids) for e in _face_edges(body, fids[fi])}


def edge_sample(edge, n) -> np.ndarray:
    """n points along an edge, evenly spaced in its parameter, from one end to the other."""
    return _edge_at(edge, np.linspace(0.0, 1.0, int(n)))[0]


def unplaced_key(shape) -> int:
    """shape_key() ignoring where the shape is placed: a moved copy of a face keeps the original's key. springrep
    keeps a face's name through moves and the features after it, so a named face's key is its name."""
    if isinstance(shape, Sub) and shape.kind == "face":
        names = face_names(shape)
        if names:
            return hash(("springrep face", tuple(names)))
    return shape_key(shape)


def surface_handle(face):
    """None: springrep's faces carry no shared surface object to compare with `is` (naming compares surfaces by
    their equations, and moved faces by unplaced_key)."""
    return None


# ---------------------------------------------------------------------------------------------------- lofts
def _sections(profiles):
    """Loft sections [(profile, frame)] of flat regions or closed wires, in order."""
    out = []
    for w in profiles:
        f = _face_as_region(w) if isinstance(w, Sub) else w if isinstance(w, SketchFace) else wire_face(w)
        profs = f.region.profiles()
        if len(profs) != 1:
            raise NotSupported("springrep backend: a loft section of several separate pieces isn't supported yet")
        out.append((profs[0], _plane_frame(f.plane)))
    return out


@_k
def thru_sections(wires, solid=True, ruled=True):
    """A loft through the closed wires in order, straight between them if ruled."""
    feat = _feature("loft")
    b = sr.loft(_sections(wires), bool(ruled), feat)
    return Body(b) if solid else _open_ends(b, feat)


def _open_ends(b, feat):
    """A lofted solid as the surface of its sides: its end faces left out."""
    ends = set(b.faces_named(f"{feat}.start")) | set(b.faces_named(f"{feat}.end"))
    return Body(sr.sheet_from_faces(b, [f for f in b.face_ids() if f not in ends]))


@_k
def loft(profile_faces, ruled=False):
    if len(profile_faces) < 2:
        raise KernelError("Select at least two profiles, in order")
    return Body(sr.loft(_sections(profile_faces), bool(ruled), _feature("loft")))


@_k
def loft_wires(wires, solid=True, ruled=False, path=None):
    """Loft through wires in order (a point may be the last); a solid only, and not along a path, yet."""
    if len(wires) < 2:
        raise KernelError("Select at least two profiles, in order")
    if path is not None:
        raise NotSupported("springrep backend: lofts along a path aren't supported yet")
    pts = [i for i, w in enumerate(wires) if isinstance(w, Point) or shape_type(w) == "vertex"]
    if any(0 < i < len(wires) - 1 for i in pts):
        raise KernelError("A point can only be the first or the last profile of a loft")
    ws = list(wires)
    if pts and pts[0] == 0:
        ws = ws[::-1]                                   # a loft from a point is one to it, the other way round
    apex = None
    if isinstance(ws[-1], Point) or shape_type(ws[-1]) == "vertex":
        apex = tuple(map(float, vertex_points(ws.pop())[0]))
    if apex is None and len(ws) < 2 or not ws:
        raise KernelError("Select at least two profiles, in order")
    feat = _feature("loft")
    try:
        b = sr.loft(_sections(ws), bool(ruled), feat, apex)
        return Body(b) if solid else _open_ends(b, feat)
    except sr.SpringrepError as e:
        raise KernelError(f"Loft failed — try profiles with similar shapes ({e})") from e



def _chain_face(chain: Chain) -> SketchFace:
    """The flat region a closed chain of lines and arcs bounds, on the plane they lie in."""
    es = edges(chain)
    pts = np.vstack([edge_points(e, 8) for e in es])
    ctr = pts.mean(0)
    _u, sv, vt = np.linalg.svd(pts - ctr)
    if sv[-1] > 1e-7 * max(1.0, sv[0]):
        raise KernelError("The wire isn't flat")
    n = vt[2]
    pl = Plane(ctr, vt[0], n)
    loop = []
    for e in es:
        a, m, b = _edge_at(e, [0.0, 0.5, 1.0])[0]
        loop.append((e, a, m, b))
    # end to end: orient each edge from where the last ended
    path, tail = [], None
    first_a, first_b = loop[0][1], loop[0][3]
    if len(loop) > 1:
        nxt = loop[1]
        if min(np.linalg.norm(first_a - nxt[1]), np.linalg.norm(first_a - nxt[3])) < \
                min(np.linalg.norm(first_b - nxt[1]), np.linalg.norm(first_b - nxt[3])):
            loop[0] = (loop[0][0], first_b, loop[0][2], first_a)
    for k, (e, a, m, b) in enumerate(loop):
        if tail is not None and np.linalg.norm(b - tail) < np.linalg.norm(a - tail):
            a, b = b, a
        tail = b
        ua, um, ub = pl.to_local(a), pl.to_local(m), pl.to_local(b)
        if curve_type(e) == "line":
            path.append(("line", ua, ub, f"e{k}"))
        elif curve_type(e) == "circle":
            if math.dist(ua, ub) < 1e-9:                      # a whole circle
                c = edge_info(e)["center"]
                cu = pl.to_local(c)
                r = math.dist(cu, ua)
                a0 = math.atan2(ua[1] - cu[1], ua[0] - cu[0])
                path.append(("arc", cu, r, a0, math.tau, f"e{k}"))
            else:
                path.append(("arc", *_arc_through(ua, um, ub), f"e{k}"))
        else:
            raise NotSupported(f"springrep backend: a face bounded by {curve_type(e)} edges isn't supported yet")
    return SketchFace(pl, sr.Region([_ccw(path)]))


# ---------------------------------------------------------------------------------------------------- face edits
@_k
def draft(shape, face_list, pull_dir, angle_deg, neutral: Plane):
    """The faces tilted by angle_deg about where they meet the neutral plane, to draw along pull_dir."""
    if not face_list:
        raise KernelError("Select faces to draft")
    body = _body(shape)
    ids = []
    for f in face_list:
        if not (isinstance(f, Sub) and f.kind == "face" and f.body is body):
            raise KernelError("springrep backend: the faces must be faces of this solid")
        ids.append(f.i)
    try:
        return Body(body.b.draft(ids, _plane_frame(neutral), tuple(map(float, pull_dir)), math.radians(angle_deg)))
    except sr.SpringrepError as e:
        raise KernelError(f"Draft failed — try a smaller angle ({e})") from e


def move_face(shape, face, distance):
    """Push (distance > 0) or pull (distance < 0) a flat face along its normal, growing or cutting the body."""
    n = outward_normal(face)
    if n is None:
        raise KernelError("Move face works on flat faces")
    if abs(distance) < 1e-9:
        return shape
    if distance > 0:
        return clean(fuse(shape, extrude([face], n, distance)))
    out = clean(cut(shape, extrude([face], -n, -distance)))
    if solids(shape) and not solids(out):                        # (#179)
        raise KernelError("Moving the face that far leaves nothing of the part — use a smaller distance")
    return out


def _wire_run(wire):
    """The wire's edges end to end: [(edge, forward)], from its start."""
    es = edges(wire)
    if len(es) == 1:
        return [(es[0], True)]
    ends = [_ends(e) for e in es]
    tol = 10 * _join_tol(es)
    a, b = ends[0]
    fwd0 = min(np.linalg.norm(b - q) for q in ends[1]) <= min(np.linalg.norm(a - q) for q in ends[1])
    run, tail = [(es[0], fwd0)], b if fwd0 else a
    for e, (p, q) in zip(es[1:], ends[1:]):
        f = np.linalg.norm(p - tail) <= np.linalg.norm(q - tail)
        run.append((e, f))
        tail = q if f else p
    return run


def wire_ends(wire):
    """First and last points of a wire (in its edge order)."""
    run = _wire_run(wire)
    (e0, f0), (e1, f1) = run[0], run[-1]
    a = _ends(e0)[0 if f0 else 1]
    b = _ends(e1)[1 if f1 else 0]
    return np.asarray(a, float), np.asarray(b, float)


def _param_along(edge, share):
    """The parameter (0 to 1) at a share of the edge's arc length. Lines, arcs and helices run evenly; the rest
    are measured."""
    if share <= 0.0 or share >= 1.0 or isinstance(edge, Helix) or curve_type(edge) in ("line", "circle"):
        return share
    known = _ALONG.get(id(edge))
    if known is None or known[0] is not edge:
        ts = np.linspace(0.0, 1.0, 1025)
        speed = np.linalg.norm(_edge_at(edge, ts)[1], axis=1)
        far = np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2)])
        if len(_ALONG) > 32:
            _ALONG.clear()
        known = _ALONG[id(edge)] = (edge, ts, far / (far[-1] or 1.0))
    return float(np.interp(share, known[2], known[1]))


_ALONG: dict = {}


def wire_frames(wire, distances, from_end=False):
    """Points and unit tangents along a wire at the given arc-length distances from its start (or its end, going
    back): [(point, tangent)], plus the wire's length and whether it's closed."""
    run = _wire_run(wire)
    lens = [edge_length(e) for e, _f in run]
    length = float(sum(lens))
    a, b = wire_ends(wire)
    closed = length > 0 and np.linalg.norm(a - b) < 10 * _join_tol([e for e, _f in run])
    out = []
    for s in distances:
        s = float(min(max(s, 0.0), length))
        if from_end:
            s = length - s
        k, acc = 0, 0.0
        while k < len(run) - 1 and acc + lens[k] < s:
            acc += lens[k]
            k += 1
        e, f = run[k]
        t = (s - acc) / lens[k] if lens[k] > 0 else 0.0
        p, d = _edge_at(e, [_param_along(e, t if f else 1.0 - t)])
        tang = d[0] if f else -d[0]
        tang = tang / (np.linalg.norm(tang) or 1.0)
        out.append((p[0], -tang if from_end else tang))
    return out, length, bool(closed)


def edge_polyline(edge, n=32):
    """Points along an edge for drawing it: a line's two ends, else n + 1 points evenly in its parameter."""
    return list(edge_points(edge, n))


def offset_outline(shape, d, join="arc"):
    """The wires of a face's (or flat wire's) outline offset by d in its plane, corners joined by arcs. (Corners
    carried on until the sides meet, "intersection", aren't supported yet.)"""
    face = _flat(shape) if not isinstance(shape, (SketchWire, Chain)) else wire_face(shape)
    if face is None:
        raise KernelError("Couldn't offset that outline")
    if join != "arc":
        return _offset_sharp(face, float(d))
    try:
        grown = face.region.offset(float(d))
    except sr.SpringrepError:
        try:
            grown = _sharpened(face.region, float(d)).offset(float(d))
        except (sr.SpringrepError, KernelError) as e:
            raise KernelError("Couldn't offset that outline") from e
    if grown.is_empty():
        raise KernelError("Couldn't offset that outline")
    out = []
    for piece in grown.pieces():
        f = SketchFace(face.plane, piece)
        out += [SketchWire(f, i) for i in range(len(f.loops()))]
    return out


def _offset_sharp(face: SketchFace, d):
    """The outline of a region bounded by straight sides, offset by d with each corner carried on until the sides
    meet: each side moved out (in, for d < 0) and cut where it meets the next."""
    out = []
    for piece in face.region.pieces():
        loops = []
        for loop in piece.loops():
            if any(sg[0] != "line" for sg in loop):
                raise NotSupported("springrep backend: sharp-cornered offsets of curved outlines aren't supported yet")
            moved = []
            for sg in loop:
                a, b = np.asarray(sg[1], float), np.asarray(sg[2], float)
                t = (b - a) / np.linalg.norm(b - a)
                nrm = np.array([t[1], -t[0]])                # to the right: away from the material
                moved.append(("line", tuple(a + d * nrm), tuple(b + d * nrm), _seg_name(sg[3])))
            pts = []
            for i in range(len(moved)):
                x = _line_meet(moved[i - 1], moved[i])
                pts.append(x if x is not None else moved[i][1])
            loops.append([("line", pts[i], pts[(i + 1) % len(pts)], moved[i][3]) for i in range(len(pts))])
        r = sr.Region([_ccw(loops[0])])
        for hole in loops[1:]:
            r = r.combine(sr.Region([_ccw(hole)]), "cut")
        if not r.is_empty():
            f = SketchFace(face.plane, r)
            out += [SketchWire(f, i) for i in range(len(f.loops()))]
    if not out:
        raise KernelError("Couldn't offset that outline")
    return out


# ---------------------------------------------------------------------------------------------------- surfaces (sheets)
def _sheet_of(shape):
    """A surface as a springrep sheet: a sheet body as it is, a face of a solid copied, a sketch region as the flat
    faces it bounds (facing along its plane's normal), sheets of a group side by side. None for anything else."""
    if isinstance(shape, Body):
        return shape.b if _is_sheet(shape.b) else None
    if isinstance(shape, Sub) and shape.kind == "face":
        return sr.sheet_from_faces(shape.body.b, [shape.i])
    if isinstance(shape, SketchFace):
        out = None
        for prof in shape.region.profiles():
            b = sr.extrude(prof, _plane_frame(shape.plane), 1.0, "region")
            cap = sr.sheet_flipped(sr.sheet_from_faces(b, b.faces_named("region.start")))
            out = cap if out is None else out.joined(cap)
        return out
    if isinstance(shape, Group):
        parts = [_sheet_of(x) for x in shape.items]
        if not parts or any(p is None for p in parts):
            return None
        out = parts[0]
        for p in parts[1:]:
            out = out.joined(p)
        return out
    return None


def _sheet_pieces(b):
    """Each shell of a sheet as a sheet of its own."""
    shells_ = b.shell_faces()
    return [b] if len(shells_) <= 1 else [sr.sheet_from_faces(b, fs) for fs in shells_]


def shells(shape):
    if isinstance(shape, Body):
        if _is_sheet(shape.b):
            return [Body(x) for x in _sheet_pieces(shape.b)]
        return []
    return []


def sew_faces(shapes, tol=1e-4):
    """The faces of the shapes as one sheet, edges whose ends meet within tol joined."""
    pairs = []
    for sh in shapes:
        for f in faces(sh):
            if isinstance(f, Sub):
                pairs.append((f.body.b, f.i))
            else:
                s = _sheet_of(f)
                pairs += [(s, i) for i in s.face_ids()]
    if not pairs:
        raise KernelError("Nothing to sew")
    return Body(sr.sheet_from_faces_of(pairs, float(tol)))


def _boundary_edges(b):
    return [e for e in b.edge_ids() if len(b.edge_faces(e)) == 1]


def surface_pieces(body):
    """Each connected sheet of a surface result as its own body. Sheets that meet edge to edge are sewn into one;
    where three or more faces meet along an edge (the middle of a +, a T) the sheets stay separate bodies.
    Sheets whose edges meet but don't match one for one (one edge of a sheet along two of another) can't be sewn
    by springrep: they are kept together as one body of two shells."""
    if not isinstance(body, Body) or not _is_sheet(body.b) or len(body.b.face_ids()) <= 1:
        return [body]
    b = body.b
    try:
        b = sr.sheet_from_faces_of([(body.b, i) for i in body.b.face_ids()], None)
    except sr.SpringrepError:
        pass
    pieces = _sheet_pieces(b)
    if len(pieces) == 1:
        return [Body(pieces[0])]
    lo, hi = bbox(body)
    tol = 1e-7 * max(1.0, float(np.linalg.norm(hi - lo)))
    bnd = [_boundary_edges(x) for x in pieces]
    parent = list(range(len(pieces)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, x in enumerate(pieces):
        xb = Body(x)
        for e in bnd[i]:
            m = tuple(map(float, _edge_at(Sub(xb, "edge", e), [0.5])[0][0]))
            at = [j for j, y in enumerate(pieces) if j != i and bnd[j]
                  and y.nearest(m, "edges", bnd[j])[0] < tol]
            if len(at) == 1:                              # just one other sheet there: they meet edge to edge
                parent[root(at[0])] = root(i)
    groups = {}
    for i in range(len(pieces)):
        groups.setdefault(root(i), []).append(pieces[i])
    out = []
    for g in groups.values():
        j = g[0]
        for x in g[1:]:
            j = j.joined(x)
        out.append(Body(j))
    return out


def thicken_simple(shape, t):
    """A face or sheet made into a solid t thick along its normal (against it if t < 0); None if that fails."""
    s = _sheet_of(shape)
    if s is None or abs(t) < 1e-12:
        return None
    try:
        return Body(sr.thicken(s, max(float(t), 0.0), max(-float(t), 0.0), _feature("thicken")))
    except sr.SpringrepError:
        return None


def offset_sheet(shape, d):
    """A face or sheet moved d along its normal; None if that fails."""
    s = _sheet_of(shape)
    if s is None:
        return None
    if abs(d) < 1e-12:
        return Body(s)
    try:
        return Body(sr.sheet_offset(s, float(d), _feature("offset")))
    except sr.SpringrepError:
        return None


def offset_surface(face, distance):
    """A new surface at `distance` from `face` along its outward normal (negative = the other way): a sheet."""
    if abs(distance) < 1e-9:
        raise KernelError("Offset distance is zero")
    got = offset_sheet(face, distance)
    if got is None:
        raise KernelError("Couldn't offset that surface by this distance")
    return got


def surface_point_normal(face, pt=None):
    """(point, outward unit normal) on a face: the point of the face nearest `pt`, or its middle when pt is None."""
    if isinstance(face, SketchFace):
        n = np.asarray(face.plane.normal, float)
        q = area_centroid(face)[1] if pt is None else np.asarray(pt, float)
        o = np.asarray(face.plane.origin, float)
        return q - ((q - o) @ n) * n, n / np.linalg.norm(n)
    f = _sub_face(face)
    b = f.body.b
    p = b.face_centroid(f.i) if pt is None else tuple(map(float, pt))
    q = np.array(b.face_project(f.i, tuple(map(float, p))), float)
    n = np.array(b.face_normal_near(f.i, tuple(q)), float)
    if np.linalg.norm(n) < 1e-12:
        raise KernelError("The surface has no direction there")
    return q, n / np.linalg.norm(n)


def normal_at_middle(face) -> np.ndarray:
    """The face's outward normal at its middle."""
    return surface_point_normal(face)[1]


def _sub_face(face):
    if isinstance(face, Sub) and face.kind == "face":
        return face
    if isinstance(face, Body) and len(face.b.face_ids()) == 1:
        return Sub(face, "face", face.b.face_ids()[0])
    raise KernelError(f"springrep backend: expected a face, got {type(face).__name__}")


def tool_normal_at(point, tool):
    """(distance, nearest point, unit normal there) from a point to a cutting surface, or None. Only a nearest
    point inside a face counts, not one on its boundary."""
    p = np.asarray(point, float)
    best = None
    for f in faces(tool):
        try:
            q, n = surface_point_normal(f, p)
        except KernelError:
            continue
        if classify(f, q, 1e-7 * _scale_of(f)) != "in":
            continue
        d = float(np.linalg.norm(p - q))
        if best is None or d < best[0]:
            best = (d, q, n)
    return best


def side_of(point, tool) -> float:
    """Which side of a cutting surface (a face or a shell) a point is on: + on the side its normal points to."""
    p = np.asarray(point, float)
    got = tool_normal_at(p, tool)
    if got is not None:
        return float((p - got[1]) @ got[2])
    best, dmin = 0.0, None
    for f in faces(tool):
        try:
            q, n = surface_point_normal(f, p)
        except KernelError:
            continue
        d = float(np.linalg.norm(p - q))
        if dmin is None or d < dmin:
            dmin, best = d, float((p - q) @ n)
    return best


def has_faces(shape) -> bool:
    return bool(faces(shape))


def grow_flat_face(face, d):
    """A flat face with its outer boundary grown outwards by d all round, its holes left out (None for curved
    faces): straight sides carried on until they meet, curved outlines grown round."""
    fl = _flat(face)
    if fl is None:
        return None
    outer = SketchFace(fl.plane, sr.Region([_ccw(_plain(fl.region.pieces()[0].loops()[0]))]))
    try:
        if all(sg[0] == "line" for sg in outer.loops()[0]):
            loop = _offset_sharp(outer, d)[0]
            return SketchFace(fl.plane, sr.Region([_ccw(_plain(loop.face.loops()[loop.loop]))]))
        return SketchFace(fl.plane, outer.region.offset(float(d)))
    except (KernelError, sr.SpringrepError):
        return None


# ---------------------------------------------------------------------------------------------------- thin walls from curves
def _seg_moved(sg, d):
    """A segment moved d to its right (as it runs), on its plane."""
    if sg[0] == "line":
        a, b = np.asarray(sg[1], float), np.asarray(sg[2], float)
        t = (b - a) / np.linalg.norm(b - a)
        r = d * np.array([t[1], -t[0]])
        return ("line", tuple(a + r), tuple(b + r), sg[3])
    c, rad, a0, sw = sg[1], sg[2], sg[3], sg[4]
    r2 = rad + d if sw > 0 else rad - d                   # a counter-clockwise arc has its outside on its right
    if r2 <= 1e-9:
        raise KernelError("Couldn't thicken that curve — try a smaller thickness")
    return ("arc", c, r2, a0, sw, sg[5])


def _run_moved(run, d, closed):
    """A run of segments moved d to its right, the moved segments carried on, or cut back, until they meet."""
    if abs(d) < 1e-12:
        return list(run)
    moved = [_seg_moved(sg, d) for sg in run]
    n = len(moved)
    joints = range(n) if closed else range(1, n)
    meet = {}
    for i in joints:
        p, q = moved[i - 1], moved[i]
        e, s = _seg_ends(p)[1], _seg_ends(q)[0]
        if np.linalg.norm(e - s) < 1e-7 * max(1.0, float(np.abs(e).max())):
            continue                                      # tangent: they still meet
        if p[0] == "line" and q[0] == "line":
            x = _line_meet(p, q)
            if x is not None:
                meet[i] = x
                continue
        raise NotSupported("springrep backend: thickening curves with sharp corners at arcs isn't supported yet")
    out = []
    for i, sg in enumerate(moved):
        sg = list(sg)
        if i in meet and sg[0] == "line":
            sg[1] = meet[i]
        if (i + 1) % n in meet and (closed or i + 1 < n) and sg[0] == "line":
            sg[2] = meet[(i + 1) % n]
        out.append(tuple(sg))
    return out


def flat_face_in_wire(wire, normal=None):
    """The flat face inside a closed flat wire."""
    if isinstance(wire, SketchWire):
        return SketchFace(wire.face.plane, sr.Region([_ccw(_plain(wire.face.loops()[wire.loop]))]))
    fr = _flat_run(wire)
    if fr is None:
        raise KernelError("Couldn't make a flat face from that curve")
    pl, run = fr
    return SketchFace(pl, sr.Region([_ccw(_plain(run))]))


def faces_from_wires(wires):
    """The flat face inside each wire, leaving out any wire that doesn't make one."""
    out = []
    for w in wires:
        try:
            out.append(flat_face_in_wire(w))
        except (KernelError, sr.SpringrepError):
            pass
    return out


def thin_outlines(wire, thickness, side="mid", normal=None, thickness2=None):
    """The outline(s) of a thickened wire: (outer, inner) for a closed wire (a ring), (band, None) for an open one
    (a band with square ends). side: 'mid', 'one', 'other' or 'two' (thickness / thickness2 either side)."""
    t = float(thickness)
    t2 = float(thickness if thickness2 is None else thickness2)
    if t <= 0 or (side == "two" and (t2 < 0 or t + t2 <= 0)):
        raise KernelError("Thickness must be positive")
    a, b = {"mid": (t / 2, -t / 2), "one": (t, 0.0), "other": (0.0, -t),
            "two": (t, -t2)}.get(side, (t / 2, -t / 2))
    fr = _flat_run(wire)
    if fr is None:
        raise NotSupported("springrep backend: only sketch curves can be thickened yet")
    pl, run = fr
    ends = _seg_ends(run[0])[0], _seg_ends(run[-1])[1]
    closed = bool(np.linalg.norm(ends[0] - ends[1]) < 1e-7 * max(1.0, float(np.abs(ends[0]).max())))
    # OpenCascade's sense: a positive offset goes outward from a closed curve, whichever way it's drawn, and to the
    # right of an open one about the normal
    if _loop_area(run) < 0 if closed else \
            normal is not None and float(np.asarray(normal, float) @ np.asarray(pl.normal, float)) < 0:
        a, b = -a, -b
    ra, rb = _run_moved(run, a, closed), _run_moved(run, b, closed)
    if closed:
        wa, wb = _loop_wire(ra, pl), _loop_wire(rb, pl)
        return (wa, wb) if abs(_loop_area(ra)) >= abs(_loop_area(rb)) else (wb, wa)
    a1, b1 = _seg_ends(ra[-1])[1], _seg_ends(rb[-1])[1]
    b0, a0 = _seg_ends(rb[0])[0], _seg_ends(ra[0])[0]
    band = ra + [("line", tuple(a1), tuple(b1), "end")] + [_seg_reversed(x) for x in reversed(rb)] + \
        [("line", tuple(b0), tuple(a0), "start")]
    band = [x for x in band if x[0] != "line" or np.linalg.norm(np.subtract(x[2], x[1])) > 1e-9]
    return _loop_wire(band, pl), None


# ---------------------------------------------------------------------------------------------------- phase 2
def edge_closest(edge, pt):
    """(point on the edge nearest `pt`, unit tangent of the edge there)."""
    p = np.asarray(pt, float)
    ts = np.linspace(0.0, 1.0, 257)
    pts, _d = _edge_at(edge, ts)
    i = int(np.argmin(np.linalg.norm(np.asarray(pts) - p, axis=1)))
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
    for _ in range(60):                                 # golden-section search between the neighbours
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        (pa,), _ = _edge_at(edge, [a])
        (pb,), _ = _edge_at(edge, [b])
        if np.linalg.norm(pa - p) < np.linalg.norm(pb - p):
            hi = b
        else:
            lo = a
    t = (lo + hi) / 2
    (on,), (d,) = _edge_at(edge, [t])
    d = np.asarray(d, float)
    if np.linalg.norm(d) < 1e-12:
        raise KernelError("The edge has no direction at that point")
    return np.asarray(on, float), d / np.linalg.norm(d)


def topology_indices(shape):
    """How a shape's faces, edges and vertices connect, by index into faces(shape), edges(shape) and the vertex
    list returned: (vertices, face_wires, edge_verts)."""
    body = _body(shape)
    b = body.b
    epos = {e: k for k, e in enumerate(b.edge_ids())}
    vids = list(b.vertex_ids())
    vpos = {v: k for k, v in enumerate(vids)}
    face_wires = []
    for f in b.face_ids():
        ws = []
        for loop in b.face_loops(f):
            ids = []
            for e, _rev in loop:
                k = epos.get(e)
                if k is not None and k not in ids:
                    ids.append(k)
            ws.append(ids)
        face_wires.append(ws)
    edge_verts = []
    for e in b.edge_ids():
        vs = []
        for v in b.edge_vertices(e):
            k = vpos.get(v)
            if k is not None and k not in vs:
                vs.append(k)
        edge_verts.append(vs)
    return [Sub(body, "vertex", v) for v in vids], face_wires, edge_verts


def edge_classes(shape, ang_tol: float = 1e-3) -> list:
    """For each edge (in edges() order): 'sharp', 'tangent' (the faces either side meet smoothly) or 'boundary'
    (an open edge with a face on one side only). Edges on no face are 'sharp'."""
    if isinstance(shape, Sub) and shape.kind == "face":       # a face on its own: edges it meets twice are seams
        uses = [e for loop in shape.body.b.face_loops(shape.i) for e, _r in loop]
        return ["sharp" if uses.count(e.i) > 1 else "boundary" for e in edges(shape)]
    if not isinstance(shape, Body):
        return ["sharp"] * len(edges(shape))
    b = shape.b
    out = []
    for e in b.edge_ids():
        fs = b.edge_faces(e)
        if len(fs) == 1:
            out.append("boundary")
        elif len(fs) == 2 and fs[0] != fs[1]:
            p = edge_midpoint(Sub(shape, "edge", e))
            n0, n1 = (np.asarray(b.face_normal_near(f, tuple(p)), float) for f in fs)
            out.append("tangent" if float(np.arccos(np.clip(n0 @ n1, -1.0, 1.0))) < ang_tol else "sharp")
        else:
            out.append("sharp")                         # a seam, or an edge on no face
    return out


def export_step_named(items, path, assembly_name="Assembly"):
    """STEP export as a real assembly: one product per distinct part, placed once per instance, keeping
    names and colours. items: [(local shape, 4x4 transform, instance name, (r, g, b) or None)]."""
    protos, parts, instances = [], [], []
    try:
        for shape, M, name, color in items:
            body = _body(shape)
            k = next((i for i, x in enumerate(protos) if same(x, body)), None)
            if k is None:
                k = len(protos)
                protos.append(body)
                base = str(name).rsplit(" <", 1)[0] if name else "Part"
                parts.append((body.b, base, None if color is None else tuple(map(float, color[:3]))))
            M = np.asarray(M, float)
            instances.append((str(name or parts[k][1]), k, M[:3, :3].tolist(), tuple(map(float, M[:3, 3]))))
        text = sr.write_step_assembly(str(assembly_name), parts, instances)
    except (KernelError, sr.SpringrepError):
        export_step([located(s, M) for s, M, _n, _c in items], path)
        return
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def import_step_with_colors(path, progress=None):
    """Read a STEP file keeping part names and colours: [(solid, name or None, (r, g, b) or None,
    {face index: (r, g, b)})]."""
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        got = sr.read_step_parts(data, _feature("import"))
    except sr.SpringrepError as exc:
        raise KernelError(str(exc)) from exc
    out = []
    for b, product, uses, colour, face_colours in got:
        name = product or next((u for u in reversed(uses) if u), None)
        out.append((Body(b), name, colour, dict(face_colours)))
    return out


def offset_face(face, d):
    """A flat face with its outline (holes too) moved outwards by d (inwards if d < 0), corners rounded. None if
    the offset fails; the face as it was if the offset outline won't make a face."""
    try:
        pieces = faces_from_wires(offset_outline(face, d, "arc"))
    except (KernelError, sr.SpringrepError):
        return None
    if not pieces:
        return None
    pieces.sort(key=lambda f: -abs(area_centroid(f)[0]))
    out = pieces[0]
    try:
        for hole in pieces[1:]:
            out = cut(out, hole)
    except (KernelError, sr.SpringrepError):
        return face
    return out


def tangent_at_vertex(edge, vertex) -> np.ndarray:
    """The edge's derivative where it ends at `vertex` (along the edge's own direction)."""
    q = vertex_point(vertex)
    pts, ds = _edge_at(edge, [0.0, 1.0])
    k = 0 if np.linalg.norm(np.asarray(pts[0]) - q) <= np.linalg.norm(np.asarray(pts[1]) - q) else 1
    return np.asarray(ds[k], float)


# ---------------------------------------------------------------------------------------------------- sections
def _slice_body(shape):
    """The springrep arena to slice for a shape: a solid's own, or a sheet of just the faces given."""
    if isinstance(shape, Body):
        return shape.b
    if isinstance(shape, Sub) and shape.kind == "face":
        return sr.sheet_from_faces(shape.body.b, [shape.i])
    if isinstance(shape, Group):
        bs = [_slice_body(x) for x in shape.items]
        bs = [b for b in bs if b is not None]
        if not bs:
            return None
        out = bs[0]
        for b in bs[1:]:
            out = out.joined(b)
        return out
    return None


def _uv_piece(pl: Plane, d, pts, name):
    """One piece of a slice as region segments in the plane's (u, v): a line, an arc, or (any other curve) the
    straight pieces of its polyline."""
    uv = np.array([pl.to_local(q) for q in pts], float)
    if len(uv) < 2:
        return []
    if d["kind"] == "line":
        a, b = tuple(uv[0]), tuple(uv[-1])
        return [("line", a, b, name)] if math.dist(a, b) > 1e-9 else []
    if d["kind"] == "circle" and abs(abs(np.asarray(d["z"], float) @ pl.normal) - 1) < 1e-9 and len(uv) >= 3:
        c = np.array(pl.to_local(d["origin"]), float)
        r = float(d["radius"])
        a0 = math.atan2(*(uv[0] - c)[::-1])
        q = uv[max(1, len(uv) // 4)] - c                    # a point a little way on says which way it turns
        r0 = uv[0] - c
        turn = 1.0 if float(r0[0] * q[1] - r0[1] * q[0]) > 0 else -1.0
        a1 = math.atan2(*(uv[-1] - c)[::-1])
        sweep = (a1 - a0) % math.tau if turn > 0 else -((a0 - a1) % math.tau)
        if abs(sweep) < 1e-9:
            sweep = turn * math.tau                         # a whole circle
        return [("arc", tuple(c), r, a0, sweep, name)]
    return [("line", tuple(a), tuple(b), name) for a, b in zip(uv[:-1], uv[1:]) if math.dist(a, b) > 1e-9]


def _plane_slice_edges(shape, origin, normal, plane: Plane | None = None):
    """Where the plane cuts the shape, as edges lying in that plane."""
    b = _slice_body(shape)
    if b is None:
        return []
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    pl = plane or Plane(np.asarray(origin, float), any_perpendicular(n), n)
    loops = []
    for _closed, pieces in b.slice(tuple(map(float, pl.origin)), tuple(map(float, n))):
        loop = [s for k, (d, pts) in enumerate(pieces) for s in _uv_piece(pl, d, pts, f"section{len(loops)}_{k}")]
        if loop:
            loops.append(loop)
    holder = _Loops(pl, loops)
    return [SketchEdge(holder, i, k) for i, loop in enumerate(loops) for k in range(len(loop))]


def plane_section(shape, plane: "Plane") -> list:
    """The edges where `shape` (a face, a part …) crosses the plane."""
    try:
        return _plane_slice_edges(shape, plane.origin, plane.normal, plane)
    except (KernelError, sr.SpringrepError):
        return []


def section_with_plane(shape, p, n):
    """Where the shape crosses the plane through p with normal n, as a shape of edges; None if that fails."""
    try:
        return Group(_plane_slice_edges(shape, p, n))
    except (KernelError, sr.SpringrepError):
        return None


@_k
def section_cut(shape, p0, n):
    """The model with everything in front of the cutting plane removed (the side `n` points to), for a section
    view. Each solid is cut on its own, so a multi-part model stays separate parts."""
    keep = []
    for sol in solids(shape) or [shape]:
        _front, back = sr.split(_body(sol).b, tuple(map(float, p0)), tuple(map(float, n)))
        if back.solid_ids():
            keep.append(Body(back))
    return compound(keep)


# ---------------------------------------------------------------------------------------------------- drawings
def _hlr_curves_2d(polys, right, upv, circles, tol):
    """2D curves of hidden-line polylines: lines where they are straight, the model's own circles where they run
    round one seen square on (exact centre and radius), else polylines."""
    out = []
    for poly in polys:
        P = np.asarray(poly, float)
        if len(P) < 2:
            continue
        xy = np.column_stack([P @ right, P @ upv])
        ctr = xy.mean(axis=0)
        if len(xy) == 2 or float(np.ptp(xy, axis=0).max()) < 1e-12:
            off = 0.0
            d = xy[-1] - xy[0]
            d = d / (np.linalg.norm(d) or 1.0)
        else:
            _u, _s, vt = np.linalg.svd(xy - ctr)
            d = vt[0]
            off = float(np.max(np.abs((xy - ctr) @ np.array([-d[1], d[0]]))))
        if off < tol:
            t = (xy - ctr) @ d
            a, b = ctr + d * t.min(), ctr + d * t.max()
            if np.linalg.norm(b - a) > 1e-9:
                if np.linalg.norm(a - xy[0]) > np.linalg.norm(b - xy[0]):
                    a, b = b, a
                out.append(("line", (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))
            continue
        hit = next(((c, r) for c, r in circles if np.abs(np.linalg.norm(xy - c, axis=1) - r).max() < tol), None)
        if hit is not None:
            c, r = hit
            ang = np.unwrap(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))
            a0, a1 = float(ang[0]), float(ang[-1])
            if np.linalg.norm(xy[0] - xy[-1]) < tol:            # a whole circle
                a1 = a0 + math.tau
            elif a1 < a0:                                       # runs clockwise on the paper: the other way round
                a0, a1 = a1, a0
            out.append(("circle", (float(c[0]), float(c[1])), float(r), a0, a1))
            continue
        out.append(("poly", [(float(x), float(y)) for x, y in xy]))
    return out


def _drop_doubled(curves, tol):
    """Curves of a view that another of them already draws: an edge seen end-on lying along the outline, or one
    exactly behind another (the bottom rim of a plate seen from above). Each line is left out if a longer one on
    the same line covers it; circles drawn twice are drawn once."""
    from .common import _line_param
    lines = sorted((c for c in curves if c[0] == "line"), key=lambda c: -math.dist(c[1], c[2]))
    kept_by_line: dict = {}
    out = []
    q = max(tol * 10, 1e-9)
    for c in lines:
        lp = _line_param(c[1], c[2])
        if lp is None:
            continue
        key = (round(lp[0] / 1e-6), round(lp[1] / q))
        near = [iv for dk in (-1, 0, 1) for dl in (-1, 0, 1) for iv in kept_by_line.get((key[0] + dk, key[1] + dl), ())]
        if any(a <= lp[2] + tol and lp[3] <= b + tol for a, b in near):
            continue
        kept_by_line.setdefault(key, []).append((lp[2], lp[3]))
        out.append(c)
    seen = set()
    for c in curves:
        if c[0] == "line":
            continue
        if c[0] == "circle":
            k = (round(c[1][0] / q), round(c[1][1] / q), round(c[2] / q), round(c[3], 6), round(c[4], 6))
            if k in seen:
                continue
            seen.add(k)
        out.append(c)
    return out


@_k
def hlr_project(shape, d, up, defl=None, fast=False):
    """Hidden-line views for 2D drawings: {"visible", "hidden", "tangent"}, lists of ("line", p0, p1) /
    ("circle", centre, r, a0, a1) / ("poly", points) in the view's 2D coordinates. springrep's drawing is exact
    either way, so `fast` makes no difference; it draws no tangent edges."""
    right, upv, dv = view_axes(d, up)
    hit = _HLR_CACHE.get(hlr_key(shape, d, up))
    if hit is not None and hit[0] is shape:
        return hit[1]
    body = compound(solids(shape) or [shape]) if not isinstance(shape, Body) else shape
    lo, hi = bbox(body)
    size = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) or 1.0
    if not defl:                                             # fine enough for the smallest round edge
        rs = [c["radius"] for c in map(body.b.edge_curve, body.b.edge_ids()) if c["kind"] == "circle"]
        defl = max(min([size * 2e-4] + [r * 0.01 for r in rs]), size * 2e-6, 1e-4)
    vis, hid = body.b.hidden_lines(tuple(map(float, -np.asarray(dv, float))), defl)
    circles = []
    for e in body.b.edge_ids():
        c = body.b.edge_curve(e)
        if c["kind"] == "circle" and abs(abs(np.asarray(c["z"], float) @ dv) - 1) < 1e-9:
            o = np.asarray(c["origin"], float)
            circles.append((np.array([o @ right, o @ upv]), float(c["radius"])))
    tol = max(size * 1e-6, 1e-6)
    v2 = _hlr_curves_2d(vis, right, upv, circles, tol)
    h2 = _hlr_curves_2d(hid, right, upv, circles, tol)
    v2 = _drop_doubled(v2, size * 1e-6 + 1e-6)
    res = {"visible": v2, "hidden": _drop_covered(_drop_doubled(h2, size * 1e-6 + 1e-6), v2, size * 1e-6 + 1e-6),
           "tangent": []}
    hlr_store(shape, d, up, res)
    hlr_store(shape, d, up, res, True)
    return res


def hlr_is_quick(shape):
    """springrep's hidden-line drawing is exact and quick enough to do straight away."""
    return True


def section_faces(cut_shape, p0, n, tol=1e-6):
    """The cut faces of a section (those lying in the cutting plane), grouped by solid: [[faces of solid 0], …]."""
    p0, n = np.asarray(p0, float), np.asarray(n, float) / np.linalg.norm(n)
    out = []
    for sol in solids(cut_shape):
        fs = []
        for f in faces(sol):
            pl = planar_face_plane(f)
            if pl is not None and abs(abs(float(pl.normal @ n)) - 1) < 1e-7 and \
                    abs(float((np.asarray(pl.origin) - p0) @ n)) < tol * 100 + 1e-7:
                fs.append(f)
        out.append(fs)
    return out


def hatch_segments(face, origin, along, across, spacing):
    """Hatch lines filling a flat face: straight lines running `along`, `spacing` apart in the `across`
    direction, clipped to the face (holes stay empty). [(P, Q)] in 3D."""
    along = np.asarray(along, float) / np.linalg.norm(along)
    across = np.asarray(across, float) / np.linalg.norm(across)
    o = np.asarray(origin, float)
    segs = []                                               # the face's boundary as 2D chords in (along, across)
    for e in edges(face):
        P = np.asarray(discretize_edge(e), float)
        if len(P) >= 2:
            ab = np.column_stack([(P - o) @ along, (P - o) @ across])
            segs.extend(zip(ab[:-1], ab[1:]))
    if not segs or spacing <= 0:
        return []
    A = np.array([s[0] for s in segs]); B = np.array([s[1] for s in segs])
    bmin, bmax = min(A[:, 1].min(), B[:, 1].min()), max(A[:, 1].max(), B[:, 1].max())
    if (bmax - bmin) / spacing > 4000:
        return []
    out = []
    for k in range(math.floor(bmin / spacing), math.ceil(bmax / spacing) + 1):
        y = k * spacing
        lo, hi = np.minimum(A[:, 1], B[:, 1]), np.maximum(A[:, 1], B[:, 1])
        m = (lo <= y) & (y < hi)                            # half-open, so a vertex on the line counts once
        if not m.any():
            continue
        t = (y - A[m, 1]) / (B[m, 1] - A[m, 1])
        xs = np.sort(A[m, 0] + t * (B[m, 0] - A[m, 0]))
        for x0, x1 in zip(xs[0::2], xs[1::2]):
            if x1 - x0 > 1e-9:
                out.append((o + x0 * along + y * across, o + x1 * along + y * across))
    return out


# ---------------------------------------------------------------------------------------------------- splitting
def interior_point_solid(sol) -> np.ndarray:
    """A point inside a solid (its centre of mass if that is inside, else the middle of a face nudged in)."""
    c = mass_props(sol)["centroid"]
    if point_in_solid(sol, c):
        return np.asarray(c, float)
    lo, hi = bbox(sol)
    eps = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) * 1e-4 + 1e-6
    for f in faces(sol):
        try:
            q, n = surface_point_normal(f)
        except KernelError:
            continue
        t = np.asarray(q, float) - eps * np.asarray(n, float)
        if point_in_solid(sol, t):
            return t
    return np.asarray(c, float)


def _solid_of_surface(face, size, offset=0.0, start_point=None):
    """The solid a curved face's whole surface bounds, about `size` long (a cylinder or a cone along its axis, a
    sphere), its radius moved `offset` towards `start_point`; None for any other surface."""
    b = face.body.b
    g = b.face_surface(face.i)
    kind = g["kind"]
    o, z = np.asarray(g["origin"], float), np.asarray(g["z"], float)
    r = float(g.get("radius", 0.0))
    if offset and start_point is not None and kind in ("cylinder", "sphere"):
        q = np.asarray(start_point, float) - o
        inside = (np.linalg.norm(q - (q @ z) * z) if kind == "cylinder" else np.linalg.norm(q)) < r
        r = r - offset if inside else r + offset
    if r <= 1e-9:
        return None
    if kind == "cylinder":
        return Extended(cylinder(o - z * size, z, r, 2 * size))
    if kind == "sphere":
        return Extended(sphere(r, o))
    return None


def extended_face(face, size):
    """The whole surface a face lies on, big enough (about `size`) to cut right through a part: a plane as a big
    square, a cylinder all the way round and long, a sphere complete. Other surfaces are used as they are."""
    fl = _flat(face) if not isinstance(face, Sub) else None
    if fl is not None:
        return plane_face(fl.plane, fl.plane.origin, size)
    if not (isinstance(face, Sub) and face.kind == "face"):
        return face
    pl = planar_face_plane(face)
    if pl is not None:
        return plane_face(pl, area_centroid(face)[1], size)
    return _solid_of_surface(face, size) or face


def termination_face(face, offset=0.0, start_point=None, size=1e4):
    """A face to stop an extrude at: the whole (extended) surface of `face`, moved `offset` towards
    `start_point` (a positive offset stops short of the face). Planes become a big square."""
    pl = planar_face_plane(face)
    if pl is not None:
        return termination_plane(pl, offset, start_point, size)
    if isinstance(face, Sub) and face.kind == "face":
        lo, hi = bbox(face.body)
        ext = _solid_of_surface(face, float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) * 4 + 10,
                                offset, start_point)
        if ext is not None:
            return ext
    raise KernelError("springrep backend: stopping at that kind of curved face isn't supported yet")


def _seg_as_split(sg):
    """A segment tuple as an open sketch segment of the region finder."""
    name = _seg_name(sg[-1])
    if sg[0] == "line":
        return _Seg("line", (tuple(sg[1]), tuple(sg[2])), tuple(sg[1]), tuple(sg[2]), name)
    if sg[0] == "nurbs":
        return _nurbs_seg(_seg_nurbs(sg), name)
    a, b = _seg_ends(sg)
    return _Seg("arc", (tuple(sg[1]), sg[2], sg[3], sg[4]), tuple(a), tuple(b), name)


def _covers(face, pieces, plane) -> bool:
    """Whether a flat face takes in every cut face the pieces have on its plane."""
    for f in (f for fs in section_faces(compound(pieces), plane.origin, plane.normal) for f in fs):
        left = _region_op(f, face, "cut")
        rest = [] if left is None else left.items if isinstance(left, Group) else [left]
        if sum(abs(area_centroid(x)[0]) for x in rest) > 1e-6 * max(1.0, abs(area_centroid(_flat(f))[0])):
            return False
    return True


def _sheet_split(sheet: Body, plane: Plane):
    """A sheet swept from sketch curves (Body.made) cut by a plane: the curves split where the plane crosses
    them and each run swept again. The plane must take in the sweep's direction."""
    pl, segs, v, flip = sheet.made
    v = np.asarray(v, float)
    m = np.asarray(plane.normal, float)
    if abs(float(m @ v)) > 1e-9 * float(np.linalg.norm(v)):
        raise KernelError("springrep backend: splitting a surface across its sweep isn't supported yet")
    x, y = np.asarray(pl.xdir, float), np.asarray(pl.ydir, float)
    g = np.array([m @ x, m @ y])                          # the cut in (u, v): g·uv = c
    c = float(m @ (np.asarray(plane.origin, float) - np.asarray(pl.origin, float)))
    if np.linalg.norm(g) < 1e-12:
        return [sheet]
    run = [_seg_as_split(sg) for sg in segs]
    pts = np.vstack([_loop_polygon([sg]) for sg in segs])
    big = 4 * float(np.abs(pts).max()) + 10.0
    foot = g * c / float(g @ g)
    along = np.array([-g[1], g[0]]) / np.linalg.norm(g)
    a, b = tuple(foot - big * along), tuple(foot + big * along)
    cutter = _Seg("line", (a, b), a, b, "\x00cut")
    tol = 1e-7 * max(1.0, big)
    _c, pieces = _split_at_meetings([], run + [cutter], tol)
    pieces = [q for q in pieces if q.name != "\x00cut"]
    groups, side_of = [], None
    for q in pieces:
        mid = np.asarray(_seg_at(q, 0.5))
        side = float(g @ mid) > c
        if not groups or side != side_of:
            groups.append([])
            side_of = side
        groups[-1].append(q.tuple())
    if len(groups) < 2:
        return [sheet]
    h = float(v @ np.asarray(pl.normal, float))
    out = []
    for grp in groups:
        sh = _swept_run(grp, lambda run_: sr.sheet_extrude(run_, _plane_frame(pl, min(0.0, h)), abs(h), _feature("split")))
        out.append(Body(_sheared(sr.sheet_flipped(sh) if flip else sh, pl, v), made=(pl, grp, v, flip)))
    return out


def _sheet_side(piece: Body, made):
    """The solid on one side of a sheet swept from open sketch curves (Body.made): the curves, their ends carried
    on straight out past the piece, closed round a big square, swept as the sheet was."""
    pl, segs, v, _flip = made
    v = np.asarray(v, float)
    n = np.asarray(pl.normal, float)
    h = float(v @ n)
    (s0, _), (_, e0) = _seg_ends(segs[0]), _seg_ends(segs[-1])
    t0 = _seg_points(segs[0], np.array([0.0]))[1][0]
    t1 = _seg_points(segs[-1], np.array([1.0]))[1][0]
    pts = np.vstack([_loop_polygon([x]) for x in segs] + [s0[None], e0[None]])
    lo, hi = bbox(piece)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    uv = np.array([pl.to_local(q)[:2] for q in corners])
    c = pts.mean(0)
    R = 1.5 * max(float(np.abs(pts - c).max()), float(np.abs(uv - c).max())) + 1.0

    def out_to_square(p, d):
        d = d / np.linalg.norm(d)
        ts = [((c[k] + sgn * R) - p[k]) / d[k] for k in (0, 1) for sgn in (-1, 1) if abs(d[k]) > 1e-12]
        t = min(t for t in ts if t > 0)
        return p + t * d

    def perim(q):
        x, y = (q - c) / R
        if abs(y + 1) < 1e-9:
            return (x + 1) / 2
        if abs(x - 1) < 1e-9:
            return 1 + (y + 1) / 2
        if abs(y - 1) < 1e-9:
            return 2 + (1 - x) / 2
        return 3 + (1 - y) / 2
    S, E = out_to_square(s0, -t0), out_to_square(e0, t1)
    loop = []
    if np.linalg.norm(S - s0) > 1e-9:
        loop.append(("line", tuple(S), tuple(s0), "x0"))
    loop += [(*x[:-1], _seg_name(x[-1])) for x in segs]
    if np.linalg.norm(E - e0) > 1e-9:
        loop.append(("line", tuple(e0), tuple(E), "x1"))
    pe, ps = perim(E), perim(S)
    if ps <= pe:
        ps += 4
    q = E
    cs = [c + R * np.array(k) for k in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    for k in range(int(math.floor(pe)) + 1, int(math.ceil(ps))):
        nxt = cs[(k - 1) % 4]
        loop.append(("line", tuple(q), tuple(nxt), f"b{k}"))
        q = nxt
    loop.append(("line", tuple(q), tuple(S), "b"))
    loop = [(x[0], *[tuple(map(float, y)) if isinstance(y, np.ndarray) else y for y in x[1:]]) for x in loop]
    loop = _ccw(loop)
    reg = FreeRegion([loop]) if _has_free(loop) else sr.Region([loop])
    parts = [sr.extrude(prof, _plane_frame(pl, min(0.0, h)), abs(h), "split") for prof in reg.profiles()]
    return Body(_sheared(parts[0] if len(parts) == 1 else sr.union_all(parts), pl, v))


def _split_once(piece: Body, tool, sheet_planes=False, whole=False):
    """The solids one cutting tool divides a solid into (the solid itself if the tool misses it). sheet_planes: a
    surface of flat faces cuts along each face's whole plane. whole: a picked face cuts along its whole plane too
    (otherwise it has to cover every cut it makes)."""
    if sheet_planes and isinstance(tool, Body) and _is_sheet(tool.b):
        fs = faces(tool)
        if fs and all(planar_face_plane(f) is not None for f in fs):
            out = [piece]
            for f in fs:
                out = [q for pc in out for q in _split_once(pc, f, whole=True)]
            return out
    fl = _flat(tool) if not isinstance(tool, (Body, Extended)) else None
    if fl is not None:
        a, b = sr.split(piece.b, tuple(map(float, fl.plane.origin)), tuple(map(float, fl.plane.normal)))
        out = [Body(x) for x in (a, b) if x.solid_ids()]
        if len(out) > 1 and not whole and isinstance(tool, Sub) and not _covers(tool, out, fl.plane):
            return [piece]                    # a face that ends inside the part (trimmed to it) doesn't cut it
    elif isinstance(tool, Extended) or (isinstance(tool, Body) and (not _is_sheet(tool.b) or tool.made)):
        t = tool.body if isinstance(tool, Extended) else _sheet_side(piece, tool.made) if tool.made else tool
        out = [x for r in (common(piece, t), cut(piece, t)) for x in solids(r)]
    elif isinstance(tool, Group):
        out = [piece]
        for x in tool.items:
            out = [q for pc in out for q in _split_once(pc, x, sheet_planes)]
    else:
        raise KernelError("springrep backend: splitting with a curved face or a surface of that kind isn't "
                          "supported yet")
    return [x for sol in out for x in solids(sol)] or [piece]


@_k
def split_with(shape, tools):
    """The solids a shape is cut into by any number of cutting surfaces: flat ones (taken as their whole plane),
    a curved face's whole surface (extended_face) or a solid."""
    if not solids(shape):
        if isinstance(shape, Body) and shape.made is not None:
            pieces = [shape]
            for t in tools:
                fl = _flat(t) if not isinstance(t, (Body, Extended)) else None
                if fl is None:
                    raise KernelError("springrep backend: splitting surfaces with anything but planes isn't "
                                      "supported yet")
                pieces = [q for pc in pieces for q in _sheet_split(pc, fl.plane)]
            return pieces
        raise KernelError("springrep backend: splitting surfaces isn't supported yet")
    pieces = list(solids(shape))
    for t in tools:
        pieces = [q for pc in pieces for q in _split_once(pc, t)]
    return pieces


def split_by_plane(shape, plane: Plane):
    pieces = split_with(shape, [plane_face(plane, plane.origin, 1.0)])
    if len(pieces) < 2:
        raise KernelError("The plane doesn't cut through the part")
    return pieces


def piece_side(piece, tool) -> float:
    """Which side of a cutting surface a piece cut off by it lies on (+ = the side the surface's normal points
    to): a face of the piece lying on the surface settles it, else a point inside the piece is tested."""
    lo, hi = bbox(piece)
    tol = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) * 1e-6 + 1e-7
    for f in faces(piece):
        try:
            q, n = surface_point_normal(f)
        except KernelError:
            continue
        got = tool_normal_at(q, tool)
        if got is None or got[0] > tol:
            continue
        dot = float(np.asarray(n, float) @ got[2])
        if abs(dot) > 0.5:
            return -dot
    if not solids(piece):
        return side_of(surface_point_normal(faces(piece)[0])[0], tool)
    return side_of(interior_point_solid(piece), tool)


# ---------------------------------------------------------------------------------------------------- editing solids
@_k
def offset_solid(shape, distance, face_list=None):
    """A solid grown (distance > 0) or shrunk by `distance` all round, its edges rounded as a true offset — or, with
    face_list, just those faces moved out (or in) by it."""
    d = float(distance)
    if abs(d) < 1e-12:
        return shape
    body = _body(shape)
    if face_list:
        out = Body(sr.offset_faces(body.b, [(f.i, d) for f in face_list if isinstance(f, Sub) and f.body is body]))
    else:
        out = Body(sr.offset(body.b, d, _feature("offset")))
    if not out.b.solid_ids() or volume(out) <= 1e-9:
        raise KernelError("Couldn't offset the tools by this much — try a smaller offset")
    return out


@_k
def delete_faces(shape, faces_, mode="heal"):
    """Remove faces from a body: heal = the faces round them grow to close the gap (removes fillets, chamfers,
    bosses, holes), open = leave the opening (a surface), cap = close each opening with a flat face."""
    faces_ = list(faces_)
    if not faces_:
        raise KernelError("Select faces to delete")
    body = _body(shape)
    ids = [f.i for f in faces_ if isinstance(f, Sub) and f.body is body]
    if mode == "heal":
        try:
            out = Body(sr.delete_faces(body.b, ids))
        except sr.SpringrepError as exc:
            raise KernelError("Couldn't heal over those faces — select the whole fillet / chamfer / hole, "
                              "or try Cap") from exc
        if not out.b.solid_ids():
            raise KernelError("Couldn't heal over those faces — select the whole fillet / chamfer / hole, "
                              "or try Cap")
        return out
    if mode == "open":
        keep = [i for i in body.b.face_ids() if i not in set(ids)]
        if not keep:
            raise KernelError("Those faces can't be deleted from this part")
        return Body(sr.sheet_from_faces(body.b, keep))
    if mode == "cap":
        b = body.b
        gone = set(ids)
        keep = [i for i in b.face_ids() if i not in gone]
        if not keep:
            raise KernelError("Those faces can't be deleted from this part")
        rim = [e for e in b.edge_ids() if sum(1 for f in b.edge_faces(e) if f not in gone) == 1]
        loops = _edge_loops(b, rim)
        if not loops:
            raise KernelError("The faces leave no opening to cap")
        caps = [[[("edge", b, e, rev) for e, rev in lp]] for lp in loops]
        try:
            out = Body(sr.sew_solid([(b, f) for f in keep], caps, 1e-6, _feature("cap")))
        except sr.SpringrepError as exc:
            raise KernelError("Can't cap that opening with a flat face — try Heal") from exc
        if len(out.b.solid_ids()) != 1:
            raise KernelError("Couldn't close the part after capping — try Heal or Leave open")
        return out
    raise KernelError("Unknown delete-face mode")


def _edge_loops(b, es):
    """Edges joined head to tail into closed loops [[(edge, reversed)]]; edges that close nothing are left out."""
    left = list(es)
    out = []
    while left:
        e0 = left.pop(0)
        v0, v1 = b.edge_vertices(e0)
        lp, start, cur = [(e0, False)], v0, v1
        while cur != start:
            nxt = next((e for e in left if cur in b.edge_vertices(e)), None)
            if nxt is None:
                break
            left.remove(nxt)
            a, z = b.edge_vertices(nxt)
            lp.append((nxt, a != cur))
            cur = z if a == cur else a
        if cur == start:
            out.append(lp)
    return out


@_k
def enclosed_volumes(shapes):
    """The volumes closed off between solids and flat surfaces (taken as their whole plane) that meet or cross:
    a box round everything is cut apart along each of them, and the cells that don't reach its sides are kept.
    None if that fails."""
    lo, hi = bbox(compound([x for s in shapes for x in ([s] if not isinstance(s, Group) else s.items)]))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pad = 0.1 * float(np.linalg.norm(hi - lo)) + 1.0
    blo, bhi = lo - pad, hi + pad
    cells = [box_between(blo, bhi)]
    for s in shapes:
        cells = [q for c in cells for q in _split_once(c, s, sheet_planes=True)]
    tol = 1e-6 * float(np.linalg.norm(bhi - blo))
    out = []
    for c in cells:
        a, b = bbox(c)
        if np.all(np.asarray(a) > blo + tol) and np.all(np.asarray(b) < bhi - tol):
            out.append(c)
    return compound(out) if out else None


# ---------------------------------------------------------------------------------------------------- threads
_ROD_CACHE: dict = {}


def _thread_frame(origin, axis) -> np.ndarray:
    """4x4 transform from the local Z-up thread frame to world (origin, axis)."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = _x_for(z)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, np.asarray(origin, float)
    return M


def _threaded_rod(rmin, rmaj, pitch, a, b, left=False, angle=60.0, starts=1):
    """A threaded rod about +Z from z=a to z=b (core at rmin, crests at rmaj), with ISO proportions (crest flat
    P/8) and this included flank angle; `starts` teeth one pitch apart, each with a lead of starts × pitch. Each
    tooth is a trapezoid in a plane through the axis screwed round it, its base a little inside the core.
    Identical rods are built once."""
    key = tuple(round(float(x), 9) for x in (rmin, rmaj, pitch, a, b, angle)) + (bool(left), int(starts))
    hit = _ROD_CACHE.get(key)
    if hit is not None:
        return hit
    P, n = float(pitch), int(starts)
    if n < 1:
        raise KernelError("A thread needs at least one start")
    if rmaj - rmin < 1e-3:
        raise KernelError("Thread is too shallow")
    if b - a <= 1e-6:
        raise KernelError("Thread length must be positive")
    lead = n * P
    eps = 0.05 * P
    w_in = 0.75 * P + 2 * eps * math.tan(math.radians(float(angle) / 2))
    w_out = 0.125 * P
    start = a - 2 * lead
    turns = int(math.ceil((b + 2 * lead - start) / lead))
    r_in = rmin - eps
    frame = _frame((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))   # the xz plane: (u, v) = (r, z)
    rod = cylinder((0, 0, start - 1.5 * lead), (0, 0, 1), rmin, turns * lead + (n - 1) * P + 3 * lead)
    for k in range(n):
        z0 = start + k * P
        pts = [(r_in, z0 - w_in / 2), (rmaj, z0 - w_out / 2), (rmaj, z0 + w_out / 2), (r_in, z0 + w_in / 2)]
        prof = sr.Profile([[("line", pts[i], pts[(i + 1) % 4], f"flank{i}") for i in range(4)]])
        tooth = Body(sr.helix(prof, frame, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), lead / math.tau,
                              -1.0 if left else 1.0, turns * math.tau, _feature("thread")))
        rod = fuse(rod, tooth)
    rod = common(rod, cylinder((0, 0, a), (0, 0, 1), rmaj + 0.1 * P, b - a))
    if len(_ROD_CACHE) > 64:
        _ROD_CACHE.pop(next(iter(_ROD_CACHE)))
    _ROD_CACHE[key] = rod
    return rod


@_k
def threaded_plugs(origin, axis, major, pitch, z0, z1, core_r=None, extend=(True, True), left=False, clearance=0.0,
                   angle=60.0, starts=1):
    """Solids that, cut from a part, leave an internal (tapped) thread along `axis` between distances z0 and z1
    from `origin` (see the OpenCascade backend for the arguments)."""
    P = float(pitch)
    rmaj = major / 2 + clearance
    rmin = max(rmaj - thread_depth(P, angle), core_r or 0.0)
    run = 2 * P * max(1, int(starts))
    a = z0 - (run if extend[0] else 0.0)
    b = z1 + (run if extend[1] else 0.0)
    return [located(_threaded_rod(rmin, rmaj, P, a, b, left, angle, starts), _thread_frame(origin, axis))]


@_k
def cut_internal_thread(shape, origin, axis, major, pitch, z0, z1, **kw):
    """Tap a thread into `shape`: cut the threaded plug out of it."""
    n0 = len(faces(shape))
    for plug in threaded_plugs(origin, axis, major, pitch, z0, z1, **kw):
        shape = cut(shape, plug)
    if len(faces(shape)) <= n0:
        raise KernelError("The thread didn't cut into any material here")
    return shape


def cut_internal_threads(shape, jobs):
    """Tap several threads: jobs are cut_internal_thread argument tuples (origin, axis, major, pitch, z0, z1, kw)."""
    for origin, axis, major, pitch, z0, z1, kw in jobs:
        shape = cut_internal_thread(shape, origin, axis, major, pitch, z0, z1, **kw)
    return shape


@_k
def external_thread(shape, origin, axis, shaft_r, pitch, z0, z1, left=False, clearance=0.0, angle=60.0, starts=1):
    """Thread a round shaft: the plain section between z0 and z1 is replaced by a threaded rod whose crests sit
    on the shaft's surface (less any clearance)."""
    P = float(pitch)
    rmaj = shaft_r - clearance
    M = _thread_frame(origin, axis)
    sleeve = located(cylinder((0, 0, z0), (0, 0, 1), shaft_r + 0.1 * P, z1 - z0), M)
    n0 = len(faces(shape))
    rod = located(_threaded_rod(rmaj - thread_depth(P, angle), rmaj, P, z0, z1, left, angle, starts), M)
    lo, hi = bbox(shape)
    slo, shi = bbox(sleeve)
    if np.all(np.asarray(lo) >= np.asarray(slo) - 1e-6) and np.all(np.asarray(hi) <= np.asarray(shi) + 1e-6):
        return rod                          # the whole length of a plain rod: the threaded rod is all there is
    out = fuse(cut(shape, sleeve), rod)
    if len(faces(out)) <= n0:
        raise KernelError("Couldn't thread this shaft")
    return out


@_k
def lead_in_tool(origin, axis, rmin, rmaj, z_end, outward, internal, pitch):
    """A ring that, cut from a thread's open end, leaves a 45° lead-in chamfer (see the OpenCascade backend)."""
    s = 1.0 if outward > 0 else -1.0
    ext = 0.2 * float(pitch)
    if internal:
        lo = rmin - 0.05 * pitch
        pts = [(rmaj, z_end), (rmaj + ext, z_end + s * ext), (lo, z_end + s * ext), (lo, z_end - s * (rmaj - lo))]
    else:
        hi = rmaj + 0.1 * pitch
        pts = [(rmin, z_end), (rmin, z_end + s * ext), (hi, z_end + s * ext), (hi, z_end - s * (hi - rmin))]
    area2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    if area2 < 0:
        pts = pts[::-1]
    prof = sr.Profile([[("line", pts[i], pts[(i + 1) % 4], f"lead{i}") for i in range(4)]])
    frame = _frame((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    ring = Body(sr.revolve(prof, frame, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.tau, _feature("leadin")))
    return located(ring, _thread_frame(origin, axis))


def heal(shape):
    """The shape as it is: springrep's operations leave nothing to repair (its check refuses what isn't valid)."""
    return shape


# ---------------------------------------------------------------------------------------------------- rounds and fills
def fillet_frame(shape, edge, t_frac=0.5):
    """At a point along an edge (t_frac of the way): (point, unit tangent, outward normals n1, n2 of its two faces,
    convex?) — or None for an edge without two faces (or where the faces' normals can't be found)."""
    fs = faces_at_edge(shape, edge)
    if len(fs) != 2:
        return None
    (p,), (tan,) = _edge_at(edge, [float(t_frac)])
    p, tan = np.asarray(p, float), np.asarray(tan, float)
    if np.linalg.norm(tan) < 1e-12:
        return None
    b = edge.body.b
    n1, n2 = (np.asarray(b.face_normal_near(f.i, tuple(map(float, p))), float) for f in fs)
    if abs(float(n1 @ n2)) > 1 - 1e-9:
        return None
    lo, hi = bbox(edge.body)
    eps = 1e-4 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) + 1e-7
    bis = (n1 + n2) / np.linalg.norm(n1 + n2)
    convex = point_in_solid(edge.body, p - eps * bis)       # just inside, between the faces: material there
    return p, tan / np.linalg.norm(tan), n1, n2, bool(convex)


def fillet_outline(shape, edge, radius, samples=16, arcs=(0.0, 0.5, 1.0)):
    """Where a round of `radius` on this edge would run, without making it: the two lines where a ball rolled
    along the edge touches its faces, and arcs across the round at a few places ([] when it can't be told)."""
    lines_a, lines_b, cross = [], [], []
    r = float(radius)
    for k in range(samples + 1):
        f = k / samples
        fr = fillet_frame(shape, edge, f)
        if fr is None:
            return []
        p, t, n1, n2, convex = fr
        s = -1.0 if convex else 1.0
        try:
            c = p + np.linalg.solve(np.array([n1, n2, t]), np.array([s * r, s * r, 0.0]))
        except np.linalg.LinAlgError:
            return []
        a, b = c - s * r * n1, c - s * r * n2
        lines_a.append(a)
        lines_b.append(b)
        if any(abs(f - x) < 0.5 / samples for x in arcs):
            u, v = a - c, b - c
            ang = math.acos(max(-1.0, min(1.0, float(np.dot(u, v)) / (r * r))))
            if ang < 1e-9:
                continue
            w = np.cross(np.cross(u, v), u)
            w = w / np.linalg.norm(w) * r
            cross.append(np.array([c + math.cos(ang * i / 12) * u + math.sin(ang * i / 12) * w for i in range(13)]))
    return [np.array(lines_a), np.array(lines_b)] + cross


def _fill_span(e, rev):
    """A loop edge as a span for springrep's fill, run backwards if rev."""
    if isinstance(e, Sub) and e.kind == "edge":
        return ("edge", e.body.b, e.i, bool(rev))
    if isinstance(e, SketchEdge):
        s, pl = e.seg(), e.face.plane
        if s[0] == "line":
            a, b = pl.to_world(*s[1]), pl.to_world(*s[2])
            return ("line", *(map(tuple, (b, a) if rev else (a, b))))
        c, r, a0, sw = s[1], s[2], s[3], s[4]
        a1 = a0 + sw
        return ("arc", tuple(pl.to_world(*c)), tuple(map(float, pl.normal)), tuple(map(float, pl.xdir)), float(r),
                *((a1, a0) if rev else (a0, a1)))
    raise KernelError("springrep backend: can't fill along that kind of edge")


@_k
def fill_face(bounds, continuity="position", points=()):
    """A surface patch over a closed loop of edges: bounds = [(edge, the face it borders or None)]. springrep fills
    a loop meeting its edges only: not tangent to the faces beside them, nor through guide points."""
    uniq = []
    for e, face in bounds:
        if not any(same(e, u) for u, _f in uniq):
            uniq.append((e, face))
    if not uniq:
        raise KernelError("Pick the edges or sketch curves around the area to fill")
    if list(points):
        raise NotSupported("springrep backend: a fill through guide points isn't supported yet")
    if continuity == "tangent" and any(f is not None for _e, f in uniq):
        raise NotSupported("springrep backend: a fill tangent to the faces beside it isn't supported yet")
    es = [e for e, _f in uniq]
    ends = [tuple(np.asarray(q, float) for q in _edge_at(e, [0.0, 1.0])[0]) for e in es]
    lo, hi = bbox(Group(es))
    tol = 1e-6 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) + 1e-7
    order, used = [(0, False)], {0}
    cur = ends[0][1]
    while len(used) < len(es):
        nxt = None
        for k in range(len(es)):
            if k in used:
                continue
            if np.linalg.norm(ends[k][0] - cur) < 100 * tol:
                nxt = (k, False)
            elif np.linalg.norm(ends[k][1] - cur) < 100 * tol:
                nxt = (k, True)
            if nxt:
                break
        if nxt is None:
            raise KernelError("The edges must join up into one closed loop (a gap or a stray edge is in the way)")
        order.append(nxt)
        used.add(nxt[0])
        cur = ends[nxt[0]][0] if nxt[1] else ends[nxt[0]][1]
    if np.linalg.norm(cur - ends[0][0]) > 100 * tol:
        raise KernelError("The edges must join up into one closed loop (a gap or a stray edge is in the way)")
    try:
        sheet = sr.fill([_fill_span(es[k], rev) for k, rev in order], _feature("fill"))
    except sr.SpringrepError as exc:
        raise KernelError("Couldn't fill this loop") from exc
    return Sub(Body(sheet), "face", next(iter(sheet.face_ids())))


# ---------------------------------------------------------------------------------------------------- STL meshes
def import_stl(path, progress=None):
    """Read an STL mesh as parts: each separate closed body becomes a solid (flat areas merged back into single
    faces, curved ones stay faceted), and a body with holes in its mesh comes in as a surface.
    Returns [(shape, name, colour, face colours)], like import_step_with_colors."""
    import os
    from . import meshes as _M, types as _types
    say = progress or (lambda *_: None)
    say("Reading the mesh")
    pts, tris = _M.read_stl(path)
    m = len(tris)
    limit = _types.STL_MAX_TRIANGLES
    if m > limit:
        raise KernelError(f"This mesh has {m:,} triangles — too many to turn into a solid (the limit is "
                          f"{limit:,}). Simplify it first, e.g. Decimate in Blender or MeshLab.")
    tris = _M.clean(pts, tris)
    if not len(tris):
        raise KernelError("The STL file has no triangles with any area")
    tol = 1e-7 * max(1.0, float(np.ptp(pts, axis=0).max()))
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    bodies_ = _M.bodies(pts, tris)
    feat = _feature("import")
    out = []
    for k, bt in enumerate(bodies_):
        say(f"Building body {k + 1} of {len(bodies_)}" if len(bodies_) > 1 else "Building the solid")
        bt = _M.oriented(pts, bt)
        say("Merging flat areas")
        patches = _M.flat_patches(pts, bt)

        def spans(lp):
            return [("line", tuple(map(float, pts[a])), tuple(map(float, pts[b]))) for a, b in zip(lp, lp[1:] + lp[:1])]
        try:
            if _M.closed(bt):
                shape = Body(sr.sew_solid([], [[spans(lp) for lp in loops] for _n, loops in patches], tol, feat))
            else:
                if any(len(loops) > 1 for _n, loops in patches):
                    raise NotSupported("springrep backend: an open mesh with flat areas that have holes isn't "
                                       "supported yet")
                sheets = [sr.fill(spans(loops[0]), feat) for _n, loops in patches]
                shape = Body(sr.sheet_from_faces_of([(s, f) for s in sheets for f in s.face_ids()], tol))
        except sr.SpringrepError as exc:
            raise KernelError(f"Couldn't make a solid of the mesh in {os.path.basename(str(path))}: {exc}") from exc
        name = stem if len(bodies_) == 1 else f"{stem} {k + 1}"
        out.append((shape, name, None, {}))
    return out


# ------------------------------------------------------------------------------------------------- section view
@_k
def section_caps(shape, plane: Plane):
    """Faces where `plane` cuts `shape` (the solid caps shown in a section view).
    Material on the +normal side is removed."""
    lo, hi = bbox(shape)
    n = np.asarray(plane.normal, float)
    c = (lo + hi) / 2
    if abs(float((c - plane.origin) @ n)) > float(np.linalg.norm(hi - lo)) / 2 + 1e-6:
        return []                                             # the plane misses the part entirely
    out = []
    for sol in solids(shape):
        try:
            kept = section_cut(sol, plane.origin, n)
        except KernelError:
            continue                                          # no cap for that one, rather than no view at all
        out += [f for fs in section_faces(kept, plane.origin, n) for f in fs]
    return out


# ------------------------------------------------------------------------------------------- measuring and mates
def _sphere(face):
    s = face.body.b.face_surface(face.i) if isinstance(face, Sub) and face.kind == "face" else {"kind": "plane"}
    if s["kind"] != "sphere":
        raise KernelError("Pick a spherical face")
    return s


def sphere_centre(face) -> np.ndarray:
    """The centre of a spherical face."""
    return np.array(_sphere(face)["origin"], float)


def sphere_radius(face) -> float:
    """The radius of a spherical face."""
    return float(_sphere(face)["radius"])


def tangent_at_middle(edge):
    """(point, tangent) at the middle of an edge's parameter range; the tangent is the curve's derivative, not
    scaled to unit length."""
    return edge_ends(edge)[2]


def length_centroid(shape):
    """(length, centroid) of an edge or a shape's edges."""
    infos = [edge_info(e) for e in edges(shape)]
    lens = np.array([i["len"] for i in infos], float)
    if not infos or lens.sum() <= 0:
        raise KernelError("There are no edges to measure")
    return float(lens.sum()), lens @ np.array([i["c"] for i in infos], float) / lens.sum()


def line_edge(p, d, t0, t1):
    """The straight edge from p + t0·d to p + t1·d (d scaled to unit length)."""
    p, d = np.asarray(p, float), np.asarray(d, float)
    d = d / np.linalg.norm(d)
    return segment_edge(p + t0 * d, p + t1 * d)


def tangents_at_closest(ea, eb):
    """Unit tangents of two edges where they come closest to each other."""
    near = min_distance(ea, eb)
    if near is None:
        raise KernelError("Couldn't find where these edges are closest")
    return [edge_closest(ea, near[1])[1], edge_closest(eb, near[2])[1]]


# -------------------------------------------------------------------------------------------------------- wires
def wire_edges_in_order(wire):
    """A wire's edges in order along it."""
    return [e for e, _forward in _wire_run(wire)]


def straight_line_ends(wire):
    """(start, end) if the wire is one straight line, else None."""
    es = edges(wire)
    return wire_ends(wire) if len(es) == 1 and _is_line(es[0]) else None


def wire_is_closed(wire) -> bool:
    a, b = wire_ends(wire)
    return bool(np.linalg.norm(a - b) < 1e-7)


def edge_key(e, q=1e-5):
    """A position key for an edge (its ends and middle), so the same edge of two separate faces matches."""
    a, b, m = (tuple(round(float(c) / q) for c in p) for p, _d in edge_ends(e))
    return (*sorted((a, b)), m)


def _edge_read(edge):
    """The solid's own edge behind an edge of one of its faces read as a region (_face_as_region)."""
    if isinstance(edge, SketchEdge):
        for body, region in _AS_REGION.values():
            if region is edge.face:
                return Sub(body, "edge", int(_seg_name(edge.seg()[-1])[1:]))
    return edge


def wire_plane(wire, fallback_normal=None):
    """The plane a (flat) wire lies in: (origin, normal). Straight single lines have no plane of their own:
    fallback_normal (the sketch's) is used then."""
    es = edges(wire)
    lo, hi = bbox(wire)
    mid = (lo + hi) / 2
    pts = np.vstack([edge_points(e, 16) for e in es])
    _u, sv, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    size = max(float(sv[0]), 1e-12)
    if len(sv) > 2 and sv[1] > 1e-7 * size and sv[2] < 1e-6 * max(1.0, size):
        if len(es) == 1 and curve_type(es[0]) == "circle":    # a circle has an axis of its own
            return mid, np.asarray(edge_info(_edge_read(es[0]))["axis"], float)
        n = vt[2]                                             # along the axis it points along most, as OpenCascade's
        return mid, n if n[int(np.argmax(np.abs(n)))] > 0 else -n
    if fallback_normal is None:
        raise KernelError("The curves must lie flat (in one plane)")
    return mid, np.asarray(fallback_normal, float)


# ------------------------------------------------------------------------------------------ surfaces swept from curves
def _closings(segs):
    """Ways to close an open run of segments into an outline, as lists of lines from its end to its start that
    don't cross it: straight across, or by a corner off to either side."""
    (a, _), (_, b) = _seg_ends(segs[0]), _seg_ends(segs[-1])
    pts = np.vstack([_loop_polygon([x]) for x in segs] + [b[None]])
    span = float(np.linalg.norm(np.ptp(pts, axis=0)))
    chord = a - b
    across = chord / np.linalg.norm(chord)
    side = np.array([-across[1], across[0]])
    ways = [] if all(x[0] == "line" for x in segs) and np.abs((pts - a) @ side).max() < 1e-7 * span else [[]]
    ways += [[(a + b) / 2 + sgn * far * span * side] for far in (0.5, 1.5) for sgn in (1, -1)]
    curves = [_nurbs_seg(_seg_nurbs(x), "") if x[0] == "nurbs" else
              _Seg(x[0], tuple(x[1:3]) if x[0] == "line" else tuple(x[1:5]), *map(tuple, _seg_ends(x)), "")
              for x in segs]
    for corners in ways:
        stops = [b, *corners, a]
        lines = [("line", tuple(map(float, p)), tuple(map(float, q)), f"closing{i}")
                 for i, (p, q) in enumerate(zip(stops, stops[1:]))]
        hits = [np.asarray(_seg_at(ln, t)) for x in lines for ln in [_Seg("line", (x[1], x[2]), x[1], x[2], "")]
                for c in curves for t, u in _meetings(ln, c, 1e-7 * span)
                if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9]
        if all(min(np.linalg.norm(h - a), np.linalg.norm(h - b)) < 1e-6 * span for h in hits):
            yield lines


def _curve_swept(wire, path_wire, control):
    """The surface a curve makes swept along a path: the solid of an outline it is part of, swept the same way,
    and of that only the faces the curve itself made."""
    fr = _flat_run(wire)
    if fr is None:
        raise NotSupported("springrep backend: only sketch curves can be swept into surfaces yet")
    pl, segs = fr
    segs = [(*x[:-1], f"curve{i}") for i, x in enumerate(segs)]
    a, b = _seg_ends(segs[0])[0], _seg_ends(segs[-1])[1]
    closed = np.linalg.norm(a - b) < 1e-7 * max(1.0, float(np.abs(a).max()))
    failed = None
    for more in [[]] if closed else _closings(segs):
        try:
            outline = _ccw(segs + more)
            solid = _body(sweep([SketchFace(pl, sr.Region([outline]))], path_wire, control))
            mine = [f for f in solid.b.face_ids()
                    if any(part.startswith("curve") for n in solid.b.face_names(f) for part in n.split("."))]
            sheet = sr.sheet_from_faces(solid.b, mine)
            break
        except NotSupported:
            raise
        except (KernelError, sr.SpringrepError) as e:
            failed = failed or e
    else:
        raise KernelError(f"Couldn't sweep that curve along the path ({failed})")
    e, forward = _wire_run(path_wire)[0]
    way = _edge_at(e, [0.0])[1][0] if forward else -_edge_at(e, [1.0])[1][0]
    return Body(_faced(sheet, pl, segs, lambda _q: -way))      # (as OpenCascade's: the curve crossed with the path)


@_k
def sweep_curves(wires, path_wire, control=None):
    """Surfaces made by sweeping curves (wires) along a path."""
    if not wires:
        raise KernelError("Select a profile to sweep")
    return combine([_curve_swept(w, path_wire, control) for w in wires])
