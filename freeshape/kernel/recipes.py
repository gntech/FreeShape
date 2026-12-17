"""Recipes built only from the kernel interface, for what a backend's own operation won't do, so every backend
shares them: each function takes the backend module `k` first.

- Blends cut as prisms along straight edges between flat faces: a chamfer or round of just the picked edges where
  they carry on smoothly into others (Tangent propagation off), or a chamfer that runs into a rounded corner.
- Inward shells where the part has rounds no bigger than the wall, or rounds tangent to the opening."""
import math

import numpy as np

from .types import KernelError


class _EdgeFaces:
    """The faces each edge of a shape lies on, in the shape's face order."""

    def __init__(self, k, shape):
        self.k = k
        self.fe = [(f, k.edges(f)) for f in k.faces(shape)]

    def get(self, e):
        return [f for f, es in self.fe if any(self.k.same(e, x) for x in es)]


def has_smooth_neighbours(k, shape, edge_list):
    """True if any of the edges carries on smoothly into an edge that isn't one of them (round a fillet, say) —
    so a chamfer that follows tangent chains would bevel more than was picked."""
    from ..selection_tools import tangent_edges
    all_e = k.edges(shape)
    picked = {i for i, e in enumerate(all_e) if any(k.same(e, x) for x in edge_list)}
    for i in picked:
        if set(tangent_edges(shape, i)) - picked:
            return True
    return False


def smooth_continuation(k, shape, edge_list, end, way):
    """The edge (not one of edge_list) that carries straight on from `end` the way `way` goes (a tangent
    continuation: the next piece of a smooth chain), and which way it bends off the line — a unit vector, or None
    if it runs straight on. None if no edge carries on there."""
    end = np.asarray(end, float)
    for e in k.edges(shape):
        if any(k.same(e, x) for x in edge_list):
            continue
        pts = k.discretize_edge(e)
        if len(pts) < 2:
            continue
        pts = np.asarray(pts, float)
        if float(np.linalg.norm(pts[0] - end)) < 1e-6:
            seq = pts
        elif float(np.linalg.norm(pts[-1] - end)) < 1e-6:
            seq = pts[::-1]
        else:
            continue
        tan = seq[1] - seq[0]
        if np.linalg.norm(tan) < 1e-12 or float(tan @ way) / np.linalg.norm(tan) < 1 - 1e-3:
            continue                                     # meets it at an angle: a corner, not a continuation
        mid = seq[len(seq) // 2] - end
        dev = mid - way * float(mid @ way)
        if float(np.linalg.norm(dev)) < 1e-6 * max(1.0, float(np.linalg.norm(mid))):
            return e, None
        return e, dev / np.linalg.norm(dev)
    return None


def chamfer_by_cut(k, shape, edge_list, dist, mode="equal", dist2=None, angle=None, flip=False, smooth_ends=False):
    """A chamfer of straight, convex edges between two flat faces, made by cutting a prism along each edge
    (mode "round": a fillet of radius dist, the prism less a cylinder — for a fillet of just the picked edges).
    At an end where the edge runs into a rounded corner (faces that aren't flat), the cut carries on through the
    corner's material; elsewhere it stops at the end. None if the edges aren't all like that or the result is bad."""
    owner = _EdgeFaces(k, shape)
    lo, hi = k.bbox(shape)
    big = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) + 1.0
    v_faces = {}                                     # faces round each end vertex, by position
    for f in k.faces(shape):
        for e in k.edges(f):
            info = k.edge_info(e)
            for key in ("p0", "p1"):
                if key in info:
                    v_faces.setdefault(tuple(np.round(info[key], 6)), []).append(f)
    tools = []
    removed = 0.0
    for e in edge_list:
        info = k.edge_info(e)
        if "p0" not in info:
            return None
        fs = owner.get(e) or []
        if len(fs) != 2:
            return None
        pls = [k.planar_face_plane(f) for f in fs]
        if any(pl is None for pl in pls):
            return None
        if flip:
            fs, pls = fs[::-1], pls[::-1]
        p0, p1 = np.asarray(info["p0"], float), np.asarray(info["p1"], float)
        L = float(np.linalg.norm(p1 - p0))
        t = (p1 - p0) / L
        mid = (p0 + p1) / 2
        us = []
        for f, pl in zip(fs, pls):                   # in each face, the way away from the edge
            u = np.cross(pl.normal, t)
            u /= np.linalg.norm(u)
            probe = mid + u * min(1e-3 * big, 0.05)
            if k.point_distance(probe, f) > 1e-5:
                u = -u
            us.append(u)
        u1, u2 = us
        d1 = float(dist)
        th = math.acos(max(-1.0, min(1.0, float(u1 @ u2))))      # the angle between the two faces, inside
        if mode == "round":                          # a fillet of radius dist: it meets each face s from the edge
            if not (1e-3 < th < math.pi - 1e-3):
                return None
            d1 = float(dist) / math.tan(th / 2)
            d2 = d1
        elif mode == "two":
            d2 = float(dist2)
        elif mode == "angle":                        # from A = d1 along face 1, at `angle` to face 1, to face 2
            a = math.radians(float(angle))
            # in the section plane: u1 = (1, 0), u2 = (cos th, sin th); A = (d1, 0); line A + k(-cos a, sin a)
            M = np.array([[-math.cos(a), -math.cos(th)], [math.sin(a), -math.sin(th)]])
            _kk, s_ = np.linalg.solve(M, np.array([-d1, 0.0]))
            d2 = abs(s_)
        else:
            d2 = d1
        A, B = mid + u1 * d1, mid + u2 * d2
        if k.point_distance(A, fs[0]) > 1e-6 * big or k.point_distance(B, fs[1]) > 1e-6 * big:
            return None                              # wider than the faces it cuts into
        if not k.point_in_solid(shape, (mid + A + B) / 3):  # a concave edge: a chamfer there adds material
            return None
        out = -(u1 + u2)
        out /= np.linalg.norm(out)
        reach = max(d1, d2)
        sec = [u1 * d1, u2 * d2, u2 * d2 + out * reach, u1 * d1 + out * reach]   # the bevel's section, round the edge

        def prism(a, b):
            pts = [a + q for q in sec]
            return k.prism_from_points(pts, b - a)

        ends = []
        for end, sgn in ((p0, -1.0), (p1, 1.0)):
            near = v_faces.get(tuple(np.round(end, 6)), [])
            rounded = any(k.planar_face_plane(f) is None for f in near)
            step = 0.01 * reach
            cont = smooth_continuation(k, shape, edge_list, end, t * sgn) if smooth_ends else None
            if cont is not None:
                # Tangent propagation off, and the edge carries on smoothly into one that wasn't picked: the round
                # (or bevel) stops square at this end, as Onshape's does. Where that next edge bends back into
                # the material, Onshape can't end it there either and fails — so does this.
                bend = cont[1]
                if mode == "round" and bend is not None and float(bend @ out) < -1e-3:
                    raise KernelError("Without Tangent propagation this round can't stop where the edge carries on "
                                      "smoothly round the bend — tick Tangent propagation, or pick the whole "
                                      "smooth chain")
                ends.append(end)
                continue
            if rounded:
                # carry on through the corner's material that touches this end, but no further
                piece = k.common(shape, prism(end, end + t * sgn * big))
                ext = step
                for sol in k.solids(piece):
                    plo, phi = k.bbox(sol)
                    ds = [float((np.asarray(c) - end) @ (t * sgn)) for c in (plo, phi)]
                    if min(ds) < 1e-4 * big:
                        ext = max(ext, max(ds) + step)
            else:
                ext = step if not k.point_in_solid(shape, end + t * sgn * step) else 0.0
            ends.append(end + t * sgn * ext)
        tool = prism(ends[0], ends[1])
        if mode == "round":
            # the corner less the ball's path: what a fillet of radius dist takes away
            r = float(dist)
            bis = (u1 + u2) / np.linalg.norm(u1 + u2)
            centre = bis * (r / math.sin(th / 2))
            span = ends[1] - ends[0]
            ln = float(np.linalg.norm(span))
            tool = k.cut(tool, k.cylinder(ends[0] + centre - t * ln * 0.01, t, r, ln * 1.02))
            removed += (r * d1 - 0.5 * r * r * (math.pi - th)) * L
        else:
            removed += 0.5 * d1 * d2 * float(np.linalg.norm(np.cross(u1, u2))) * L
        tools.append(tool)
    res = k.cut(shape, k.compound(tools) if len(tools) > 1 else tools[0])
    if res is None or not k.is_valid(res) or len(k.solids(res)) != len(k.solids(shape)):
        return None
    gone = k.volume(shape) - k.volume(res)
    if gone < 0.5 * removed:                       # it must at least bevel the edges themselves
        return None
    return res


# ---------------------------------------------------------------------------------------------------- shells
def shell_sharp_inside(k, shape, opening, t):
    """An inward shell through one opening where the part has rounds no bigger than the wall (#150 case 11: R2
    corners, a 2.15 wall): their inside can't be offset (it would need a negative radius), so OpenCascade gives up.
    As Onshape: the inside gets sharp corners there. The cavity is the part with those rounds taken off, offset
    inwards, and run out through the opening; it's cut from the part, and checked. None if that doesn't apply."""
    info = k.face_info(opening)
    if "n" not in info or len(k.solids(shape)) != 1:
        return None
    n, c = np.array(info["n"], float), np.array(info["c"], float)
    small = [f for f in k.faces(shape) if "r" in k.face_info(f) and not k.same(f, opening)
             and k.face_info(f)["r"] <= t + 1e-9 and k.face_info(f).get("type") in (1, 2, 3, 4)]
    if not small:
        return None
    try:
        body = k.delete_faces(shape, small)
    except KernelError:
        return None
    if body is None or len(k.solids(body)) != 1:
        return None
    try:
        inner = k.offset_solid(body, -t)
    except KernelError:
        return None
    if inner is None or len(k.solids(inner)) != 1:
        return None
    caps = [f for f in k.faces(inner) if "n" in k.face_info(f) and n @ k.face_info(f)["n"] > 1 - 1e-9
            and abs(n @ (c - k.face_info(f)["c"]) - t) < 1e-6]
    if len(caps) != 1:
        return None
    try:
        cavity = k.move_face(inner, caps[0], t + 1e-3 * max(1.0, t))    # (out through the opening)
        tray = k.cut(shape, cavity, check=True)
    except KernelError:
        return None
    if len(k.solids(tray)) != 1 or not k.is_valid(tray) or not k.volume(tray) < k.volume(shape):
        return None
    return tray


def shell_at_fillet(k, shape, opening, t):
    """Cut a cavity made by offsetting the solid and extending its opening."""
    info = k.face_info(opening)
    if "n" not in info or len(k.solids(shape)) != 1:
        return None
    n, c = np.array(info["n"]), np.array(info["c"])
    rounds = []
    for edge in k.edges(opening):
        neighbours = [f for f in k.faces_at_edge(shape, edge) if not k.same(f, opening)]
        if len(neighbours) != 1:
            return None
        face = neighbours[0]
        side = k.face_info(face)
        if "n" in side and abs(n @ side["n"]) < 1e-7:
            continue
        # A convex round tangent to the opening has its axis one radius below it.
        if ("r" not in side or abs(n @ side["axis"]) > 1e-7
                or abs(n @ (c - side["axis_p"]) - side["r"]) > 1e-6):
            return None
        rounds.append(face)
    if not rounds:
        return None

    def extend(body, depth):
        caps = []
        for face in k.faces(body):
            fi = k.face_info(face)
            if "n" in fi and n @ fi["n"] > 1 - 1e-9 and abs(n @ (c - fi["c"]) - depth) < 1e-6:
                caps.append(face)
        if len(caps) != 1 or len(k.solids(body)) != 1:
            raise KernelError("Could not identify the opening")
        grown = k.move_face(body, caps[0], t)
        if not math.isclose(k.volume(grown) - k.volume(body), t * k.face_info(caps[0])["area"], rel_tol=1e-7):
            raise KernelError("Could not extend the opening")
        return grown

    # A round no larger than the wall disappears on the inside only. If all
    # disappear, extend first so a deep wall doesn't collapse the closed offset.
    small = [f for f in rounds if k.face_info(f)["r"] <= t]
    body = k.delete_faces(shape, small) if small else shape
    if len(small) == len(rounds):
        cavity = k.offset_solid(extend(body, 0), -t)
    else:
        cavity = extend(k.offset_solid(body, -t), t)
    if len(k.solids(cavity)) != 1 or not k.is_valid(cavity):
        return None
    tray = k.cut(shape, cavity, check=True)
    if len(k.solids(tray)) == 1 and math.isclose(k.volume(shape) - k.volume(tray), k.volume(cavity), rel_tol=1e-7):
        return tray
    return None
