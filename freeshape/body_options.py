"""Options shared by the features that make a body by moving a profile (Extrude, Revolve, Sweep — and Loft later).

Issue #27: rather than adding an option to one feature when someone asks, and again (perhaps differently) to the
next, each option lives here once and every feature that has it uses the same code. FEATURE_PARITY.md (made from
freeshape/parity.py) lists which features have which option, and which are still to do.

The options:

* Creation type — Solid (closed regions / faces), Surface (curves, edges or region outlines swept into open
  surfaces) or Thin (curves or outlines thickened into a wall, then swept into a solid).
* Thin wall — thickness and which side of the curve it goes.
* Draft (taper) — the sides of an extrusion lean in or out by an angle (uses the Draft feature's code).
* Result — Solid / Thin bodies merge with the model by New / Add / Remove / Intersect (features.apply_body);
  surfaces are always new surface bodies.
"""
from __future__ import annotations

import numpy as np

from . import kernel as K

CREATION_TYPES = [("solid", "Solid"), ("surface", "Surface"), ("thin", "Thin")]
THIN_SIDES = [("mid", "Both sides equally"), ("one", "One side"), ("other", "Other side"),
              ("two", "Two thicknesses")]


def creation(p) -> str:
    c = p.get("creation", "solid")
    return c if c in ("solid", "surface", "thin") else "solid"


# ---------------------------------------------------------------------- what gets moved
def curve_wires(state, p):
    """The sketch curves / edges picked for a Surface or Thin body, one wire per picked chain; an outline
    (of a region or face) gives all its loops, holes included. A sketch curve picked as a chain whose chain
    branches (a +, a T …) takes every curve connected to it, branches included — as loose edges, which
    split_network() sorts out."""
    from . import features as F
    out = []
    loose = []                                       # single edges (of parts or sketch regions): joined up below
    for ref in p.get("curves", []) or []:
        if ref.get("kind") == "outline":
            out += outline_wires([F.outline_face(state, ref)])
            continue
        if ref.get("kind") == "region_edge":
            loose.append(F.region_edge(state, ref))
            continue
        if ref.get("kind") == "edge":
            loose.append(F.resolve(state, ref["edge"], "edge")[1])
            continue
        net = _branching_sketch_network(state, ref)
        if net is not None:
            out += net
        else:
            out.append(F._path_wire(state, [ref]))
    return out + join_edges(loose)


join_edges = K.join_edges


def _branching_sketch_network(state, ref):
    """Edges of every curve connected to a picked sketch curve (or of exactly the curves in "only"), if they
    branch somewhere (a point with three or more curves); None when they don't (the chain is then used as
    before)."""
    if ref.get("kind") != "sketch_chain":
        return None
    sr = state.sketches.get(ref.get("sketch"))
    if sr is None or ref.get("entity") not in sr.sketch.entities:
        return None
    from . import sketch_ops
    from .sketch import Sketch
    sk = sr.sketch
    ends = {k: sketch_ops._ends(e, True) for k, e in sk.entities.items()
            if not e.get("construction") and not e.get("helper")}
    ends = {k: v for k, v in ends.items() if v}
    if ref["entity"] not in ends:
        return None
    at = {}
    for k, (a, b) in ends.items():
        for pt in (a, b):
            at.setdefault(pt, set()).add(k)
    if ref.get("only"):                                # exactly these curves (picked one by one)
        comp = {k for k in ref["only"] if k in ends}
    else:
        comp, todo = set(), [ref["entity"]]
        while todo:
            k = todo.pop()
            if k in comp:
                continue
            comp.add(k)
            for pt in ends[k]:
                todo += [x for x in at.get(pt, ()) if x not in comp]
    if not any(len(at[pt] & comp) > 2 for k in comp for pt in ends[k]):
        return None
    tmp = Sketch.from_dict(sk.to_dict())
    tmp.entities = {k: dict(v, construction=False) for k, v in tmp.entities.items() if k in comp}
    return K.make_sketch_edges(sr.plane, tmp.curves())


# ---------------------------------------------------------------------- non-conformal curve networks
split_network = K.split_network


def outline_ref(kind, ref):
    """A curve item standing for the boundary of a region / face (kind 'region' or 'face')."""
    return {"kind": "outline", "of": kind, "ref": ref}


def outline_wires(faces):
    """Every boundary (outer and holes) of the given faces, as wires."""
    return [w for f in faces for w in K.explore(f, "wire")]


wire_plane = K.wire_plane


def picked_normal(state, p):
    """Sketch normal of the first picked sketch curve (for straight lines, which have no plane of their own)."""
    for ref in p.get("curves", []) or []:
        if ref.get("kind") == "sketch_chain" and ref.get("sketch") in state.sketches:
            return np.asarray(state.sketches[ref["sketch"]].plane.normal, float)
        if ref.get("kind") == "outline" and ref.get("of") == "region":
            sk = state.sketches.get(ref["ref"].get("sketch"))
            if sk is not None:
                return np.asarray(sk.plane.normal, float)
        if ref.get("kind") == "region_edge":
            sk = state.sketches.get(ref["region"].get("sketch"))
            if sk is not None:
                return np.asarray(sk.plane.normal, float)
    return None


_ends = K.wire_ends


_offset_wire = K.offset_curve_wire


_chain_edges = K.wire_edges_in_order


_straight_line = K.straight_line_ends


_wire_face = K.flat_face_in_wire


thin_outlines = K.thin_outlines


def thin_faces(wires, thickness, side="mid", normal=None, thickness2=None):
    """Flat faces that thicken each wire into a wall: for a closed outline a ring, for an open curve a band with
    square ends. side: 'mid' (thickness split equally), 'one' or 'other' (all of it on one side), or 'two'
    (thickness on one side, thickness2 on the other)."""
    out = []
    for w in wires:
        outer, inner = thin_outlines(w, thickness, side, normal, thickness2)
        if inner is None:
            out.append(_wire_face(outer, normal))
        else:
            out += K.faces(K.cut(_wire_face(outer, normal), _wire_face(inner, normal)))
    if not out:
        raise K.KernelError("Select sketch curves or edges to thicken")
    return out


_is_closed = K.wire_is_closed


def profiles(state, p, region_faces):
    """What a body feature moves, for its creation type: faces (Solid, Thin) or wires (Surface).
    region_faces: the picked sketch regions / faces (features._profiles)."""
    c = creation(p)
    if c == "solid":
        return region_faces
    wires = curve_wires(state, p) + outline_wires(region_faces)
    if not wires:
        raise K.KernelError("Select sketch curves, edges or regions")
    split = split_network(wires)
    if c == "surface":
        return split
    faces = thin_faces(split, p.get("thickness", 2.0), p.get("thin_side", "mid"), picked_normal(state, p),
                       p.get("thickness2", p.get("thickness", 2.0)))
    if split is not wires and len(faces) > 1:
        faces = _merge_flat(faces)                     # the walls of a + or T are one wall where they meet
    return faces


def _merge_flat(faces):
    """Overlapping flat wall outlines fused into one region per connected group."""
    shape = faces[0]
    for f in faces[1:]:
        try:
            shape = K.fuse(shape, f)
        except Exception:
            return faces
    try:
        shape = K.unify(shape, concat_bsplines=False)
    except Exception:
        pass
    return K.faces(shape) or faces


def profile_normal(state, p, profs):
    """Direction an extrusion goes by default: the sketch's normal, or the plane of the profile."""
    if p.get("regions"):
        return np.asarray(state.sketches[p["regions"][0]["sketch"]].plane.normal, float)
    sk_n = picked_normal(state, p)
    if sk_n is not None:
        return sk_n
    first = profs[0]
    if K.shape_type(first) == "face":
        from .features import ref_outward
        pl = K.planar_face_plane(first, bool(p.get("faces")) and ref_outward(p["faces"][0]))
        if pl is None:
            raise K.KernelError("Profile face must be planar")
        return pl.normal
    return wire_plane(first)[1]


# ---------------------------------------------------------------------- draft (taper)
def taper(body, profile_plane_origin, profile_normal_, direction, angle_deg):
    """Lean the sides of an extruded body by angle_deg (positive: narrowing away from the sketch). Uses the
    Draft feature's code on the faces that run along the extrusion; the sketch plane stays put."""
    ang = float(angle_deg)
    if abs(ang) < 1e-9:
        return body
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    pn = np.asarray(profile_normal_, float)
    pn /= np.linalg.norm(pn)
    sides = []
    for f in K.faces(body):
        info = K.face_info(f)
        n = info.get("n")
        # the caps lie in the sketch plane (or parallel to it) — with a Direction picked (#77) that is not
        # square to the way it goes, so they're told by the sketch plane's normal, not the direction
        if n is not None and abs(float(np.dot(n, pn))) > 1 - 1e-6:
            continue                    # a cap
        sides.append(f)
    if not sides:
        return body
    neutral = K.Plane(np.asarray(profile_plane_origin, float), K.any_perpendicular(pn), pn)
    return K.draft(body, sides, d, ang, neutral)


# ---------------------------------------------------------------------- result
def apply(state, body, p, fid):
    """Put a body feature's result into the model: surfaces become new surface bodies; solids merge by p['op']."""
    from . import features as F
    if creation(p) == "surface":
        if body is None or not K.faces(body):
            raise K.KernelError("Feature produced no surface")
        shells = _surface_pieces(body)
        if p.get("surface_op", "new") == "add":
            shells = _sew_into_surfaces(state, shells)
        for s in shells:
            state.new_part(s, fid)
        return
    F.apply_body(state, body, p.get("op", "add"), fid, p.get("scope"))


_sew = K.sew_faces


_shells = K.shells


def _sew_into_surfaces(state, pieces):
    """Surface 'Add': each new sheet is sewn into the surface bodies whose edges it meets (Onshape's Add for
    surfaces). Returns the sheets that met nothing — they become new surface bodies."""
    from .features import Part
    left = []
    for piece in pieces:
        lo, hi = K.bbox(piece)
        hit = []
        for part in list(state.parts.values()):
            if K.solids(part.shape) or not K.faces(part.shape):
                continue
            a, b = K.bbox(part.shape)
            if (a > hi + 1e-3).any() or (b < lo - 1e-3).any():
                continue
            if len(_shells(_sew([part.shape, piece]))) == 1:
                hit.append(part)
        if not hit:
            left.append(piece)
            continue
        sewn = _sew([h.shape for h in hit] + [piece])
        sh = _shells(sewn)
        keep = hit[0]
        state.parts[keep.id] = Part(keep.id, keep.name, sh[0] if len(sh) == 1 else sewn, keep.color)
        for h in hit[1:]:
            state.parts.pop(h.id, None)
    return left


_edge_key = K.edge_key


_surface_pieces = K.surface_pieces
