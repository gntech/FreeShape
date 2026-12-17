"""Triangle meshes without a geometry kernel: STL files read, their corners welded, separate bodies found, the
triangles turned to agree, and flat areas gathered into polygons (outline and holes) — what a backend needs to
make faces of a mesh. Pure numpy and scipy."""
from __future__ import annotations

import os
import struct
from collections import defaultdict, deque

import numpy as np

from .types import KernelError


def read_stl(path):
    """(points n x 3, triangles m x 3 indices) of an STL file, ASCII or binary, corners at one place welded."""
    name = os.path.basename(str(path))
    with open(path, "rb") as fh:
        data = fh.read()
    corners = None
    if len(data) >= 84:
        (m,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * m == len(data) and m > 0:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=m, offset=84)
            corners = rec["v"].astype(float).reshape(-1, 3)
    if corners is None:
        try:
            text = data.decode("ascii", errors="strict")
        except UnicodeDecodeError:
            text = ""
        vals = [ln.split()[1:4] for ln in text.splitlines() if ln.strip().lower().startswith("vertex")]
        try:
            corners = np.array(vals, float).reshape(-1, 3) if vals else None
        except ValueError:
            corners = None
        if corners is not None and len(corners) % 3:
            corners = None
    if corners is None or not len(corners):
        raise KernelError(f"Could not read {name} as an STL file (or it has no triangles)")
    scale = max(1.0, float(np.abs(corners).max()))
    key = np.round(corners / (scale * 1e-9)).astype(np.int64)
    pts_key, inv = np.unique(key, axis=0, return_inverse=True)
    pts = np.zeros((len(pts_key), 3))
    pts[inv.ravel()] = corners
    return pts, inv.reshape(-1, 3).astype(np.int64)


def clean(pts, tris):
    """The triangles that have an area and three different corners."""
    area2 = np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1)
    keep = (area2 > 1e-12) & (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return tris[keep]


def bodies(pts, tris):
    """The separate bodies of a mesh (triangles joined through shared corners), the biggest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(pts)
    a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    body_of = label[tris[:, 0]]
    out = [tris[body_of == k] for k in np.unique(body_of)]
    out.sort(key=len, reverse=True)
    return out


def _edge_map(tris):
    """{(lo, hi) corner pair: [(triangle, runs lo→hi)]}."""
    em = defaultdict(list)
    for t, (a, b, c) in enumerate(tris.tolist()):
        for p, q in ((a, b), (b, c), (c, a)):
            em[(p, q) if p < q else (q, p)].append((t, p < q))
    return em


def closed(tris) -> bool:
    return all(len(v) == 2 for v in _edge_map(tris).values())


def oriented(pts, tris):
    """The triangles turned to agree with each other across their edges (where they can), then all turned over if
    a closed mesh bounds a negative volume (wound inwards)."""
    tris = tris.copy()
    em = _edge_map(tris)
    nbr = defaultdict(list)
    for uses in em.values():
        if len(uses) == 2:
            (t, f), (u, g) = uses
            nbr[t].append((u, f == g))           # same direction along the shared edge: one must turn
            nbr[u].append((t, f == g))
    flip = np.zeros(len(tris), bool)
    seen = np.zeros(len(tris), bool)
    for s in range(len(tris)):
        if seen[s]:
            continue
        seen[s] = True
        q = deque([s])
        while q:
            t = q.popleft()
            for u, clash in nbr[t]:
                if not seen[u]:
                    seen[u] = True
                    flip[u] = flip[t] != clash
                    q.append(u)
    tris[flip] = tris[flip][:, ::-1]
    if closed(tris):
        p0, p1, p2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        if float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) < 0:
            tris = tris[:, ::-1].copy()
    return tris


def flat_patches(pts, tris, tol=1e-9):
    """The mesh's flat areas: [(unit normal, [loop of corner indices, …])], the outline first (counter-clockwise
    seen from the front: the side the triangles face) and any holes after it. Triangles that join along an edge
    and lie in one plane make one area."""
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    d = np.einsum("ij,ij->i", n, pts[tris[:, 0]])
    scale = max(1.0, float(np.abs(pts).max()))
    em = _edge_map(tris)
    group = np.full(len(tris), -1)
    g = 0
    for s in range(len(tris)):
        if group[s] >= 0:
            continue
        group[s] = g
        q = deque([s])
        while q:
            t = q.popleft()
            a, b, c = tris[t]
            for p, r in ((a, b), (b, c), (c, a)):
                for u, _f in em[(p, r) if p < r else (r, p)]:
                    if group[u] < 0 and float(n[u] @ n[s]) > 1 - tol and abs(d[u] - d[s]) < 1e-9 * scale:
                        group[u] = g
                        q.append(u)
        g += 1
    out = []
    for k in range(g):
        ts = tris[group == k]
        directed = {(int(p), int(r)) for a, b, c in ts for p, r in ((a, b), (b, c), (c, a))}
        rim = [(p, r) for p, r in directed if (r, p) not in directed]
        nxt = defaultdict(list)
        for p, r in rim:
            nxt[p].append(r)
        loops, used = [], set()
        for p, r in rim:
            if (p, r) in used:
                continue
            lp, cur = [p], (p, r)
            while cur not in used:
                used.add(cur)
                lp.append(cur[1])
                options = [x for x in nxt[cur[1]] if (cur[1], x) not in used]
                if not options:
                    break
                cur = (cur[1], options[0])
            if lp[-1] == lp[0] and len(lp) > 3:
                loops.append(lp[:-1])
        if not loops:
            continue
        normal = n[np.nonzero(group == k)[0][0]]

        def area(lp):
            q = pts[lp]
            return float(np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0) @ normal) / 2
        loops.sort(key=lambda lp: -area(lp))                 # the outline (counter-clockwise, biggest) first
        out.append((normal, loops))
    return out
