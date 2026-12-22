"""Plane NURBS curves in numpy, for the springrep backend's sketches: splines through points or on control points,
ellipse arcs in their exact rational form, and what a sketch's region finding needs of them (points, tangents,
splitting, reversing, where two curves meet). No kernel here: the curves go to springrep as control points."""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


class Nurbs:
    """A clamped NURBS curve in the plane: degree, knots, control points (n x 2) and weights (n, or None)."""
    __slots__ = ("deg", "knots", "ctrl", "w", "_h")

    def __init__(self, deg, knots, ctrl, w=None):
        self.deg = int(deg)
        self.knots = np.asarray(knots, float)
        self.ctrl = np.asarray(ctrl, float).reshape(-1, 2)
        self.w = None if w is None or np.allclose(w, w[0]) else np.asarray(w, float)
        self._h = None

    # -- evaluation
    def _hom(self):
        if self._h is None:
            w = np.ones(len(self.ctrl)) if self.w is None else self.w
            c = np.column_stack([self.ctrl * w[:, None], w])
            b = BSpline(self.knots, c, self.deg, extrapolate=False)
            self._h = (b, lambda u: b(u, nu=1), (lambda u: b(u, nu=2)) if self.deg > 1 else None)
        return self._h

    @property
    def domain(self):
        return float(self.knots[self.deg]), float(self.knots[-self.deg - 1])

    def _u(self, s):
        a, b = self.domain
        return np.clip(a + (b - a) * np.asarray(s, float), a, b)

    def at(self, s):
        """Points at s in [0, 1] of the domain (an array of s gives an array of points)."""
        h = self._hom()[0](self._u(s))
        return h[..., :2] / h[..., 2:3]

    def ders(self, s):
        """(points, first derivatives, second derivatives) against s in [0, 1]."""
        b0, b1, b2 = self._hom()
        u = self._u(np.atleast_1d(s))
        a, b = self.domain
        h, h1 = b0(u), b1(u) * (b - a)
        h2 = b2(u) * (b - a) ** 2 if b2 is not None else np.zeros_like(h)
        w, w1, w2 = h[:, 2:3], h1[:, 2:3], h2[:, 2:3]
        p = h[:, :2] / w
        d1 = (h1[:, :2] - p * w1) / w
        d2 = (h2[:, :2] - 2 * d1 * w1 - p * w2) / w
        return p, d1, d2

    def length(self, s0=0.0, s1=1.0):
        spans = max(1, len(np.unique(self.knots)) - 1)
        edges = np.linspace(s0, s1, spans * 2 + 1)
        out = 0.0
        for x0, x1 in zip(edges, edges[1:]):
            ts = x0 + (x1 - x0) * (_GL_X + 1) / 2
            _p, d, _ = self.ders(ts)
            out += float(np.sum(_GL_W / 2 * (x1 - x0) * np.linalg.norm(d, axis=1)))
        return out

    def sample(self, per_span=24):
        spans = max(1, len(np.unique(self.knots)) - 1)
        s = np.linspace(0.0, 1.0, spans * per_span + 1)
        return s, self.at(s)

    # -- editing
    def reversed(self):
        a, b = self.knots[0], self.knots[-1]
        return Nurbs(self.deg, (a + b - self.knots)[::-1], self.ctrl[::-1],
                     None if self.w is None else self.w[::-1])

    def _homog(self):
        w = np.ones(len(self.ctrl)) if self.w is None else self.w
        return np.column_stack([self.ctrl * w[:, None], w])

    @staticmethod
    def _from_homog(deg, knots, h):
        w = h[:, 2]
        return Nurbs(deg, knots, h[:, :2] / w[:, None], w)

    def _inserted(self, u, times):
        """(knots, homogeneous control points) with knot u inserted `times` more times (Boehm)."""
        p, U, P = self.deg, list(self.knots), self._homog()
        for _ in range(times):
            k = int(np.searchsorted(U, u, side="right")) - 1
            k = min(max(k, p), len(P) - 1)
            Q = np.empty((len(P) + 1, 3))
            Q[:k - p + 1] = P[:k - p + 1]
            for i in range(k - p + 1, k + 1):
                den = U[i + p] - U[i]
                a = 0.0 if den == 0 else (u - U[i]) / den
                Q[i] = a * P[i] + (1 - a) * P[i - 1]
            Q[k + 1:] = P[k:]
            U.insert(k + 1, u)
            P = Q
        return np.array(U), P

    def trimmed(self, s0, s1):
        """The piece from s0 to s1 (in [0, 1], s0 < s1) as a clamped curve of its own."""
        u0, u1 = float(self._u(s0)), float(self._u(s1))
        c = self
        p = self.deg
        for u, keep_right in ((u0, True), (u1, False)):
            a, b = c.domain
            clamped = np.ptp(c.knots[:p + 1] if keep_right else c.knots[-p - 1:]) == 0
            if clamped and ((keep_right and u <= a + 1e-14 * max(1.0, abs(a))) or
                            (not keep_right and u >= b - 1e-14 * max(1.0, abs(b)))):
                continue
            have = int(np.sum(np.abs(c.knots - u) < 1e-12 * max(1.0, abs(u))))
            U, P = c._inserted(u, max(0, p - have))
            idx = np.nonzero(np.abs(U - u) < 1e-12 * max(1.0, abs(u)))[0]
            f, l = int(idx[0]), int(idx[-1])
            if keep_right:
                knots = np.concatenate([[u], U[f:]])
                c = Nurbs._from_homog(p, knots, P[f - 1:])
            else:
                knots = np.concatenate([U[:l + 1], [u]])
                c = Nurbs._from_homog(p, knots, P[:l - p + 1])
        return c

    def nearest(self, q):
        """(s, distance) of the point of the curve nearest q."""
        s, pts = self.sample(32)
        i = int(np.argmin(np.linalg.norm(pts - q, axis=1)))
        t = float(s[i])
        for _ in range(30):
            p, d1, d2 = self.ders(t)
            r = p[0] - q
            g = float(r @ d1[0])
            h = float(d1[0] @ d1[0] + r @ d2[0])
            if h <= 0:
                break
            nt = min(max(t - g / h, 0.0), 1.0)
            if abs(nt - t) < 1e-15:
                break
            t = nt
        return t, float(np.linalg.norm(self.at(t) - q))

    def tuple(self, name):
        return ("nurbs", self.deg, tuple(map(float, self.knots)), tuple(map(tuple, self.ctrl.tolist())),
                None if self.w is None else tuple(map(float, self.w)), name)

    @staticmethod
    def of(seg):
        """The curve of a ("nurbs", degree, knots, ctrl, weights, name) segment tuple."""
        return Nurbs(seg[1], seg[2], seg[3], seg[4])


# ---------------------------------------------------------------------------------------------------- making them
def _clean(pts, closed):
    q = []
    for x, y in pts:
        p = (float(x), float(y))
        if not q or math.dist(p, q[-1]) > 1e-9:
            q.append(p)
    if closed and len(q) > 1 and math.dist(q[0], q[-1]) <= 1e-9:
        q.pop()
    return q


def _clamp_periodic(deg, ctrl, w, n):
    """A uniform periodic curve on n control points (wrapped round) as a clamped one."""
    c = np.vstack([ctrl, ctrl[:deg]])
    ww = None if w is None else np.concatenate([w, w[:deg]])
    knots = np.arange(-deg, n + deg + 1, dtype=float)
    return Nurbs(deg, knots, c, ww).trimmed(0.0, 1.0)


def through(pts, closed=False):
    """The cubic spline through the points (closed: a loop), by chord length; None if too few points. The directions
    at its ends are those of the cubic through the four points nearest each (a loop: the first four), the curve
    OpenCascade's interpolation gives, so a sketch has one shape on every backend."""
    q = _clean(pts, closed)
    if len(q) < (3 if closed else 2):
        return None
    P = np.array(q + ([q[0]] if closed else []))
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if len(P) == 2:
        return Nurbs(1, [t[0], t[0], t[1], t[1]], P)
    if len(P) == 3:
        b = make_interp_spline(t, P, k=2)
    else:
        n = min(4, len(q))
        d0 = _end_direction(t[:n], P[:n], t[0])
        d1 = d0 if closed else _end_direction(t[-n:], P[-n:], t[-1])
        b = make_interp_spline(t, P, k=3, bc_type=([(1, d0)], [(1, d1)]))
    return Nurbs(b.k, b.t, b.c)


def _end_direction(t, P, at):
    """The derivative at `at` of the polynomial through points P at parameters t."""
    s = (t - at) / (t[-1] - t[0])
    return np.array([np.polyfit(s, P[:, k], len(s) - 1)[-2] for k in (0, 1)]) / (t[-1] - t[0])


def on_poles(pts, closed=False, weights=None):
    """The B-spline with the points as its control polygon (cubic where there are enough of them); weights
    make it rational. None if there are too few points."""
    q = np.array([(float(x), float(y)) for x, y in pts]).reshape(-1, 2)
    n = len(q)
    if n < (3 if closed else 2):
        return None
    deg = min(3, n - 1)
    w = None
    if weights is not None and len(weights) == n:
        w = np.maximum(np.asarray(weights, float), 1e-6)
    if closed:
        return _clamp_periodic(deg, q, w, n)
    nk = n - deg + 1
    knots = [0.0] * deg + list(range(nk)) + [float(nk - 1)] * deg
    return Nurbs(deg, knots, q, w)


def ellipse_arc(c, major, r, t1, t2):
    """c + cos t·major + sin t·r·(major turned a quarter) for t from t1 to t2, exactly (rational quadratic)."""
    c, ax = np.asarray(c, float), np.asarray(major, float)
    by = r * np.array([-ax[1], ax[0]]) / np.linalg.norm(ax)
    sweep = t2 - t1
    n = max(1, int(math.ceil(abs(sweep) / (math.pi / 2) - 1e-9)))
    h = sweep / n / 2
    ctrl, w, knots = [], [], [0.0, 0.0, 0.0]
    for i in range(n):
        a, m = t1 + 2 * h * i, t1 + 2 * h * i + h
        if i == 0:
            ctrl.append((math.cos(a), math.sin(a)))
            w.append(1.0)
        ctrl.append((math.cos(m) / math.cos(h), math.sin(m) / math.cos(h)))
        w.append(math.cos(h))
        ctrl.append((math.cos(a + 2 * h), math.sin(a + 2 * h)))
        w.append(1.0)
        knots += [float(i + 1)] * (2 if i < n - 1 else 3)
    P = c + np.array([x * ax + y * by for x, y in ctrl])
    return Nurbs(2, knots, P, np.array(w))


# ---------------------------------------------------------------------------------------------------- meetings
def meetings(fa, fb, tol):
    """[(s on a, s on b)] where two curves meet, each given as a function s -> (points, derivatives) on [0, 1]:
    crossings of their sampled polylines, and ends lying on the other curve, refined by Newton."""
    sa = np.linspace(0.0, 1.0, 257)
    sb = np.linspace(0.0, 1.0, 257)
    pa, pb = fa(sa)[0], fb(sb)[0]
    lo = np.maximum(pa.min(0), pb.min(0)) - 10 * tol
    hi = np.minimum(pa.max(0), pb.max(0)) + 10 * tol
    if np.any(lo > hi):
        return []
    cands = []
    a0, a1 = pa[:-1], pa[1:]
    b0, b1 = pb[:-1], pb[1:]
    da, db = a1 - a0, b1 - b0
    den = da[:, None, 0] * db[None, :, 1] - da[:, None, 1] * db[None, :, 0]
    w = b0[None, :, :] - a0[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * db[None, :, 1] - w[..., 1] * db[None, :, 0]) / den
        u = (w[..., 0] * da[:, None, 1] - w[..., 1] * da[:, None, 0]) / den
    ok = (np.abs(den) > 1e-300) & (t >= -0.05) & (t <= 1.05) & (u >= -0.05) & (u <= 1.05)
    for i, j in zip(*np.nonzero(ok)):
        cands.append((sa[i] + t[i, j] * (sa[1] - sa[0]), sb[j] + u[i, j] * (sb[1] - sb[0])))
    # ends on the other curve (touching, or meeting end to end)
    for which, (pts, other_pts, other_s) in enumerate(((pa, pb, sb), (pb, pa, sa))):
        for s_end, q in ((0.0, pts[0]), (1.0, pts[-1])):
            k = int(np.argmin(np.linalg.norm(other_pts - q, axis=1)))
            if np.linalg.norm(other_pts[k] - q) < max(10 * tol, 2 * float(np.max(np.linalg.norm(
                    np.diff(other_pts, axis=0), axis=1)))):
                cands.append((s_end, other_s[k]) if which == 0 else (other_s[k], s_end))
    out = []
    for s, v in cands:
        s, v = min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0)
        for _ in range(40):
            (p,), (d,) = fa(np.array([s]))
            (q,), (e,) = fb(np.array([v]))
            r = p - q
            if float(np.linalg.norm(r)) < 1e-13 * max(1.0, float(np.abs(p).max())):
                break
            J = np.column_stack([d, -e])
            try:
                step = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(J, r, rcond=None)[0]
            ns, nv = min(max(s + step[0], 0.0), 1.0), min(max(v + step[1], 0.0), 1.0)
            if abs(ns - s) < 1e-15 and abs(nv - v) < 1e-15:
                # stuck at an end: slide the other along to the nearest point
                break
            s, v = ns, nv
        p, q = fa(np.array([s]))[0][0], fb(np.array([v]))[0][0]
        if np.linalg.norm(p - q) > tol:
            continue
        if any(abs(s - s2) * 1e6 < 1 and abs(v - v2) * 1e6 < 1 for s2, v2 in out):
            continue
        out.append((s, v))
    return out
