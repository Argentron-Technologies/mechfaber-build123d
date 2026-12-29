"""
2D drawing exchange helpers for the faber backend of build123d (ExportSVG / ExportDXF / Drawing).

Upstream build123d reads an edge's geometry through OCCT adaptors (Geom_Circle, Geom_Ellipse,
GeomConvert's B-spline to Bezier conversion) and projects shapes with OCCT's hidden-line removal.
Here an edge is a chain of exact curve pieces (``("line" | "arc" | "nurbs" | "helix", data)``, see
``build123d._knodes.EdgeNode``), so the exporters classify those pieces directly:

- lines and circular arcs are taken as they are (a circle tilted out of the XY plane is drawn as the
  ellipse it projects to, as the 2D formats only hold XY);
- rational quadratic B-splines that are conics (kernels store ellipses and many circles this way) are
  recognised as ellipses / circles;
- anything else is a B-spline: split into Bezier segments by knot insertion (polynomial, degree <= 3 as
  SVG wants), rational or higher-degree segments approximated by cubic Beziers within tolerance.

``hidden_line_pieces`` projects shapes with the active kernel's hidden-line removal (ICadKernel
``hidden_lines``: exact projections of free-form edges, NURBS pieces joined) and returns build123d-ready edge
pieces in upstream Drawing's frame.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from build123d.topology import _bridge
from build123d.topology import _curves1d as c1

TWO_PI = 2 * math.pi

# ---------------------------------------------------------------------------- piece access


def edge_pieces(edge: Any) -> list:
    """The exact curve pieces of an edge, in its direction (the kernel's)."""
    node = edge.wrapped
    if node is None or getattr(node, "kind", "") != "edge":
        return []
    return [(pc[0], list(pc[1])) for pc in node.pieces]


def nurbs_parts(pc) -> tuple[int, list[tuple[float, float, float, float]], list[float]]:
    """(degree, [(x, y, z, w)], knots) of a NURBS piece's numbers (a layout read, no computation)"""
    v = pc[1]
    p, n = int(v[0]), int(v[1])
    pts = [(v[2 + 4 * i], v[3 + 4 * i], v[4 + 4 * i], v[5 + 4 * i]) for i in range(n)]
    return p, pts, list(v[2 + 4 * n:])


def _piece_spans(pieces) -> list:
    """The kernel curve of each piece, running as the piece does (one call)"""
    return c1.call("curve_spans_from_pieces", [[(k, list(v))] for k, v in pieces], [True] * len(pieces))


def pieces_points(pieces, fractions) -> list:
    """The points at normalised parameters of each piece (the kernel's evaluation; one call for the curves and
    one per piece)"""
    out = []
    for (crv, _), u0, u1, fwd, _, _ in _piece_spans(pieces):
        us = [u0 + (u1 - u0) * s if fwd else u1 - (u1 - u0) * s for s in fractions]
        out.append([tuple(p) for p in c1.call("curve_derivs", crv, us, 0)[:, 0].tolist()])
    return out


def piece_point(pc, s: float) -> tuple[float, float, float]:
    return pieces_points([pc], [s])[0][0]


def to_nurbs(pc) -> tuple:
    """A piece as one exact NURBS piece (the kernel's conversion)"""
    if pc[0] == "nurbs":
        return (pc[0], list(pc[1]))
    ((crv, _), u0, u1, fwd, _, _), = _piece_spans([pc])
    bs, info = c1.call("curve_convert", crv, u0, u1, "bspline", 0.0)
    (pcs,) = c1.call("curve_pieces", [(bs, info["first"], info["last"], fwd)])
    if len(pcs) != 1:
        raise ValueError(f"a {pc[0]} piece converts to {len(pcs)} NURBS pieces")
    return (pcs[0][0], list(pcs[0][1]))


def _is_rational(pts) -> bool:
    w0 = pts[0][3]
    return any(abs(p[3] - w0) > 1e-12 * max(1.0, abs(w0)) for p in pts)


# ---------------------------------------------------------------------------- conics


class Ellipse2D:
    """An ellipse in the XY plane: P(t) = c + cos t * a * e1 + sin t * b * e2, e2 = e1 rotated +90 deg,
    a >= b. ``t0`` -> ``t1`` is the traversed range (t1 < t0 runs clockwise)."""

    __slots__ = ("c", "a", "b", "e1", "e2", "t0", "t1", "z")

    def __init__(self, c, a, b, e1, t0=0.0, t1=TWO_PI, z=0.0):
        self.c, self.a, self.b = (float(c[0]), float(c[1])), float(a), float(b)
        n = math.hypot(e1[0], e1[1])
        self.e1 = (e1[0] / n, e1[1] / n)
        self.e2 = (-self.e1[1], self.e1[0])
        self.t0, self.t1, self.z = t0, t1, z

    def at(self, t: float) -> tuple[float, float, float]:
        ca, sa = math.cos(t) * self.a, math.sin(t) * self.b
        return (self.c[0] + ca * self.e1[0] + sa * self.e2[0], self.c[1] + ca * self.e1[1] + sa * self.e2[1], self.z)

    def param(self, p) -> float:
        dx, dy = p[0] - self.c[0], p[1] - self.c[1]
        return math.atan2((dx * self.e2[0] + dy * self.e2[1]) / self.b, (dx * self.e1[0] + dy * self.e1[1]) / self.a)

    def residual(self, p) -> float:
        dx, dy = p[0] - self.c[0], p[1] - self.c[1]
        u = (dx * self.e1[0] + dy * self.e1[1]) / self.a
        v = (dx * self.e2[0] + dy * self.e2[1]) / self.b
        return abs(math.hypot(u, v) - 1.0) * self.a

    @property
    def rotation(self) -> float:
        """Angle of the major axis from +X (radians)."""
        return math.atan2(self.e1[1], self.e1[0])

    @property
    def closed(self) -> bool:
        return abs(abs(self.t1 - self.t0) - TWO_PI) < 1e-9

    @property
    def ccw(self) -> bool:
        return self.t1 >= self.t0


def fit_ellipse(points: Sequence[Sequence[float]], tol: float) -> Optional[Ellipse2D]:
    """The ellipse through 2D points (least squares conic), or None when they are not on one ellipse
    within tol."""
    P = np.asarray([(p[0], p[1]) for p in points], dtype=float)
    if len(P) < 6:
        return None
    mean = P.mean(axis=0)
    span = float(np.abs(P - mean).max())
    if span < 1e-12:
        return None
    Q = (P - mean) / span
    x, y = Q[:, 0], Q[:, 1]
    D = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    try:
        _, _, vt = np.linalg.svd(D)
    except np.linalg.LinAlgError:
        return None
    A, B, C, Dd, E, F = vt[-1]
    if B * B - 4 * A * C >= -1e-12:
        return None
    M = np.array([[2 * A, B], [B, 2 * C]])
    try:
        x0, y0 = np.linalg.solve(M, [-Dd, -E])
    except np.linalg.LinAlgError:
        return None
    F0 = A * x0 * x0 + B * x0 * y0 + C * y0 * y0 + Dd * x0 + E * y0 + F
    evals, evecs = np.linalg.eigh(np.array([[A, B / 2], [B / 2, C]]))
    if F0 == 0 or any((-F0 / ev) <= 0 for ev in evals):
        return None
    axes = [math.sqrt(-F0 / ev) for ev in evals]
    i = 0 if axes[0] >= axes[1] else 1
    a, b = axes[i] * span, axes[1 - i] * span
    e1 = evecs[:, i]
    ell = Ellipse2D((x0 * span + mean[0], y0 * span + mean[1]), a, b, (float(e1[0]), float(e1[1])))
    if max(ell.residual(p) for p in points) > tol:
        return None
    return ell


def _unwrapped_params(ell: Ellipse2D, pts) -> list[float]:
    ts = [ell.param(pts[0])]
    for p in pts[1:]:
        t = ell.param(p)
        d = (t - ts[-1] + math.pi) % TWO_PI - math.pi
        ts.append(ts[-1] + d)
    return ts


# ---------------------------------------------------------------------------- classification


def _size(points) -> float:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return max(1.0, max(xs) - min(xs), max(ys) - min(ys))


def _samples(pieces, n_per: int = 16) -> list:
    pts = []
    for k, row in enumerate(pieces_points(pieces, [i / n_per for i in range(n_per + 1)])):
        pts.extend(row if k == 0 else row[1:])
    return pts


def _arc_in_xy(pc):
    """('circle', c, r, theta0, sweep) for an arc whose axis is +-Z, else None."""
    v = pc[1]
    c, axis, x, r, a0, a1 = v[0:3], v[3:6], v[6:9], v[9], v[10], v[11]
    n = math.sqrt(sum(a * a for a in axis))
    if n == 0 or abs(abs(axis[2] / n) - 1.0) > 1e-9:
        return None
    s = 1.0 if axis[2] > 0 else -1.0
    p0 = piece_point(pc, 0.0)
    theta0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
    return ("circle", (c[0], c[1], c[2]), float(r), theta0, s * (a1 - a0))


def _ellipse_of(pieces, tol: float):
    """('ellipse', Ellipse2D) when the pieces (arcs / rational quadratics) all lie on one ellipse in XY."""
    pts = _samples(pieces, 24)
    ell = fit_ellipse(pts, tol)
    if ell is None:
        return None
    ts = _unwrapped_params(ell, pts)
    ell.t0, ell.t1 = ts[0], ts[-1]
    ell.z = pts[0][2]
    # a whole turn when the pieces close on themselves (their own ends, to rounding), not when the
    # sampled parameters come within a tolerance of one
    start, end = piece_point(pieces[0], 0.0), piece_point(pieces[-1], 1.0)
    if math.dist(start, end) <= 64 * 2.0**-52 * max(1.0, _size(pts)):
        ell.t1 = ell.t0 + math.copysign(TWO_PI, ell.t1 - ell.t0)
    return ("ellipse", ell)


def classify(edge: Any) -> list:
    """The edge as drawable 2D segments, in its direction:

    ('line', p0, p1) | ('circle', c, r, theta0, sweep) | ('ellipse', Ellipse2D) | ('bspline', piece)

    Points are 3D (z kept so the exporters can report non-planar input)."""
    pieces = edge_pieces(edge)
    if not pieces:
        return []
    size = _size(_samples(pieces, 4))
    tol = 1e-7 * size
    out: list = []
    # a whole-edge conic first: an ellipse stored as several rational pieces is one ellipse
    conic_like = all(k == "arc" or (k == "nurbs" and nurbs_parts((k, v))[0] == 2 and _is_rational(nurbs_parts((k, v))[1]))
                     for k, v in pieces)
    single_xy_arc = len(pieces) == 1 and pieces[0][0] == "arc" and _arc_in_xy(pieces[0]) is not None
    if conic_like and not single_xy_arc:
        hit = _ellipse_of(pieces, tol * 10)
        if hit is not None:
            ell = hit[1]
            if abs(ell.a - ell.b) <= 1e-7 * max(1.0, ell.a):
                p0 = ell.at(ell.t0)
                out.append(("circle", (ell.c[0], ell.c[1], ell.z), (ell.a + ell.b) / 2,
                            math.atan2(p0[1] - ell.c[1], p0[0] - ell.c[0]), ell.t1 - ell.t0))
            else:
                out.append(hit)
            return out
    for pc in pieces:
        k, v = pc
        if k == "line":
            out.append(("line", tuple(v[0:3]), tuple(v[3:6])))
            continue
        if k == "arc":
            hit = _arc_in_xy(pc)
            if hit is not None:
                out.append(hit)
                continue
            nb = to_nurbs(pc)
            e = _ellipse_of([nb], tol)
            if e is not None:
                out.append(e)
            else:
                out.append(("bspline", nb))
            continue
        p, pts, _ = nurbs_parts(pc)
        if p == 1 and len(pts) == 2:
            out.append(("line", tuple(pts[0][:3]), tuple(pts[1][:3])))
            continue
        if p == 2 and _is_rational(pts):
            e = _ellipse_of([pc], tol)
            if e is not None:
                out.append(e)
                continue
        out.append(("bspline", pc))
    return out


# ---------------------------------------------------------------------------- B-spline -> Bezier


def _insert_knot(p: int, H: list, U: list, u: float) -> tuple[list, list]:
    """Boehm insertion of knot u once (homogeneous control points H)."""
    n = len(H) - 1
    k = p
    while k < n and not (U[k] <= u < U[k + 1]):
        k += 1
    newH = []
    for i in range(len(H) + 1):
        if i <= k - p:
            newH.append(H[i])
        elif i > k:
            newH.append(H[i - 1])
        else:
            den = U[i + p] - U[i]
            a = 0.0 if den == 0 else (u - U[i]) / den
            newH.append(tuple((1 - a) * H[i - 1][m] + a * H[i][m] for m in range(4)))
    return newH, U[: k + 1] + [u] + U[k + 1 :]


def bezier_segments(pc) -> list[list[tuple[float, float, float, float]]]:
    """The Bezier segments (control points (x, y, z, w), not homogeneous) of a NURBS piece."""
    p, pts, U = nurbs_parts(pc)
    H = [(x * w, y * w, z * w, w) for x, y, z, w in pts]
    U = list(U)
    lo, hi = U[p], U[len(pts)]
    interior = sorted({u for u in U[p + 1 : len(pts)] if lo < u < hi})
    for u in interior:
        mult = sum(1 for k in U if abs(k - u) <= 1e-14)
        for _ in range(p - mult):
            H, U = _insert_knot(p, H, U, u)
    segs = []
    n_seg = (len(H) - 1) // p
    for s in range(n_seg):
        block = H[s * p : s * p + p + 1]
        if len(block) < p + 1:
            break
        segs.append([(h[0] / h[3], h[1] / h[3], h[2] / h[3], h[3]) for h in block])
    return segs


def _cubic_fit(f, s0: float, s1: float, tol: float, depth: int = 0) -> list[list[tuple[float, float, float]]]:
    """Cubic Beziers approximating f on [s0, s1] (Hermite, subdivided until within tol)."""
    h = (s1 - s0) * 1e-4
    p0, p3 = f(s0), f(s1)

    def deriv(s):
        a, b = max(s0, s - h), min(s1, s + h)
        pa, pb = f(a), f(b)
        return tuple((pb[i] - pa[i]) / (b - a) for i in range(3))

    d0, d1 = deriv(s0), deriv(s1)
    L = (s1 - s0) / 3
    p1 = tuple(p0[i] + d0[i] * L for i in range(3))
    p2 = tuple(p3[i] - d1[i] * L for i in range(3))
    err = 0.0
    for t in (0.2, 0.4, 0.5, 0.6, 0.8):
        q = f(s0 + (s1 - s0) * t)
        mt = 1 - t
        b = tuple(mt ** 3 * p0[i] + 3 * mt * mt * t * p1[i] + 3 * mt * t * t * p2[i] + t ** 3 * p3[i] for i in range(3))
        err = max(err, math.dist(q, b))
    if err <= tol:
        return [[p0, p1, p2, p3]]
    if depth > 12:
        raise ValueError(f"cubic Bezier approximation: {err:.3g} from the curve after 4096 pieces, over the "
                         f"tolerance {tol:.3g}")
    m = (s0 + s1) / 2
    return _cubic_fit(f, s0, m, tol, depth + 1) + _cubic_fit(f, m, s1, tol, depth + 1)


def svg_beziers(pc, reduce: bool = True) -> list[list[tuple[float, float, float]]]:
    """Polynomial Bezier control polygons (degree 1..3) for a B-spline piece. Rational or higher-degree
    segments are approximated by cubics within 1e-6 of the curve's size when ``reduce``; without it they
    raise ValueError (never returned with their weights dropped)."""
    out = []
    size = _size(_samples([pc], 4))
    tol = 1e-6 * size
    for seg in bezier_segments(pc):
        w0 = seg[0][3]
        rational = any(abs(q[3] - w0) > 1e-12 * max(1.0, abs(w0)) for q in seg)
        deg = len(seg) - 1
        if not rational and deg <= 3:
            out.append([q[:3] for q in seg])
        elif not reduce:
            raise ValueError(f"a {'rational' if rational else f'degree {deg}'} B-spline segment has no exact "
                             "polynomial Bezier form of degree 3 or less")
        else:
            ws = [q[3] for q in seg]

            def f(t, seg=seg, ws=ws):
                n = len(seg) - 1
                num = [0.0, 0.0, 0.0]
                den = 0.0
                for i, q in enumerate(seg):
                    b = math.comb(n, i) * (1 - t) ** (n - i) * t ** i * ws[i]
                    den += b
                    for m in range(3):
                        num[m] += b * q[m]
                return (num[0] / den, num[1] / den, num[2] / den)

            out.extend(_cubic_fit(f, 0.0, 1.0, tol))
    return out


# ---------------------------------------------------------------------------- hidden lines


def _view_frame(look_from, look_up):
    z = np.asarray(look_from, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.asarray(look_up, dtype=float)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y, z


def hidden_line_pieces(shapes: list, origin, look_from, look_up, with_hidden: bool = True) -> tuple[list, list]:
    """(visible, hidden): lists of edge piece chains (one piece per chain) of the shapes (ICadKernel handles)
    seen from look_from, in the drawing plane of upstream's Drawing (x = look_up x look_from, y up, origin at
    the projection origin, z = 0). Visible: sharp edges, smooth (tangent) edges and silhouettes; hidden: sharp
    edges and silhouettes (as OCCT's HLRBRep_HLRToShape V/Rg1LineV/OutLineV and H/OutLineH compounds)."""
    _x, y, z = _view_frame(look_from, look_up)
    if not shapes:
        return [], []
    try:
        d = _bridge.NK().hidden_lines(shapes, tuple(float(c) for c in -z), tuple(float(c) for c in y),
                                      tuple(float(c) for c in origin), True)
    except _bridge.KernelError as e:
        raise _bridge.refused("Drawing (hidden-line removal)", e) from None
    if d["unsupported"]:
        raise _bridge.unsupported(f"Drawing: the active kernel could not draw {list(d['unsupported'])[:3]}")
    vis, cov, kind, tan = (d[k].tolist() for k in ("visible", "covered", "kind", "tangent"))
    visible, hidden = [], []
    for i, pc in enumerate(d["curves"]):
        smooth = kind[i] != 1 and tan[i]
        if cov[i] and not vis[i]:
            continue  # a hidden piece lying on a visible one
        if not vis[i] and (smooth or not with_hidden):
            continue
        (visible if vis[i] else hidden).append([pc])
    return visible, hidden
