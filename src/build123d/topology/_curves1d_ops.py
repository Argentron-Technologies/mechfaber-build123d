"""
Queries on the curves of ``_curves1d``, each one kernel call (ICadKernel, step 6b-curves): arc length
and the parameter at a length, the nearest point, curve / curve intersections, deflection sampling,
Frenet frames, approximation by B-splines, and line / circle fits.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from ._curves1d import BSpline, Crv, _t, call, wrap


def length(c: Crv, a: float, b: float) -> float:
    """Signed length of c from a to b"""
    return call("curve_lengths", c.h, a, [b])[0]


class Abscissa:
    """Arc length along c over [a, b]: the total, the length to a parameter, the parameter at a length"""

    __slots__ = ("c", "a", "b", "_total")

    def __init__(self, c: Crv, a: float, b: float):
        self.c, self.a, self.b = c, a, b
        self._total = None

    @property
    def total(self) -> float:
        if self._total is None:
            self._total = length(self.c, self.a, self.b)
        return self._total

    def length_to(self, u: float) -> float:
        """Length from a to u"""
        return length(self.c, self.a, u)

    def param_at(self, s: float) -> float:
        """Parameter at length s from a (beyond [a, b]: extrapolated)"""
        return call("curve_params_at_lengths", self.c.h, self.a, self.b, [s])[0]


def nearest(c: Crv, p, lo: float, hi: float, samples: int = 0):  # pylint: disable=unused-argument
    """(parameter, distance) of the point of c on [lo, hi] nearest to p"""
    (_, u, d), = call("curve_nearest", [(c.h, lo, hi, True)], [_t(p)])
    return u, d


def _newton_project(c: Crv, p, u, lo, hi, iters=40):  # pylint: disable=unused-argument
    """Newton's projection of p onto c on [lo, hi], from parameter u"""
    return call("curve_project_from", c.h, lo, hi, [_t(p)], [u])[0]


def deflection_params(c: Crv, a: float, b: float, defl: float, quasi: bool = False) -> list:
    """Parameters from a to b such that the polygon through the points stays within defl of c"""
    return [u for _, u in call("curve_deflection", [(c.h, a, b, True)], defl, quasi)]


def frenet(c: Crv, u: float):
    """(T, N, None): the Frenet frame's tangent and normal at u (the binormal is not computed)"""
    (_, t, n), = call("curve_frames", (c.h, c.first(), c.last(), True), [u], "frenet").tolist()
    return tuple(t), tuple(n), None


def curve_intersections(c1, a1, b1, c2, a2, b2, tol=1e-7, same=False):
    """[(u, v, point)] where c1 on [a1, b1] meets c2 on [a2, b2] (crossings and touches); with same, the
    self-intersections of c1"""
    return call("curve_intersections", (c1.h, a1, b1, True), (c2.h, a2, b2, True), tol, same)


def line_circle_2d(o, d, cen, r):
    """Parameters t along the (unit) line o + t d meeting the circle (in their common plane)"""
    return call("line_circle_params", _t(o), _t(d), _t(cen), float(r))


def approximate_curve(c: Crv, a: float, b: float, tol: float = 1e-7) -> BSpline:
    """A cubic B-spline with the same parameter as c over [a, b], within tol of it (refused otherwise)"""
    return wrap(call("curve_convert", c.h, a, b, "approximate", float(tol)))


def fit_line(pts, tol):
    """(start, unit direction) of a line through the points within tol, else None"""
    d = call("curve_fit", [_t(p) for p in pts], float(tol), "line")
    return None if d is None else (d["o"], d["d"])


def fit_circle(pts, tol):
    """(centre, normal, radius) of a circle through pts within tol, else None"""
    d = call("curve_fit", [_t(p) for p in pts], float(tol), "circle")
    return None if d is None else (d["o"], d["z"], d["r"])
