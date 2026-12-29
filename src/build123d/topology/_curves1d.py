"""
Curves with their native parameter, as handles on the active kernel (ICadKernel, step 6b-curves).

build123d's 1D API is defined in terms of a curve's native parameter (``param_at``, ``geom_adaptor``,
``trim`` on the curve range, ...) and of the kind of curve (``geom_type``: LINE, CIRCLE, ELLIPSE,
HYPERBOLA, PARABOLA, BEZIER, BSPLINE, OFFSET). Each class below is a handle to a kernel curve with
that parameterisation (mfcad_kernel's curves6b.rs documents them):

    Line       P(u) = O + u D                                    u in (-inf, inf)
    Circle     P(u) = O + R (cos u X + sin u Y)                  period 2 pi
    Ellipse    P(u) = O + A cos u X + B sin u Y                  period 2 pi (A >= B)
    Hyperbola  P(u) = O + A cosh u X + B sinh u Y                u in (-inf, inf)
    Parabola   P(u) = O + u^2 / (4 F) X + u Y                    u in (-inf, inf)
    BSpline    rational or not, clamped or periodic, distinct knots + multiplicities
    Bezier     u in [0, 1]
    Offset     P(u) = C(u) + d (C'(u) x V) / |C'(u) x V|
    Helix      on a cylinder or cone, parameter = length along the unrolled line (reported as BSPLINE)

Nothing is computed here: every value comes from the kernel (``_native.curve_*``); a curve's
definition (frame, radii, poles...) is read once, when the kernel hands the curve over.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

INF = float("inf")
TWO_PI = 2.0 * math.pi


def K():
    """The active kernel's ICadKernel instance"""
    from . import _bridge

    return _bridge.NK()


class CurveError(KernelError, ValueError):
    """A kernel refusal of a curve operation (a ValueError too, as build123d's curve errors are)"""


def call(fn, *args, **kw):
    """_native.<fn>(kernel, *args) with the kernel's refusal raised as CurveError"""
    try:
        return getattr(_native, fn)(K(), *args, **kw)
    except CurveError:
        raise
    except KernelError as e:
        raise CurveError(e.code, e.message, kernel_code=e.kernel_code, kernel_id=e.kernel_id,
                         remedy=e.remedy) from None


def _t(p) -> tuple:
    return (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)


# ----------------------------------------------------------------------------- vectors
# Plain tuple arithmetic kept for the callers outside the curve code that pack kernel arguments
# with it (constrained_lines, _project); the curve code itself uses none of it.

def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    if n == 0.0:
        raise ValueError("zero vector has no direction")
    return (a[0] / n, a[1] / n, a[2] / n)


def dist(a, b):
    return norm(sub(a, b))


# ----------------------------------------------------------------------------- curves

class Crv:
    """A kernel curve with its native parameterisation"""

    __slots__ = ("h", "_i")
    kind = "OTHER"

    @classmethod
    def _of(cls, h, info) -> "Crv":
        c = object.__new__(cls)
        c.h, c._i = h, info
        return c

    def _init(self, **definition) -> None:
        self.h, self._i = call("curve_make", definition)

    def __getattr__(self, name):
        try:
            i = object.__getattribute__(self, "_i")
        except AttributeError:
            raise AttributeError(name) from None
        if name == "basis" and "basis" in i:
            return wrap(i["basis"])
        try:
            return i[name]
        except KeyError:
            raise AttributeError(name) from None

    def __reduce__(self):
        return (_rebuild, (self.definition(),))

    def definition(self) -> dict:
        d = {k: v for k, v in self._i.items() if k not in ("first", "last", "period", "continuity", "kind")}
        if "basis" in d:
            d["basis"] = wrap(d["basis"])
        return d

    # ---- values
    def first(self) -> float:
        return self._i["first"]

    def last(self) -> float:
        return self._i["last"]

    def continuity(self) -> int:
        return self._i["continuity"]

    def ev(self, params, order: int = 0):
        """Points and derivatives at the parameters: array (n, order + 1, 3)"""
        return call("curve_derivs", self.h, params, order)

    def d0(self, u: float) -> tuple:
        return tuple(self.ev([u], 0)[0, 0].tolist())

    def dn(self, u: float, n: int) -> list:
        return [tuple(r) for r in self.ev([u], n)[0].tolist()]

    # ---- new curves
    def reversed(self) -> "Crv":
        return self.reversed_with([])[0]

    def reversed_with(self, params) -> tuple:
        """(the reversed curve, params on it)"""
        c, ps = call("curve_reverse", self.h, list(params))
        return wrap(c), ps

    def rev_param(self, u: float) -> float:
        return self.reversed_with([u])[1][0]

    def transformed(self, m) -> "Crv":
        """The curve transformed by m (3x4 / 4x4, column vectors)"""
        return self.transformed_span(m, self.first(), self.last())[0]

    def transformed_span(self, m, u0: float, u1: float) -> tuple:
        """(curve, u0, u1): the stretch [u0, u1] transformed by m and its range on the result"""
        c, a, b = call("curve_transform", self.h, m, u0, u1)
        return wrap(c), a, b

    def to_bspline(self, u0: float, u1: float) -> "BSpline":
        return wrap(call("curve_convert", self.h, u0, u1, "bspline"))

    def angle_of(self, p) -> float:
        return call("curve_param_of", self.h, [_t(p)])[0]

    def parameter(self, p) -> float:
        return call("curve_param_of", self.h, [_t(p)])[0]


def _rebuild(definition):
    d = dict(definition)
    if "basis" in d:
        d["basis"] = d["basis"].h
    return wrap(call("curve_make", d))


class Line(Crv):
    kind = "LINE"

    def __init__(self, o, d):  # pylint: disable=super-init-not-called
        self._init(type="line", o=_t(o), d=_t(d))


class Circle(Crv):
    kind = "CIRCLE"

    def __init__(self, o, z, x, r):  # pylint: disable=super-init-not-called
        self._init(type="circle", o=_t(o), z=_t(z), x=_t(x), r=float(r))


class Ellipse(Crv):
    kind = "ELLIPSE"

    def __init__(self, o, z, x, a, b):  # pylint: disable=super-init-not-called
        self._init(type="ellipse", o=_t(o), z=_t(z), x=_t(x), a=float(a), b=float(b))


class Hyperbola(Crv):
    kind = "HYPERBOLA"

    def __init__(self, o, z, x, a, b):  # pylint: disable=super-init-not-called
        self._init(type="hyperbola", o=_t(o), z=_t(z), x=_t(x), a=float(a), b=float(b))


class Parabola(Crv):
    kind = "PARABOLA"

    def __init__(self, o, z, x, f):  # pylint: disable=super-init-not-called
        self._init(type="parabola", o=_t(o), z=_t(z), x=_t(x), f=float(f))


class BSpline(Crv):
    """A B-spline curve: degree, poles, optional weights, distinct knots with multiplicities"""

    kind = "BSPLINE"

    def __init__(self, degree, poles, weights, knots, mults, periodic=False):  # pylint: disable=super-init-not-called
        self._init(type="bspline", p=int(degree), poles=[_t(q) for q in poles],
                   weights=None if weights is None else [float(w) for w in weights],
                   knots=[float(k) for k in knots], mults=[int(m) for m in mults], periodic=bool(periodic))

    def segment(self, u0: float, u1: float) -> "BSpline":
        """The stretch [u0, u1] as a clamped B-spline with the same parameter"""
        return wrap(call("curve_convert", self.h, u0, u1, "segment"))

    def unperiodic(self) -> "BSpline":
        """The same curve as a plain (not Bezier, not periodic) clamped B-spline"""
        return wrap(call("curve_convert", self.h, self.first(), self.last(), "unperiodic"))

    def elevated(self, degree: int) -> "BSpline":
        return wrap(call("curve_convert", self.h, self.first(), self.last(), "elevate", float(degree)))


class Bezier(BSpline):
    kind = "BEZIER"

    def __init__(self, poles, weights=None):  # pylint: disable=super-init-not-called
        self._init(type="bezier", poles=[_t(q) for q in poles],
                   weights=None if weights is None else [float(w) for w in weights])


class Offset(Crv):
    """An offset of a basis curve in the plane normal to `v`"""

    kind = "OFFSET"

    def __init__(self, basis: Crv, d: float, v):  # pylint: disable=super-init-not-called
        self._init(type="offset", basis=basis.h, d=float(d), v=_t(v))


# a helix has no exact NURBS form: its B-spline stands in within this distance (mm)
HELIX_TOL = 1e-7


class Helix(Crv):
    """A helix on a cylinder (angle 0) or cone, reported as a BSPLINE; its frame's y follows
    from z and x"""

    kind = "BSPLINE"

    def __init__(self, o, z, x, r, angle, dx, dy, t1):  # pylint: disable=super-init-not-called
        self._init(type="helix", o=_t(o), x=_t(x), z=_t(z), y=(0.0, 0.0, 0.0), r=float(r), a=float(angle),
                   dx=float(dx), dy=float(dy), t1=float(t1))


_CLASSES = {"line": Line, "circle": Circle, "ellipse": Ellipse, "hyperbola": Hyperbola, "parabola": Parabola,
            "bspline": BSpline, "bezier": Bezier, "offset": Offset, "helix": Helix}


def wrap(pair) -> Crv:
    """The handle class for a (kernel curve, info) pair"""
    h, info = pair
    return _CLASSES[info["type"]]._of(h, info)


# ----------------------------------------------------------------------------- kernel pieces

def to_pieces(c: Crv, u0: float, u1: float) -> list:
    """Kernel curve pieces for the stretch [u0, u1] (u0 < u1) of c, running with u"""
    return call("curve_pieces", [(c.h, u0, u1, True)])[0]


def from_piece(piece):
    """(curve, u0, u1) for one kernel curve piece, running as the piece runs"""
    (c, u0, u1, *_), = call("curve_spans_from_pieces", [[piece]], [True])
    return wrap(c), u0, u1
