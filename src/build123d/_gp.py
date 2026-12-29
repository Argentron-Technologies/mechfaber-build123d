"""
Pure-Python stand-ins for the handful of OCCT ``gp`` / ``TopLoc`` / ``Bnd`` value classes that
build123d's geometry layer (Vector, Axis, Location, Plane, Matrix, BoundBox) is written against.

This is linear algebra only: points, directions, axes, rigid / similarity / affine transforms,
quaternions and axis-aligned boxes. No topology and no kernel algorithm lives here; the B-rep work
goes through cadkernel (see build123d.topology). Keeping these names lets geometry.py stay close to
upstream build123d, so the fork remains easy to diff and rebase.

Semantics follow OCCT's documented behaviour (gp_Trsf keeps a scale factor apart from a proper
rotation; a mirror has a negative scale; gp_Ax2 picks an X direction the same way OCCT does).

This file is licensed under the LGPL 2.1 (LICENSE-LGPL-2.1.txt), unlike the rest of the package. Its rotation
code is translated to Python from Open CASCADE Technology (gp_Quaternion), Copyright (c) OPEN CASCADE SAS and
contributors; changed by Argentron Technologies, 2026.
"""

from __future__ import annotations

import enum
import math
from typing import Iterable, Sequence

_EPS = 1e-16


# ----------------------------------------------------------------------------- vectors

class gp_XYZ:
    __slots__ = ("_x", "_y", "_z")

    def __init__(self, *args):
        if not args:
            x = y = z = 0.0
        elif len(args) == 1:
            a = args[0]
            if isinstance(a, gp_XYZ):
                x, y, z = a._x, a._y, a._z
            else:
                x, y, z = a
        else:
            x, y, z = args[:3]
        self._x, self._y, self._z = float(x), float(y), float(z)

    def _new(self, x, y, z):
        # a direction's sums and products are vectors (they may be null)
        return (gp_Vec if type(self) is gp_Dir else type(self))(x, y, z)

    # access
    def X(self):
        return self._x

    def Y(self):
        return self._y

    def Z(self):
        return self._z

    def Coord(self, *args):
        if args:
            return (self._x, self._y, self._z)[args[0] - 1]
        return self._x, self._y, self._z

    def SetX(self, v):
        self._x = float(v)

    def SetY(self, v):
        self._y = float(v)

    def SetZ(self, v):
        self._z = float(v)

    def SetCoord(self, x, y, z):
        self._x, self._y, self._z = float(x), float(y), float(z)

    def XYZ(self):
        return gp_XYZ(self._x, self._y, self._z)

    def tup(self):
        return (self._x, self._y, self._z)

    # algebra
    def Magnitude(self):
        return math.sqrt(self._x * self._x + self._y * self._y + self._z * self._z)

    def SquareMagnitude(self):
        return self._x * self._x + self._y * self._y + self._z * self._z

    def Modulus(self):
        return self.Magnitude()

    def Crossed(self, o):
        return self._new(self._y * o._z - self._z * o._y, self._z * o._x - self._x * o._z,
                         self._x * o._y - self._y * o._x)

    def Dot(self, o):
        return self._x * o._x + self._y * o._y + self._z * o._z

    def Added(self, o):
        return self._new(self._x + o._x, self._y + o._y, self._z + o._z)

    def Subtracted(self, o):
        return self._new(self._x - o._x, self._y - o._y, self._z - o._z)

    def Multiplied(self, s):
        return self._new(self._x * s, self._y * s, self._z * s)

    def Divided(self, s):
        return self._new(self._x / s, self._y / s, self._z / s)

    def Reversed(self):
        return type(self)(-self._x, -self._y, -self._z)

    def Normalized(self):
        m = self.Magnitude()
        if m <= _EPS:
            raise ValueError("Cannot normalize a null vector")
        return type(self)(self._x / m, self._y / m, self._z / m)

    def Normalize(self):
        n = self.Normalized()
        self._x, self._y, self._z = n._x, n._y, n._z

    def Angle(self, o):
        a, b = self.Magnitude(), o.Magnitude()
        if a <= _EPS or b <= _EPS:
            raise ValueError("Angle with a null vector")
        c = self.Crossed(o).Magnitude()
        return math.atan2(c, self.Dot(o))

    def AngleWithRef(self, o, ref):
        ang = self.Angle(o)
        cr = self.Crossed(o)
        if cr.Dot(ref) < 0:
            ang = -ang
        return ang

    def IsParallel(self, o, ang_tol):
        a = self.Angle(o)
        return a <= ang_tol or math.pi - a <= ang_tol

    def IsOpposite(self, o, ang_tol):
        return math.pi - self.Angle(o) <= ang_tol

    def IsNormal(self, o, ang_tol):
        return abs(math.pi / 2 - self.Angle(o)) <= ang_tol

    def IsEqual(self, o, lin_tol, ang_tol=None):
        return self.Subtracted(o).Magnitude() <= lin_tol

    def Distance(self, o):
        return self.Subtracted(o).Magnitude()

    def SquareDistance(self, o):
        return self.Subtracted(o).SquareMagnitude()

    def Rotated(self, ax1, angle):
        t = gp_Trsf()
        t.SetRotation(ax1, angle)
        return self.Transformed(t)

    def Transformed(self, t):
        if isinstance(self, (gp_Vec, gp_Dir)):
            x, y, z = t._apply_vec(self.tup())
        else:
            x, y, z = t._apply_point(self.tup())
        return type(self)(x, y, z)

    def Transform(self, t):
        n = self.Transformed(t)
        self._x, self._y, self._z = n._x, n._y, n._z

    def __mul__(self, s):
        return self.Multiplied(s)

    def __add__(self, o):
        return self.Added(o)

    def __sub__(self, o):
        return self.Subtracted(o)

    def __repr__(self):
        return f"{type(self).__name__}({self._x}, {self._y}, {self._z})"


class gp_Vec(gp_XYZ):
    __slots__ = ()

    def __init__(self, *args):
        if len(args) == 2 and isinstance(args[0], gp_XYZ) and isinstance(args[1], gp_XYZ):
            a, b = args
            super().__init__(b._x - a._x, b._y - a._y, b._z - a._z)
        else:
            super().__init__(*args)


class gp_Pnt(gp_XYZ):
    __slots__ = ()


class gp_Dir(gp_XYZ):
    __slots__ = ()

    def __init__(self, *args):
        super().__init__(*args)
        m = self.Magnitude()
        if m <= 1e-12:
            raise ValueError("gp_Dir: null direction")
        self._x, self._y, self._z = self._x / m, self._y / m, self._z / m


class gp_Mat:
    """3x3 matrix, rows."""

    __slots__ = ("m",)

    def __init__(self, rows=None):
        self.m = [list(r) for r in rows] if rows is not None else [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]

    def Value(self, i, j):
        return self.m[i - 1][j - 1]


# ----------------------------------------------------------------------------- axes

def _auto_x(n):
    a, b, c = n
    aa, bb, cc = abs(a), abs(b), abs(c)
    if bb <= aa and bb <= cc:
        d = (-c, 0.0, a) if aa > cc else (c, 0.0, -a)
    elif aa <= bb and aa <= cc:
        d = (0.0, -c, b) if bb > cc else (0.0, c, -b)
    else:
        d = (-b, a, 0.0) if aa > bb else (b, -a, 0.0)
    return gp_Dir(*d)


class gp_Ax1:
    __slots__ = ("_loc", "_dir")

    def __init__(self, p=None, d=None):
        self._loc = gp_Pnt(p) if p is not None else gp_Pnt(0, 0, 0)
        self._dir = gp_Dir(d) if d is not None else gp_Dir(0, 0, 1)

    def Location(self):
        return gp_Pnt(self._loc)

    def Direction(self):
        return gp_Dir(self._dir)

    def SetLocation(self, p):
        self._loc = gp_Pnt(p)

    def SetDirection(self, d):
        self._dir = gp_Dir(d)

    def Reversed(self):
        return gp_Ax1(self._loc, self._dir.Reversed())

    def Transformed(self, t):
        return gp_Ax1(self._loc.Transformed(t), gp_Dir(*t._apply_vec(self._dir.tup())))

    def Angle(self, o):
        return self._dir.Angle(o._dir)

    def IsParallel(self, o, ang):
        return self._dir.IsParallel(o._dir, ang)

    def IsOpposite(self, o, ang):
        return self._dir.IsOpposite(o._dir, ang)

    def IsNormal(self, o, ang):
        return self._dir.IsNormal(o._dir, ang)

    def IsCoaxial(self, o, ang, lin):
        if not self._dir.IsParallel(o._dir, ang):
            return False
        # distance of each origin to the other line
        def dl(p, ax):
            v = p.Subtracted(ax._loc)
            return gp_Vec(v).Crossed(gp_Vec(ax._dir)).Magnitude()
        return dl(o._loc, self) <= lin and dl(self._loc, o) <= lin


class gp_Ax2:
    __slots__ = ("_loc", "_z", "_x")

    def __init__(self, p=None, n=None, vx=None):
        self._loc = gp_Pnt(p) if p is not None else gp_Pnt(0, 0, 0)
        self._z = gp_Dir(n) if n is not None else gp_Dir(0, 0, 1)
        if vx is None:
            self._x = _auto_x(self._z.tup())
        else:
            vx = gp_Vec(vx)
            zz = gp_Vec(self._z)
            x = zz.Crossed(vx.Crossed(zz))
            self._x = gp_Dir(x)

    def Location(self):
        return gp_Pnt(self._loc)

    def Direction(self):
        return gp_Dir(self._z)

    def XDirection(self):
        return gp_Dir(self._x)

    def YDirection(self):
        return gp_Dir(gp_Vec(self._z).Crossed(gp_Vec(self._x)))

    def Axis(self):
        return gp_Ax1(self._loc, self._z)

    def SetXDirection(self, vx):  # additive (parity-a-curves): Plane.x_dir setter
        zz = gp_Vec(self._z)
        self._x = gp_Dir(zz.Crossed(gp_Vec(vx).Crossed(zz)))

    def SetYDirection(self, vy):  # Plane.y_dir setter: X = Vy ^ Z, as OCCT's gp_Ax2
        self._x = gp_Dir(gp_Vec(vy).Crossed(gp_Vec(self._z)))


class gp_Ax3:
    """A coordinate system; may be left-handed (Y = -(Z x X))."""

    __slots__ = ("_loc", "_z", "_x", "_y")

    def __init__(self, *args):
        if not args:
            self._loc, self._z, self._x = gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)
            self._y = gp_Dir(0, 1, 0)
            return
        if len(args) == 1 and isinstance(args[0], (gp_Ax2, gp_Ax3)):
            a = args[0]
            self._loc, self._z, self._x = gp_Pnt(a._loc), gp_Dir(a._z), gp_Dir(a._x)
            self._y = gp_Dir(a.YDirection())
            return
        ax2 = gp_Ax2(*args)
        self._loc, self._z, self._x = ax2._loc, ax2._z, ax2._x
        self._y = ax2.YDirection()

    def Location(self):
        return gp_Pnt(self._loc)

    def Direction(self):
        return gp_Dir(self._z)

    def XDirection(self):
        return gp_Dir(self._x)

    def YDirection(self):
        return gp_Dir(self._y)

    def Axis(self):
        return gp_Ax1(self._loc, self._z)

    def Ax2(self):
        return gp_Ax2(self._loc, self._z, self._x)

    def Direct(self):
        return gp_Vec(self._z).Crossed(gp_Vec(self._x)).Dot(gp_Vec(self._y)) > 0

    def SetLocation(self, p):
        self._loc = gp_Pnt(p)

    def SetDirection(self, d):
        a = gp_Ax2(self._loc, d, self._x)
        self._z, self._x = a._z, a._x
        self._y = a.YDirection()

    def SetXDirection(self, vx):
        a = gp_Ax2(self._loc, self._z, vx)
        self._x = a._x
        self._y = a.YDirection()

    def SetYDirection(self, vy):
        x = gp_Vec(vy).Crossed(gp_Vec(self._z))
        self.SetXDirection(x)

    def _matrix(self):
        """local -> global, 3x4 rows"""
        x, y, z, o = self._x.tup(), self._y.tup(), self._z.tup(), self._loc.tup()
        return [[x[0], y[0], z[0], o[0]], [x[1], y[1], z[1], o[1]], [x[2], y[2], z[2], o[2]]]

    def Transformed(self, t):
        r = gp_Ax3()
        r._loc = self._loc.Transformed(t)
        r._z = gp_Dir(*t._apply_vec(self._z.tup()))
        r._x = gp_Dir(*t._apply_vec(self._x.tup()))
        r._y = gp_Dir(*t._apply_vec(self._y.tup()))
        if t.ScaleFactor() < 0:
            r._z, r._x, r._y = r._z.Reversed(), r._x.Reversed(), r._y.Reversed()
        return r


class gp_Lin:
    __slots__ = ("_ax",)

    def __init__(self, p, d):
        self._ax = gp_Ax1(p, d)

    def Position(self):
        return self._ax

    def Location(self):
        return self._ax.Location()

    def Direction(self):
        return self._ax.Direction()


class gp_Pln:
    __slots__ = ("_pos",)

    def __init__(self, *args):
        if not args:
            self._pos = gp_Ax3()
        elif len(args) == 1:
            self._pos = gp_Ax3(args[0])
        else:
            self._pos = gp_Ax3(args[0], args[1])

    def Position(self):
        return gp_Ax3(self._pos)

    def SetPosition(self, a):
        self._pos = gp_Ax3(a)

    def Location(self):
        return self._pos.Location()

    def SetLocation(self, p):
        self._pos.SetLocation(p)

    def Axis(self):
        return self._pos.Axis()

    def XAxis(self):
        return gp_Ax1(self._pos._loc, self._pos._x)

    def YAxis(self):
        return gp_Ax1(self._pos._loc, self._pos._y)

    def Distance(self, p):
        v = gp_Vec(p.Subtracted(self._pos._loc))
        return abs(v.Dot(gp_Vec(self._pos._z)))

    def Contains(self, obj, lin_tol, ang_tol=None):
        if isinstance(obj, gp_Lin):
            ax = obj.Position()
            return (self.Distance(ax.Location()) <= lin_tol
                    and abs(gp_Vec(ax.Direction()).Dot(gp_Vec(self._pos._z))) <= math.sin(ang_tol or 1e-9) + 1e-12)
        return self.Distance(obj) <= lin_tol

    def Transformed(self, t):
        return gp_Pln(self._pos.Transformed(t))


# ----------------------------------------------------------------------------- quaternions

class gp_EulerSequence(enum.Enum):
    gp_Intrinsic_XYZ = "XYZ"
    gp_Intrinsic_XZY = "XZY"
    gp_Intrinsic_YZX = "YZX"
    gp_Intrinsic_YXZ = "YXZ"
    gp_Intrinsic_ZXY = "ZXY"
    gp_Intrinsic_ZYX = "ZYX"
    gp_Intrinsic_XYX = "XYX"
    gp_Intrinsic_XZX = "XZX"
    gp_Intrinsic_YZY = "YZY"
    gp_Intrinsic_YXY = "YXY"
    gp_Intrinsic_ZXZ = "ZXZ"
    gp_Intrinsic_ZYZ = "ZYZ"
    gp_Extrinsic_XYZ = "xyz"
    gp_Extrinsic_XZY = "xzy"
    gp_Extrinsic_YZX = "yzx"
    gp_Extrinsic_YXZ = "yxz"
    gp_Extrinsic_ZXY = "zxy"
    gp_Extrinsic_ZYX = "zyx"
    gp_Extrinsic_XYX = "xyx"
    gp_Extrinsic_XZX = "xzx"
    gp_Extrinsic_YZY = "yzy"
    gp_Extrinsic_YXY = "yxy"
    gp_Extrinsic_ZXZ = "zxz"
    gp_Extrinsic_ZYZ = "zyz"


_SQRT_HALF = math.sqrt(0.5)


def _sin_cos(t):
    """sin and cos of a half angle, a quarter turn's (pi / 4) equal on every platform: the maths libraries of
    macOS and Linux give them one last digit apart, and a quarter turn's matrix is then off 0 and 1 (Windows'
    gives both as this)"""
    if abs(t) == math.pi / 4:
        return math.copysign(_SQRT_HALF, t), _SQRT_HALF
    return math.sin(t), math.cos(t)


def _axis_quat(axis, angle):
    s, c = _sin_cos(angle / 2)
    return (axis[0] * s, axis[1] * s, axis[2] * s, c)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


_AX = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


# OCCT's translateEulerSequence: (first axis 1..3, odd, two axes, extrinsic); an intrinsic sequence is the
# extrinsic one with the elemental rotations in reverse order
_EULER_PARAMS = {
    "xyz": (1, False, False, True), "xzy": (1, True, False, True), "yzx": (2, False, False, True),
    "yxz": (2, True, False, True), "zxy": (3, False, False, True), "zyx": (3, True, False, True),
    "XYZ": (3, True, False, False), "XZY": (2, False, False, False), "YZX": (1, True, False, False),
    "YXZ": (3, False, False, False), "ZXY": (2, True, False, False), "ZYX": (1, False, False, False),
    "xyx": (1, False, True, True), "xzx": (1, True, True, True), "yzy": (2, False, True, True),
    "yxy": (2, True, True, True), "zxz": (3, False, True, True), "zyz": (3, True, True, True),
    "XYX": (1, False, True, False), "XZX": (1, True, True, False), "YZY": (2, False, True, False),
    "YXY": (2, True, True, False), "ZXZ": (3, False, True, False), "ZYZ": (3, True, True, False),
}


class gp_Quaternion:
    __slots__ = ("x", "y", "z", "w")

    def __init__(self, *args):
        if not args:
            self.x = self.y = self.z = 0.0
            self.w = 1.0
        elif len(args) == 4:
            self.x, self.y, self.z, self.w = (float(a) for a in args)
        elif len(args) == 2 and isinstance(args[0], (gp_Vec, gp_Dir, gp_XYZ)):
            ax = gp_Dir(args[0]).tup()
            self.x, self.y, self.z, self.w = _axis_quat(ax, args[1])
        elif len(args) == 1 and isinstance(args[0], gp_Mat):
            self._from_matrix(args[0].m)
        else:
            raise TypeError("gp_Quaternion: unsupported arguments")

    def X(self):
        return self.x

    def Y(self):
        return self.y

    def Z(self):
        return self.z

    def W(self):
        return self.w

    def _from_matrix(self, m):
        tr = m[0][0] + m[1][1] + m[2][2]
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2
            w, x = 0.25 * s, (m[2][1] - m[1][2]) / s
            y, z = (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
        elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
            s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
            w, x = (m[2][1] - m[1][2]) / s, 0.25 * s
            y, z = (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
        elif m[1][1] > m[2][2]:
            s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
            w, x = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s
            y, z = 0.25 * s, (m[1][2] + m[2][1]) / s
        else:
            s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
            w, x = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s
            y, z = (m[1][2] + m[2][1]) / s, 0.25 * s
        n = math.sqrt(w * w + x * x + y * y + z * z)
        self.x, self.y, self.z, self.w = x / n, y / n, z / n, w / n

    def GetRotationAngle(self):
        """The angle of the rotation, in [-pi, pi] (OCCT gp_Quaternion::GetRotationAngle)"""
        vl = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if self.w < 0.0:
            return 2.0 * math.atan2(-vl, -self.w)
        return 2.0 * math.atan2(vl, self.w)

    def GetMatrix(self):
        """OCCT's gp_Quaternion::GetMatrix, operation for operation: scaled by 2 / |q|^2 (a quaternion off
        unit length still gives a rotation), so a quarter turn gives entries of exactly 0 and 1"""
        x, y, z, w = self.x, self.y, self.z, self.w
        s = 2.0 / (x * x + y * y + z * z + w * w)
        x2, y2, z2 = x * s, y * s, z * s
        xx, xy, xz = x * x2, x * y2, x * z2
        yy, yz, zz = y * y2, y * z2, z * z2
        wx, wy, wz = w * x2, w * y2, w * z2
        return gp_Mat([[1.0 - (yy + zz), xy - wz, xz + wy],
                       [xy + wz, 1.0 - (xx + zz), yz - wx],
                       [xz - wy, yz + wx, 1.0 - (xx + yy)]])

    def SetEulerAngles(self, seq, a, b, c):
        """OCCT's gp_Quaternion::SetEulerAngles, operation for operation"""
        ax1, odd, two, extrinsic = _EULER_PARAMS[seq.value]
        i = ax1
        j = 1 + (i + (1 if odd else 0)) % 3
        k = 1 + (i + (0 if odd else 1)) % 3
        if not extrinsic:
            a, c = c, a
        if odd:
            b = -b
        ti, tj, th = 0.5 * a, 0.5 * b, 0.5 * c
        (si, ci), (sj, cj), (sh, ch) = _sin_cos(ti), _sin_cos(tj), _sin_cos(th)
        cc, cs, sc, ss = ci * ch, ci * sh, si * ch, si * sh
        v = [0.0, 0.0, 0.0, 0.0]  # w, x, y, z
        if two:
            v[i] = cj * (cs + sc)
            v[j] = sj * (cc + ss)
            v[k] = sj * (cs - sc)
            v[0] = cj * (cc - ss)
        else:
            v[i] = cj * sc - sj * cs
            v[j] = cj * ss + sj * cc
            v[k] = cj * cs - sj * sc
            v[0] = cj * cc + sj * ss
        if odd:
            v[j] = -v[j]
        self.x, self.y, self.z, self.w = v[1], v[2], v[3], v[0]

    def GetEulerAngles(self, seq):
        """OCCT's gp_Quaternion::GetEulerAngles (Shoemake's matrix method), gimbal lock included: there the
        third angle is 0 and the first takes the whole turn, as OCCT reports it"""
        M = self.GetMatrix().m
        ax1, odd, two, extrinsic = _EULER_PARAMS[seq.value]
        i = ax1 - 1
        j = (i + 1 + odd) % 3
        k = (i + 2 - odd) % 3
        eps = 16 * 2.220446049250313e-16
        if two:
            sy = math.sqrt(M[i][j] ** 2 + M[i][k] ** 2)
            if sy > eps:
                alpha = math.atan2(M[i][j], M[i][k])
                gamma = math.atan2(M[j][i], -M[k][i])
            else:
                alpha = math.atan2(-M[j][k], M[j][j])
                gamma = 0.0
            beta = math.atan2(sy, M[i][i])
        else:
            cy = math.sqrt(M[i][i] ** 2 + M[j][i] ** 2)
            if cy > eps:
                alpha = math.atan2(M[k][j], M[k][k])
                gamma = math.atan2(M[j][i], M[i][i])
            else:
                alpha = math.atan2(-M[j][k], M[j][j])
                gamma = 0.0
            beta = math.atan2(-M[k][i], cy)
        if odd:
            alpha, beta, gamma = -alpha, -beta, -gamma
        if not extrinsic:
            alpha, gamma = gamma, alpha
        return (alpha, beta, gamma)

    def Multiplied(self, o):
        return gp_Quaternion(*_qmul((self.x, self.y, self.z, self.w), (o.x, o.y, o.z, o.w)))

    def __mul__(self, o):
        return self.Multiplied(o)

    def Normalized(self):
        n = math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2 + self.w ** 2)
        return gp_Quaternion(self.x / n, self.y / n, self.z / n, self.w / n)

# ----------------------------------------------------------------------------- transforms

class gp_TrsfForm(enum.Enum):
    gp_Identity = 0
    gp_Rotation = 1
    gp_Translation = 2
    gp_PntMirror = 3
    gp_Ax1Mirror = 4
    gp_Ax2Mirror = 5
    gp_Scale = 6
    gp_CompoundTrsf = 7
    gp_Other = 8


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _inv3x4(m):
    a = [r[:3] for r in m]
    d = _det3(a)
    if abs(d) < 1e-300:
        raise ValueError("singular transform")
    inv = [[(a[(j + 1) % 3][(i + 1) % 3] * a[(j + 2) % 3][(i + 2) % 3]
             - a[(j + 1) % 3][(i + 2) % 3] * a[(j + 2) % 3][(i + 1) % 3]) / d for j in range(3)] for i in range(3)]
    t = [m[0][3], m[1][3], m[2][3]]
    ti = [-(inv[i][0] * t[0] + inv[i][1] * t[1] + inv[i][2] * t[2]) for i in range(3)]
    return [inv[i] + [ti[i]] for i in range(3)]


def _mul3x4(a, b):
    """a after b"""
    return [[sum(a[i][k] * b[k][j] for k in range(3)) + (a[i][3] if j == 3 else 0.0) for j in range(4)]
            for i in range(3)]


_ID = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


class gp_Trsf:
    """A similarity: p' = M p + t, with M = scale * R (R a proper rotation; scale < 0 is a mirror)."""

    __slots__ = ("m", "_form")

    def __init__(self, other=None):
        if isinstance(other, gp_Trsf):
            self.m = [r[:] for r in other.m]
            self._form = other._form
        else:
            self.m = [r[:] for r in _ID]
            self._form = gp_TrsfForm.gp_Identity

    def _copy_from(self, m, form=gp_TrsfForm.gp_CompoundTrsf):
        self.m = [list(map(float, r)) for r in m]
        self._form = form

    @classmethod
    def _of(cls, m, form=gp_TrsfForm.gp_CompoundTrsf):
        t = cls()
        t._copy_from(m, form)
        return t

    # application
    def _apply_point(self, p):
        m = self.m
        return (m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3])

    def _apply_vec(self, p):
        m = self.m
        return (m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2])

    def Transforms(self, xyz):
        if isinstance(xyz, gp_XYZ):
            x, y, z = self._apply_point(xyz.tup())
            xyz.SetCoord(x, y, z)
            return None
        return self._apply_point(xyz)

    # setters
    def SetTranslation(self, *args):
        if len(args) == 1:
            v = args[0].tup()
        else:
            v = gp_Vec(args[0], args[1]).tup()
        self.m = [[1.0, 0, 0, v[0]], [0, 1.0, 0, v[1]], [0, 0, 1.0, v[2]]]
        self._form = gp_TrsfForm.gp_Translation

    def SetTranslationPart(self, v):
        v = v.tup() if hasattr(v, "tup") else tuple(v)
        for i in range(3):
            self.m[i][3] = float(v[i])
        if self._form == gp_TrsfForm.gp_Identity:
            self._form = gp_TrsfForm.gp_Translation

    def SetRotation(self, *args):
        if len(args) == 1:
            r = args[0].GetMatrix().m  # as OCCT: not normalised first, GetMatrix scales by 2 / |q|^2
            t = [self.m[i][3] for i in range(3)]
            s = self.ScaleFactor()
            self.m = [[r[i][0] * s, r[i][1] * s, r[i][2] * s, t[i]] for i in range(3)]
            self._form = gp_TrsfForm.gp_Rotation
            return
        ax1, angle = args
        q = gp_Quaternion(gp_Vec(ax1.Direction()), angle)
        r = q.GetMatrix().m
        o = ax1.Location().tup()
        ro = [sum(r[i][k] * o[k] for k in range(3)) for i in range(3)]
        self.m = [[r[i][0], r[i][1], r[i][2], o[i] - ro[i]] for i in range(3)]
        self._form = gp_TrsfForm.gp_Rotation

    def SetScale(self, p, s):
        o = p.tup()
        self.m = [[s if i == j else 0.0 for j in range(3)] + [o[i] * (1 - s)] for i in range(3)]
        self._form = gp_TrsfForm.gp_Scale

    def SetScaleFactor(self, s):
        cur = self.ScaleFactor()
        f = s / cur
        for i in range(3):
            for j in range(3):
                self.m[i][j] *= f

    def SetMirror(self, a):
        if isinstance(a, gp_Pnt):
            o = a.tup()
            self.m = [[-1.0 if i == j else 0.0 for j in range(3)] + [2 * o[i]] for i in range(3)]
            self._form = gp_TrsfForm.gp_PntMirror
            return
        if isinstance(a, gp_Ax1):
            d, o = a.Direction().tup(), a.Location().tup()
            r = [[2 * d[i] * d[j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
            self._form = gp_TrsfForm.gp_Ax1Mirror
        else:  # gp_Ax2: mirror in the plane normal to its direction
            d, o = a.Direction().tup(), a.Location().tup()
            r = [[(1.0 if i == j else 0.0) - 2 * d[i] * d[j] for j in range(3)] for i in range(3)]
            self._form = gp_TrsfForm.gp_Ax2Mirror
        ro = [sum(r[i][k] * o[k] for k in range(3)) for i in range(3)]
        self.m = [r[i] + [o[i] - ro[i]] for i in range(3)]

    def SetTransformation(self, *args):
        if len(args) == 2 and isinstance(args[0], gp_Quaternion):  # (rotation, translation), as OCCT
            q, v = args
            r = q.GetMatrix()
            t = v.tup() if hasattr(v, "tup") else tuple(v)
            rows = [[r.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)] if hasattr(r, "Value") else r.m
            self.m = [list(rows[i]) + [float(t[i])] for i in range(3)]
            self._form = gp_TrsfForm.gp_CompoundTrsf
            return
        if len(args) == 1:
            to = args[0]
            self.m = _inv3x4(to._matrix())
        else:
            frm, to = args
            self.m = _mul3x4(_inv3x4(to._matrix()), frm._matrix())
        self._form = gp_TrsfForm.gp_CompoundTrsf

    def SetValues(self, *v):
        rows = [list(v[0:4]), list(v[4:8]), list(v[8:12])]
        self.m = [[float(x) for x in r] for r in rows]
        self._form = gp_TrsfForm.gp_CompoundTrsf

    # queries
    def ScaleFactor(self):
        d = _det3(self.m)
        return math.copysign(abs(d) ** (1.0 / 3.0), d) if d != 0 else 0.0

    def IsNegative(self):
        return _det3(self.m) < 0

    def Form(self):
        return self._form

    def Value(self, i, j):
        return self.m[i - 1][j - 1]

    def TranslationPart(self):
        return gp_XYZ(self.m[0][3], self.m[1][3], self.m[2][3])

    def VectorialPart(self):
        return gp_Mat([r[:3] for r in self.m])

    def GetRotation(self):
        s = self.ScaleFactor() or 1.0
        r = [[self.m[i][j] / s for j in range(3)] for i in range(3)]
        q = gp_Quaternion()
        q._from_matrix(r)
        return q

    # algebra
    def Multiplied(self, o):
        return gp_Trsf._of(_mul3x4(self.m, o.m))

    def __mul__(self, o):
        if isinstance(o, gp_GTrsf):
            return gp_GTrsf(self) * o
        return self.Multiplied(o)

    def Multiply(self, o):
        self.m = _mul3x4(self.m, o.m)
        self._form = gp_TrsfForm.gp_CompoundTrsf

    def Inverted(self):
        return gp_Trsf._of(_inv3x4(self.m), self._form)

    def Invert(self):
        self.m = _inv3x4(self.m)

    def Powered(self, n):
        n = int(n)
        base = self if n >= 0 else self.Inverted()
        r = gp_Trsf()
        for _ in range(abs(n)):
            r = r.Multiplied(base)
        return r

    def matrix4(self):
        return [r[:] for r in self.m] + [[0.0, 0.0, 0.0, 1.0]]

    def __repr__(self):
        return f"gp_Trsf({self.m})"


class gp_GTrsf(gp_Trsf):
    """A general affine transform (3x4)."""

    __slots__ = ()

    def __init__(self, *args):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], gp_Trsf):
            self.m = [r[:] for r in args[0].m]
            self._form = args[0]._form
        elif len(args) == 2:
            mat, xyz = args
            t = xyz.tup()
            self.m = [list(mat.m[i]) + [t[i]] for i in range(3)]
            self._form = gp_TrsfForm.gp_Other

    def SetValue(self, i, j, v):
        self.m[i - 1][j - 1] = float(v)
        self._form = gp_TrsfForm.gp_Other

    def Trsf(self):
        if self._form == gp_TrsfForm.gp_Other and not _is_similarity(self.m):
            raise ValueError("gp_GTrsf::Trsf() - non-orthogonal GTrsf")
        return gp_Trsf._of(self.m, self._form)

    def Multiplied(self, o):
        return gp_GTrsf._ofg(_mul3x4(self.m, o.m))

    def __mul__(self, o):
        return self.Multiplied(o)

    def Inverted(self):
        return gp_GTrsf._ofg(_inv3x4(self.m), self._form)

    @classmethod
    def _ofg(cls, m, form=gp_TrsfForm.gp_Other):
        g = cls()
        g.m = [list(r) for r in m]
        g._form = form if form != gp_TrsfForm.gp_Other or not _is_similarity(g.m) else gp_TrsfForm.gp_CompoundTrsf
        return g


def _is_similarity(m) -> bool:
    a = [r[:3] for r in m]
    d = _det3(a)
    if abs(d) < 1e-18:
        return False
    s = math.copysign(abs(d) ** (1 / 3), d)
    for i in range(3):
        for j in range(3):
            dot = sum(a[k][i] * a[k][j] for k in range(3)) / (s * s)
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-9:
                return False
    return True


class TopLoc_Location:
    __slots__ = ("_t",)

    def __init__(self, t=None):
        self._t = gp_Trsf(t) if t is not None else gp_Trsf()

    def Transformation(self):
        return gp_Trsf(self._t)

    def Inverted(self):
        return TopLoc_Location(self._t.Inverted())

    def Multiplied(self, o):
        return TopLoc_Location(self._t.Multiplied(o._t))

    def __mul__(self, o):
        return self.Multiplied(o)

    def Powered(self, n):
        return TopLoc_Location(self._t.Powered(n))

    def IsIdentity(self):
        return all(abs(self._t.m[i][j] - _ID[i][j]) < 1e-15 for i in range(3) for j in range(4))

    def __repr__(self):
        return f"TopLoc_Location({self._t.m})"


# ----------------------------------------------------------------------------- boxes

class Bnd_Box:
    __slots__ = ("lo", "hi", "gap")

    def __init__(self, lo=None, hi=None):
        self.lo = list(lo) if lo is not None else None
        self.hi = list(hi) if hi is not None else None
        self.gap = 0.0

    def IsVoid(self):
        return self.lo is None

    def SetGap(self, g):
        self.gap = g

    def Add(self, o):
        if isinstance(o, Bnd_Box):
            if o.lo is None:
                return
            if self.lo is None:  # OCCT: a void box becomes a copy of the other, its gap included
                self.lo, self.hi, self.gap = list(o.lo), list(o.hi), o.gap
                return
            self.gap = max(self.gap, o.gap)
            pts = [o.lo, o.hi]
        else:
            p = o.tup() if hasattr(o, "tup") else tuple(o)
            pts = [p]
        for p in pts:
            if self.lo is None:
                self.lo, self.hi = list(p), list(p)
            else:
                self.lo = [min(a, b) for a, b in zip(self.lo, p)]
                self.hi = [max(a, b) for a, b in zip(self.hi, p)]

    def Get(self):
        g = self.gap
        return (self.lo[0] - g, self.lo[1] - g, self.lo[2] - g, self.hi[0] + g, self.hi[1] + g, self.hi[2] + g)

    def CornerMin(self):
        return gp_Pnt(*self.Get()[:3])

    def CornerMax(self):
        return gp_Pnt(*self.Get()[3:])

    def SquareExtent(self):
        if self.lo is None:
            return 0.0
        x0, y0, z0, x1, y1, z1 = self.Get()
        return (x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2

    def Transformed(self, t):
        if self.lo is None:
            return Bnd_Box()
        x0, y0, z0, x1, y1, z1 = self.Get()
        b = Bnd_Box()
        for x in (x0, x1):
            for y in (y0, y1):
                for z in (z0, z1):
                    b.Add(t._apply_point((x, y, z)))
        return b

    def IsOut(self, o):
        if self.lo is None:
            return True
        x0, y0, z0, x1, y1, z1 = self.Get()
        if isinstance(o, Bnd_Box):
            if o.lo is None:
                return True
            a0, b0, c0, a1, b1, c1 = o.Get()
            return a1 < x0 or a0 > x1 or b1 < y0 or b0 > y1 or c1 < z0 or c0 > z1
        p = o.tup()
        return not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1)

    def Distance(self, o):
        x0, y0, z0, x1, y1, z1 = self.Get()
        a0, b0, c0, a1, b1, c1 = o.Get()
        dx = max(0.0, a0 - x1, x0 - a1)
        dy = max(0.0, b0 - y1, y0 - b1)
        dz = max(0.0, c0 - z1, z0 - c1)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def Update(self, *v):  # additive (parity-a-curves): BoundBox.add of a point / box
        if len(v) == 3:
            self.Add(v)
        else:
            self.Add(tuple(v[:3]))
            self.Add(tuple(v[3:6]))


