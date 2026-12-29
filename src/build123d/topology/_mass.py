"""
Mass properties beyond volume and centre (upstream: GProp_GProps from BRepGProp.VolumeProperties_s), at unit
density: static moments, inertia about the centre of mass, principal axes, radius of gyration.

Solids use the kernel's mass properties. A shape with no solid but faces (a face, a shell) has the properties of
its area (unit surface density), as OCCT's surface properties give them: upstream runs the volume integration on
any shape, which for an open face gives origin-dependent numbers that are no property of it (a documented
divergence). A shape with neither (edges, vertices) has none (zeros).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from typing import Any

from build123d.geometry import Vector

from . import _bridge as kb_


def _solids(shape: Any) -> list:
    out = []

    def walk(n):
        if n.kind == "compound":
            for c in n.children:
                walk(c)
        elif n.kind == "solid":
            out.append(n)

    walk(shape.wrapped)
    return out


def _sheets(shape: Any) -> list:
    """The kernel bodies of a shape's faces and shells (outside any solid), one per face or shell"""
    out = []

    def walk(n):
        if n.kind == "compound":
            for c in n.children:
                walk(c)
        elif n.kind == "shell":
            out.append(n.body)
        elif n.kind == "face":
            out.append(kb_.face_sheet(n))

    walk(shape.wrapped)
    return out


def _props(shape: Any):
    """(measure, centroid, inertia about the centroid): of the solids' volume, or with no solid of the faces'
    area, summed by the parallel axis theorem"""
    parts = [(p, p.volume) for p in (kb_._kbody.massprops(s.body) for s in _solids(shape))]
    if not parts or sum(w for _, w in parts) == 0:
        parts = [(p, p.area) for p in (kb_._kbody.massprops(b) for b in _sheets(shape))]
    total = sum(w for _, w in parts)
    if not parts or total == 0:
        return 0.0, (0.0, 0.0, 0.0), [[0.0] * 3 for _ in range(3)]
    c = tuple(sum(p.centroid[i] * w for p, w in parts) / total for i in range(3))
    inertia = [[0.0] * 3 for _ in range(3)]
    for p, w in parts:
        # parallel axis theorem: move each part's central inertia to the common centre
        d = [p.centroid[i] - c[i] for i in range(3)]
        dd = sum(x * x for x in d)
        for i in range(3):
            for j in range(3):
                shift = w * ((dd if i == j else 0.0) - d[i] * d[j])
                inertia[i][j] += p.inertia[i][j] + shift
    return total, c, inertia


def static_moments(shape: Any) -> tuple[float, float, float]:
    vol, c, _ = _props(shape)
    return (vol * c[0], vol * c[1], vol * c[2])


def matrix_of_inertia(shape: Any) -> list[list[float]]:
    return [list(r) for r in _props(shape)[2]]


def principal_properties(shape: Any) -> list[tuple[Vector, float]]:
    import numpy as np

    _, _, inertia = _props(shape)
    w, v = np.linalg.eigh(np.array(inertia, dtype=float))
    return [(Vector(*v[:, i]), float(w[i])) for i in range(3)]


def radius_of_gyration(shape: Any, axis: Any) -> float:
    vol, c, inertia = _props(shape)
    if vol == 0:
        return 0.0
    d = axis.direction.normalized()
    u = (d.X, d.Y, d.Z)
    i_c = sum(u[i] * inertia[i][j] * u[j] for i in range(3) for j in range(3))
    # parallel axis from the centroid to the given axis
    o = axis.position
    r = Vector(c) - o
    perp = r - d * r.dot(d)
    return math.sqrt((i_c + vol * perp.length ** 2) / vol)
