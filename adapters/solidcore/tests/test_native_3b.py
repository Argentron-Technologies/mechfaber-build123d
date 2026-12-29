"""mechfaber_cad_kernel._native, step 3b: mesh import, curve clipping / face intersections / distances,
hidden lines from Python (the conformance cases check the numbers; these check the Python surface).
"""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from mechfaber_cad_kernel import _native as N
from mechfaber_cad_kernel.errors import KernelError

K = N.select("solidcore")


def T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _box_soup():
    c = [(0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0), (0, 0, 4), (2, 0, 4), (2, 3, 4), (0, 3, 4)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tris = []
    for q in quads:
        tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return c, tris


def test_stl_to_solid():
    c, tris = _box_soup()
    data = bytearray(80) + struct.pack("<I", len(tris))
    for t in tris:
        data += struct.pack("<3f", 0, 0, 0)
        for i in t:
            data += struct.pack("<3f", *c[i])
        data += b"\0\0"
    pos, tri = K.read_stl(bytes(data))
    assert pos.shape == (36, 3) and tri.shape == (12, 3)
    shape, solid, faces, kept = K.mesh_to_shape(pos, tri, 1e-6)
    assert solid and kept == 12 and faces == shape.counts()["faces"]
    assert shape.mass_properties()["volume"] == pytest.approx(24.0)


def test_empty_mesh_is_refused():
    with pytest.raises(KernelError) as e:
        K.mesh_to_shape([(0, 0, 0)] * 3, [(0, 1, 2)], 1e-6)
    assert e.value.code == "Empty"


def test_clip_curve_and_distances():
    b = K.box((10, 10, 10), T(1, 0, 0))
    line = [("line", [-5.0, 5, 5, 15, 5, 5])]
    pieces, points = K.clip_curve(line, [("solid", b)])
    assert len(pieces) == 1 and pieces[0][0][0] == "line"
    a, z = pieces[0][0][1][0], pieces[0][0][1][3]
    assert (a, z) == (pytest.approx(1.0), pytest.approx(11.0))
    assert points.shape == (0, 3)
    out, _ = K.clip_curve(line, [("solid", b)], keep="outside")
    assert len(out) == 2
    # touching a point, against curves
    _, pts = K.clip_curve(line, [("point", (0, 5, 5))], meetings=True)
    assert pts.tolist() == [[0.0, 5.0, 5.0]]
    cross = [[("line", [0.0, 0, 5, 0, 10, 5])]]
    _, pts = K.clip_curve(line, [("curves", cross)], meetings=True)
    assert pts.shape == (1, 3) and pts[0, 0] == pytest.approx(0.0, abs=1e-9)
    d = K.distances(("solid", b), [(16, 5, 5), (6, 5, 5)])
    assert d.tolist() == [pytest.approx(5.0), pytest.approx(5.0)]
    with pytest.raises(ValueError):
        K.clip_curve(line, [("nothing", b)])


def test_face_intersections():
    a = K.box((10, 10, 10))
    c = K.cylinder(3, 20, T(5, 5, -5))
    fa = a.face_columns()
    top = int(np.argmax(fa["normal"][:, 2]))
    lateral = [i for i, k in enumerate(c.face_columns()["surface_kind"].tolist()) if k == 2][0]
    pieces, _ = K.face_intersections(a, top, c, lateral)
    total = sum(abs(p[1][11] - p[1][10]) * p[1][9] for row in pieces for p in row if p[0] == "arc")
    assert total == pytest.approx(6 * math.pi)
    # curved faces through the kernel's surface/surface intersector: a sphere inside the cylinder
    # meets it nowhere, one of radius 5 on its axis in two circles of radius 3
    s = K.sphere(2.0, T(5, 5, 10))
    pieces, _ = K.face_intersections(s, 0, c, lateral)
    assert len(pieces) == 0
    big = K.sphere(5.0, T(5, 5, 5))
    pieces, _ = K.face_intersections(big, 0, c, lateral)
    assert len(pieces) == 2
    assert K.same_surface(c, lateral, c, lateral)
    assert not K.same_surface(a, top, c, lateral)
    with pytest.raises(KernelError):
        K.same_surface(a, 99, c, lateral)


def test_hidden_lines():
    b = K.box((10, 10, 10))
    d = K.hidden_lines([b], (0, 0, -1), (0, 1, 0), (5, 5, 0))
    n = len(d["curves"])
    assert n == len(d["visible"]) == len(d["covered"]) == len(d["kind"]) == len(d["edge"])
    seen = [pc for pc, v, cv in zip(d["curves"], d["visible"].tolist(), d["covered"].tolist()) if v and not cv]
    assert sum(math.dist(pc[1][0:3], pc[1][3:6]) for pc in seen) == pytest.approx(40.0)
    assert d["unsupported"] == []
    raw = K.hidden_lines([b], (0, 0, -1), (0, 1, 0), None, False, 1e-6)
    assert len(raw["curves"]) >= len(seen)
