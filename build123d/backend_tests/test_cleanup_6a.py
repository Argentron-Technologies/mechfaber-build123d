"""Regression tests of the step 6a cleanup: the correctness issues found in the review of the fork's Python
(wrong results returned silently, failures hidden). Code due to move into the Rust adapter must keep passing
these.

Run: PYTHONPATH=b3d/src:python:cadkernel/src[:<adapter src>] python -m pytest b3d/backend_tests
"""
from __future__ import annotations

import math
import pickle

import pytest

import build123d as bd
from build123d import *  # noqa: F401,F403


# ------------------------------------------------------------------------------------------------ persistence

class _Evil:
    ran = False

    def __reduce__(self):
        return (_Evil._run, ())

    @staticmethod
    def _run():
        _Evil.ran = True
        return "ran"


def test_deserialize_shape_never_unpickles():
    """deserialize_shape reads data only: pickle bytes are refused and never run"""
    from build123d.persistence import deserialize_shape

    _Evil.ran = False
    with pytest.raises(ValueError):
        deserialize_shape(pickle.dumps(_Evil()))
    assert not _Evil.ran
    for junk in (b"", b"B3DSHAPE", b"B3DSHAPE\x01\xff\xff\xff\xff", b"B3DSHAPE\x01\x02\x00\x00\x00{}"):
        with pytest.raises(ValueError):
            deserialize_shape(junk)


def test_serialize_shape_round_trip_is_exact_and_deterministic():
    from build123d.persistence import deserialize_shape, serialize_shape

    box = Box(10, 5, 2) - Cylinder(1, 4)
    shapes = [
        Edge.make_line((0, 0, 0), (1, 2, 3)),
        Edge.make_spline([(0, 0, 0), (1, 2, 0), (3, 1, 1)]),
        Wire.make_circle(10),
        Face.make_rect(10, 5).moved(Location((1, 2, 3), (10, 20, 30))),
        box,
        Compound([Box(1, 1, 1), Edge.make_line((0, 0, 0), (0, 0, 5))]),
    ]
    for s in shapes:
        data = serialize_shape(s.wrapped)
        back = type(s)(deserialize_shape(data))
        assert serialize_shape(back.wrapped) == data
        assert (back.center() - s.center()).length < 1e-9
        assert len(back.edges()) == len(s.edges())
    # an edge read from a body keeps pointing at (a copy of) that body
    e = box.edges().sort_by(Axis.Z)[-1]
    back = Edge(deserialize_shape(serialize_shape(e.wrapped)))
    assert back.wrapped.src is not None and back.wrapped.src[1] == e.wrapped.src[1]
    assert abs(back.length - e.length) < 1e-12


# ------------------------------------------------------------------------------------------------ STEP import

def test_step_without_shapes_raises_value_error(tmp_path):
    p = tmp_path / "empty.step"
    p.write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\n"
        "FILE_NAME('x','2020-01-01T00:00:00',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,0.));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    with pytest.raises(ValueError, match="No shapes found"):
        import_step(p)


# ------------------------------------------------------------------------------------------------ splitting

def _cylinder_face():
    return Cylinder(5, 20).faces().filter_by(GeomType.CYLINDER)[0]


@pytest.mark.parametrize("origin", [(0, 0, 2), (1000, 1000, 2), (-3e4, 2e4, 2)])
def test_split_curved_face_by_plane_whatever_the_plane_origin(origin):
    """A curved face is cut where the plane crosses it, also when the plane's origin is far from the face;
    no piece is lost or put on the wrong side (Face / Shell: two_d; Compound: _split)"""
    cyl = _cylinder_face()
    plane = Plane(origin=origin, z_dir=(0, 0, 1))
    top_area = 2 * math.pi * 5 * 8
    for shape in (cyl, Shell([cyl]), Compound([cyl])):
        top, bottom = shape.split(plane, keep=Keep.BOTH)
        assert top.area == pytest.approx(top_area, rel=1e-6)
        assert bottom.area == pytest.approx(cyl.area - top_area, rel=1e-6)


def test_split_by_perimeter_closed_loop_inside_a_face():
    """A closed perimeter inside a face: INSIDE is the region it bounds, OUTSIDE the ring around it"""
    f = Face.make_rect(10, 10)
    for per, area in ((Wire.make_circle(2), math.pi * 4), (Wire.make_rect(4, 4), 16.0)):
        inside, outside = f.split_by_perimeter(per, Keep.BOTH)
        assert inside.area == pytest.approx(area, rel=1e-6)
        assert outside.area == pytest.approx(100 - area, rel=1e-6)
        assert f.split_by_perimeter(per, Keep.OUTSIDE).area == pytest.approx(100 - area, rel=1e-6)
        assert f.split_by_perimeter(per, Keep.INSIDE).area == pytest.approx(area, rel=1e-6)


# ------------------------------------------------------------------------------------------------ 2D booleans

def test_boolean_of_a_curved_face_with_a_face_it_meets_is_refused():
    """A non-planar face in a face boolean is refused where it meets another face (it used to come back uncut,
    or side by side with the other face for a fuse)"""
    cyl = _cylinder_face()
    rect = Face.make_rect(30, 30, Plane.XZ)
    with pytest.raises(NotImplementedError):
        cyl - rect
    with pytest.raises(NotImplementedError):
        cyl + rect
    # apart from every other face it is kept as it is
    far = Face.make_rect(3, 3).moved(Location((100, 0, 0)))
    assert (cyl + far).area == pytest.approx(cyl.area + 9)
    assert (cyl - far).area == pytest.approx(cyl.area)


# ------------------------------------------------------------------------------------------------ curves

def test_non_uniformly_scaled_arc_stays_an_arc():
    """An arc under a non-uniform scale is the matching stretch of the ellipse, not the whole ellipse"""
    arc = Edge.make_circle(10, start_angle=0, end_angle=90)
    m = Matrix([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    t = arc.transform_geometry(m)
    assert not t.is_closed
    assert (t.position_at(0) - Vector(20, 0, 0)).length < 1e-9
    assert (t.position_at(1) - Vector(0, 10, 0)).length < 1e-9
    assert t.length == pytest.approx(24.221121, rel=1e-6)   # a quarter of the 20 x 10 ellipse


def test_approximate_curve_never_returns_a_fit_over_tolerance():
    from build123d.topology import _curves1d as c1
    from build123d.topology import _curves1d_ops as ops

    circle = c1.Circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 10.0)
    assert ops.approximate_curve(circle, 0.0, 1.0, 1e-7) is not None
    with pytest.raises(ValueError, match="within|tolerance"):
        ops.approximate_curve(circle, 0.0, 2 * math.pi, 1e-15)


# ------------------------------------------------------------------------------------------------ SVG

def test_svg_of_a_rational_spline_keeps_its_shape():
    """A rational B-spline (here an exact circular arc) is written as cubic Beziers within tolerance, never
    with its weights dropped"""
    from build123d._knodes import EdgeNode
    from build123d import _exchange_2d as cv

    arc = Edge.make_circle(10, start_angle=0, end_angle=120)
    e = Edge(EdgeNode([cv.to_nurbs(arc.wrapped.pieces[0])]))
    segs = ExportSVG()._bspline_segments(e, False)
    worst = max(abs(abs(complex(s.point(i / 20))) - 10) for s in segs for i in range(21))
    assert worst < 1e-4


def test_svg_beziers_without_reduction_refuses_rational_segments():
    from build123d import _exchange_2d as x2d

    arc = Edge.make_circle(10, start_angle=0, end_angle=120)
    with pytest.raises(ValueError):
        x2d.svg_beziers(x2d.to_nurbs(arc.wrapped.pieces[0]), reduce=False)


# ------------------------------------------------------------------------------------------------ native files

@pytest.mark.parametrize("make, cls, faces", [
    (lambda: Face.make_rect(3, 4), Face, 1),
    (lambda: Shell(Box(1, 1, 1).faces()[:3]), Shell, 3),
    (lambda: Box(1, 2, 3), Solid, 6),
])
def test_native_files_keep_sheets(tmp_path, make, cls, faces):
    """A face or shell written to a native file reads back as a face or shell (was an empty Part / a Solid)"""
    from build123d._kernel_ext import export_native, import_native

    s = make()
    p = tmp_path / "x.brep"
    export_brep(s, str(p))
    r = import_brep(str(p))
    assert isinstance(r, cls) and len(r.faces()) == faces
    assert r.area == pytest.approx(s.area)
    export_native(s, str(p))
    r = import_native(str(p))
    assert isinstance(r, cls) and len(r.faces()) == faces


# ------------------------------------------------------------------------------------------------ distance

def test_closest_points_are_never_invented(monkeypatch):
    """When the kernel gives no closest points, closest_points and distance_to raise (they used to report the
    origin): the answer is the kernel's or none"""
    from mechfaber_cad_kernel.errors import KernelError

    from build123d.topology import _distance

    class _N:
        @staticmethod
        def closest_points(*a):
            raise KernelError("Failed", "no closest points")

    a = Solid.make_box(10, 10, 10)
    b = Solid.make_box(10, 10, 10).moved(Location((13, 0, 0)))
    assert a.distance_to(b) == pytest.approx(3.0)
    monkeypatch.setattr(_distance.kb_, "NK_native", lambda: _N())
    with pytest.raises(RuntimeError, match="no closest points"):
        a.closest_points(b)
    with pytest.raises(RuntimeError, match="no closest points"):
        a.distance_to(b)


# ------------------------------------------------------------------------------------------------ glTF / UVs

def test_uvs_of_a_free_form_face_are_its_surface_parameters():
    """tessellate_with_uvs gives a NURBS face its own (u, v) (was a best-fit-plane projection)"""
    pts = [[(x * 10, y * 10, (x - 1.5) ** 2 * 3 + (y - 1) ** 3) for y in range(4)] for x in range(4)]
    f = Face.make_surface_from_array_of_points(pts)
    v, _, _, uv = f.tessellate_with_uvs(0.05, atlas_packing=False)
    worst = max((f.position_at(u, w) - Vector(p)).length for p, (u, w) in zip(v, uv))
    assert worst < 1e-6
