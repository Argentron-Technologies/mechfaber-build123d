"""Tests of the faber backend of build123d itself (upstream's own suite is b3d/tests).

Run: PYTHONPATH=b3d/src:python:cadkernel/src[:<adapter src>] python -m pytest b3d/backend_tests
Expected values in the slice tests are what upstream build123d 0.14.0 on OCCT gives for the same code.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

import build123d as bd
from build123d import *  # noqa: F401,F403

SRC = Path(__file__).resolve().parents[1] / "src" / "build123d"


# ------------------------------------------------------------------------------------------------ kernel neutrality

def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_fork_never_imports_an_adapter():
    """The fork reaches a kernel only through mechfaber_cad_kernel: no adapter module, whatever kernel is active"""
    offenders = []
    for path in SRC.rglob("*.py"):
        for name in _imports(path):
            root = name.split(".")[0]
            if root == "cadkernel" or (root.startswith("mechfaber_cad_") and root != "mechfaber_cad_kernel"):
                offenders.append(f"{path.relative_to(SRC)}: {name}")
    assert not offenders, offenders


def test_fork_names_no_kernel():
    """No kernel's name in the fork's code, docs or messages: it says 'the active kernel'"""
    hits = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if "solidcore" in p.read_text(encoding="utf-8").lower()]
    assert not hits, hits


def test_backend_identity():
    from build123d.topology import _kbody

    k = _kbody.kernel()
    assert bd.__backend__.startswith(k.id + " ")
    assert bd.native_format() == f"{k.id}-native"
    assert bd.__version__.startswith("0.14.0+mechfaber.")  # the exact value: test_port_fixes, from pyproject


def test_use_backend_selects_and_refuses_unknown():
    from build123d.topology import _kbody

    kid = _kbody.kernel().id
    assert bd.use_backend(kid).id == kid
    with pytest.raises(LookupError):
        bd.use_backend("no-such-kernel")


# ------------------------------------------------------------------------------------------------ native handoff

def _part():
    return Box(20, 10, 5) - Pos(3, 0, 0) * Cylinder(2, 10)


def test_native_is_deterministic(tmp_path):
    a, b, c = tmp_path / "a.tmp", tmp_path / "b.bin", tmp_path / "c"
    p = _part()
    export_native(p, a)
    export_native(_part(), b)
    assert a.read_bytes() == b.read_bytes()            # the same solid, the same bytes
    back = import_native(a)
    assert math.isclose(back.volume, p.volume, rel_tol=1e-12)
    export_native(back, c)
    assert c.read_bytes() == a.read_bytes()            # export -> import -> export is byte-identical
    assert sorted(x.name for x in tmp_path.iterdir()) == ["a.tmp", "b.bin", "c"]   # nothing else written


def test_native_refuses_another_kernel(tmp_path):
    from mechfaber_cad_kernel.types import NativeBytes

    p = tmp_path / "x.tmp"
    export_native(_part(), p)
    nb = NativeBytes.from_bytes(p.read_bytes())
    p.write_bytes(NativeBytes("other-kernel", "9.9", nb.payload).to_bytes())
    with pytest.raises(ValueError, match="other-kernel"):
        import_native(p)


# ------------------------------------------------------------------------------------------------ OCP refused

def test_ocp_is_refused_with_the_replacement_named():
    from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: imports, refused on use

    with pytest.raises(NotImplementedError, match="shape.is_valid"):
        BRepCheck_Analyzer(_part().wrapped)
    from OCP.BRep import BRep_Tool

    with pytest.raises(NotImplementedError, match="OCP"):
        BRep_Tool.IsClosed_s(None)


def test_rewrap_by_wrapped():
    p = _part()
    q = Part(p.wrapped)
    assert math.isclose(q.volume, p.volume)
    assert Solid(p.solids()[0].wrapped).is_valid


# ------------------------------------------------------------------------------------------------ the vertical slice

def test_primitives_and_booleans():
    assert math.isclose(Box(10, 20, 30).volume, 6000.0)
    assert math.isclose(Cylinder(5, 10).volume, 785.3982, rel_tol=1e-7)
    assert math.isclose(Sphere(5).volume, 523.599, rel_tol=1e-6)
    assert math.isclose(Cone(5, 2, 10).volume, 408.407, rel_tol=1e-6)
    assert math.isclose(Torus(10, 2).volume, 789.568, rel_tol=1e-6)
    assert math.isclose((Box(10, 10, 10) - Cylinder(2, 20)).volume, 874.3363, rel_tol=1e-7)
    assert math.isclose((Box(10, 10, 10) + Pos(5, 0, 0) * Box(10, 10, 10)).volume, 1500.0)
    assert math.isclose((Box(10, 10, 10) & Sphere(6)).volume, 797.965, rel_tol=1e-6)


def test_selectors():
    b = Box(1, 2, 3)
    assert (len(b.edges()), len(b.faces()), len(b.vertices())) == (12, 6, 8)
    assert len(b.edges().filter_by(Axis.Z)) == 4
    assert b.faces().sort_by(Axis.Z)[-1].center().Z == pytest.approx(1.5)
    assert (b.faces() > Axis.Z)[0].center().Z == pytest.approx(-1.5)
    assert [len(g) for g in b.edges().group_by(Axis.Z)] == [4, 4, 4]
    assert len(Cylinder(1, 2).faces().filter_by(GeomType.CYLINDER)) == 1


def test_fillet_chamfer_builder():
    assert fillet(Box(10, 10, 10).edges().filter_by(Axis.Z), 1).volume == pytest.approx(991.4159, rel=1e-7)
    assert chamfer(Box(10, 10, 10).edges().group_by(Axis.Z)[-1], 1).volume == pytest.approx(981.3333, rel=1e-7)
    with BuildPart() as p:
        Box(20, 20, 5)
        with Locations((0, 0, 2.5)):
            Cylinder(3, 10, mode=Mode.SUBTRACT)
        fillet(p.edges().filter_by(Axis.Z), 2)
    assert p.part.is_valid


def test_sketches():
    with BuildPart() as p:
        with BuildSketch():
            Rectangle(20, 10)
            Circle(3, mode=Mode.SUBTRACT)
        extrude(amount=5)
    assert p.part.volume == pytest.approx(858.6283, rel=1e-7)
    with BuildSketch() as s:
        Rectangle(30, 20)
        with GridLocations(10, 10, 2, 2):
            Circle(2, mode=Mode.SUBTRACT)
        SlotOverall(20, 4, mode=Mode.SUBTRACT)
    assert s.sketch.area > 0
    with BuildSketch() as s:
        Rectangle(40, 40, align=Align.MIN)
        Circle(25, mode=Mode.SUBTRACT)
        fillet(s.vertices(), 3)
    assert s.sketch.area == pytest.approx(1100.0795, rel=1e-6)     # line-line and line-arc corners


def test_holes_mirror_offset_revolve():
    with BuildPart() as p:
        Box(30, 30, 10)
        top = p.faces().sort_by(Axis.Z)[-1]
        with Locations(top):
            with GridLocations(15, 15, 2, 2):
                CounterBoreHole(2, 4, 2)
        with Locations(Pos(0, 0, 5)):
            Hole(3)
            CounterSinkHole(1.5, 4)
    assert p.part.volume == pytest.approx(7900.962, rel=1e-6)
    with BuildSketch() as s:
        Rectangle(10, 10)
        offset(amount=1)
    assert s.sketch.area == pytest.approx(100 + 40 + math.pi)          # as upstream on OCCT
    with BuildPart() as r:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((0, 0), (10, 0), (10, 5), (5, 10), (0, 10), close=True)
            make_face()
        revolve(axis=Axis.Z)
    assert r.part.volume > 0


def test_2d_fillet_at_reflex_corners():
    """A waisted link's side profile (thick hubs, thin web): 2D fillets at the concave (reflex) steps add
    material, the convex corners remove (1 - pi/4) r^2; totals as build123d 0.14.0 on OCCT gives."""
    t_hub, t_web, a, b, length, over, trans = 24.0, 12.0, 32.0, 29.05, 175.0, 20.0, 20.0
    pts = [(-t_hub / 2, a + over), (t_hub / 2, a + over), (t_hub / 2, -a), (t_web / 2, -a - trans),
           (t_web / 2, -length + b + trans), (t_hub / 2, -length + b), (t_hub / 2, -length - b - over),
           (-t_hub / 2, -length - b - over), (-t_hub / 2, -length + b), (-t_web / 2, -length + b + trans),
           (-t_web / 2, -a - trans), (-t_hub / 2, -a)]

    def face():
        with BuildSketch(Plane.YZ) as s:
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        return s.sketch

    f = face()
    assert fillet(f.vertices(), 5.0).area == pytest.approx(5476.339816, abs=1e-5)
    reflex = fillet(face().vertices().sort_by_distance(Vector(0, 6, -52))[0], 5.0)
    assert f.area - reflex.area == pytest.approx(-0.026011, abs=1e-6)      # a concave step: material added
    convex = fillet(face().vertices().sort_by_distance(Vector(0, 12, 52))[0], 5.0)
    assert f.area - convex.area == pytest.approx((1 - math.pi / 4) * 25, abs=1e-6)


def test_sketch_fillet_on_a_straight_run():
    """A tapered strut's side profile drawn through points on a straight run: the fused line merges the
    collinear edges (as OCCT's clean does), so only the real knees are filleted; a fillet asked where an
    outline runs straight on leaves the face as it is. Values as build123d 0.14.0 on OCCT gives."""
    pts = [(10, 40), (10, -10), (12, -40), (13, -70), (14, -100), (11, -112), (11, -140), (29, -140),
           (29, -112), (26, -100), (27, -70), (28, -40), (30, -10), (30, 40)]
    with BuildSketch(Plane.YZ) as s:
        with BuildLine() as ln:
            Polyline(*pts, close=True)
        assert len(ln.edges()) == 12
        make_face()
        knees = s.vertices().filter_by(lambda v: -140 < v.Y < 30)
        assert len(knees) == 8
        fillet(knees, 20.0)
    assert s.sketch.area == pytest.approx(3064.222445, abs=1e-5)
    assert len(s.vertices()) == 20
    bb = s.sketch.bounding_box()
    assert (bb.min.Y, bb.min.Z, bb.max.Y, bb.max.Z) == pytest.approx((10, -140, 30, 40), abs=1e-6)

    f = Face(Wire([Edge.make_line((0, 0), (8, 0)), Edge.make_line((8, 0), (20, 0)), Edge.make_line((20, 0), (20, 10)),
                   Edge.make_line((20, 10), (0, 10)), Edge.make_line((0, 10), (0, 0))]))
    g = f.fillet_2d(3.0, f.vertices().filter_by(lambda v: abs(v.X - 8) < 1e-9))
    assert g.area == pytest.approx(200.0, abs=1e-9)
    assert len(g.vertices()) == 5


def test_sketch_rim_from_offset_hull():
    """A lever outline: the hull of a boss and a block (sampled tangents, as upstream), the rim an inward
    offset leaves (with the tiny join arcs OCCT leaves at the near-tangent corners), then trimmed by later
    subtractions on the same plane. Values as build123d 0.14.0 on OCCT gives (to the sliver collapsed)."""
    with BuildSketch(Plane.XZ.offset(-6)) as r:
        Circle(20)
        with Locations((52, 0)):
            Rectangle(14, 60)
        make_hull()
        assert r.sketch.area == pytest.approx(3739.622132, abs=1e-5)
        offset(amount=-7, mode=Mode.SUBTRACT)
        assert r.sketch.area == pytest.approx(1525.729252, abs=1e-3)
        with Locations((90, 0)):
            Rectangle(80, 200, mode=Mode.SUBTRACT)
        assert r.sketch.area == pytest.approx(1077.729252, abs=1e-3)
        Circle(16, mode=Mode.SUBTRACT)
    assert r.sketch.area == pytest.approx(921.200563, abs=1e-3)
    assert len(r.sketch.faces()) == 1
    p = extrude(r.sketch, 5)
    assert p.is_valid
    assert p.volume == pytest.approx(4606.002816, abs=5e-3)
    bb = p.bounding_box()
    assert (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z) == pytest.approx((-20, 1, -30, 50, 6, 30),
                                                                                         abs=1e-6)


def test_step_round_trip(tmp_path):
    b = Box(10, 10, 10) - Cylinder(3, 20)
    export_step(b, tmp_path / "x.step")
    export_stl(b, tmp_path / "x.stl")
    assert import_step(tmp_path / "x.step").volume == pytest.approx(b.volume, rel=1e-6)
