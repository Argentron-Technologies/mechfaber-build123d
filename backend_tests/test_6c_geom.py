"""Step 6c-geom: the fork's 2D / split / boolean / clean / convexity / order / projection modules call the kernel
(ICadKernel) and nothing else - no old engine, no Python geometry, no fallback.

Run: PYTHONPATH=b3d/src:python:cadkernel/src[:<adapter src>] python -m pytest b3d/backend_tests
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from build123d import *  # noqa: F401,F403

SRC = Path(__file__).resolve().parents[1] / "src" / "build123d"
FILES = [
    "topology/two_d.py", "_sheet_kernel.py", "topology/_split.py", "topology/_intersect.py", "topology/_booleans.py",
    "topology/_clean.py", "topology/_convexity.py", "topology/_order.py", "topology/_distance.py",
    "topology/_project.py", "topology/uv_offset.py", "topology/uv_write.py", "sheet_utils.py",
]


@pytest.mark.parametrize("name", FILES)
def test_no_old_engine(name):
    """No faber / cadkernel / old adapter import, no old-adapter kernel, no nudged boolean"""
    text = (SRC / name).read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                assert not m.split(".")[0] in ("faber", "cadkernel", "mechfaber_cad_engine"), (name, m)
                assert not m.endswith("_legacy_bridge"), (name, m)
    for needle in ("kb_.K()", "kb_.lb.", "_free.", "boolean_robust"):
        assert needle not in text, (name, needle)


def test_fillet_2d_round_and_chamfer_areas():
    sq = Face.make_rect(10, 10)
    corner = sq.vertices().sort_by(Axis.X)[-1]
    assert math.isclose(sq.fillet_2d(2, [corner]).area, 100 - (4 - math.pi), rel_tol=1e-9)
    assert math.isclose(sq.chamfer_2d(1, 2, [corner]).area, 99, rel_tol=1e-9)
    with pytest.raises(ValueError):
        sq.fillet_2d(20, [corner])


def test_clean_merges_curved_faces():
    """the old ticket unify_curved_faces: same-cylinder faces merge"""
    top = Cylinder(2, 4).split(Plane.XZ, keep=Keep.TOP).faces().filter_by(GeomType.CYLINDER)
    bottom = Cylinder(2, 4).split(Plane.XZ, keep=Keep.BOTTOM).faces().filter_by(GeomType.CYLINDER)
    assert len(Shell(list(top) + list(bottom)).clean().faces()) == 1


def test_face_split_by_curved_face():
    """a face split by a cylinder's side: the kernel's split of sheets, sorted by the tool's normal"""
    face = Face.make_rect(20, 20)
    tool = Cylinder(5, 10).faces().filter_by(GeomType.CYLINDER)[0]
    outside, inside = face.split(tool, keep=Keep.BOTH)  # top: the side the cylinder's normal points to
    assert math.isclose(sum(f.area for f in ShapeList([inside]).faces()), 25 * math.pi, rel_tol=1e-6)
    assert math.isclose(sum(f.area for f in ShapeList([outside]).faces()), 400 - 25 * math.pi, rel_tol=1e-6)


def test_projection_from_a_point_is_exact():
    sq = Wire.make_rect(2, 2, Plane.XY.offset(15))
    got = sq.project_to_shape(Box(10, 10, 10), center=(0, 0, 20))
    assert math.isclose(sum(w.length for w in got[:1]), 4 * 2 * (20 - 5) / (20 - 15), rel_tol=1e-6)


def test_primitive_order_and_convexity_from_the_kernel():
    box = Box(1, 2, 3)
    assert [round(f.normal_at().X) for f in box.faces()[:2]] == [-1, 1]
    holed = Box(2, 2, 2) - Cylinder(0.5, 3)
    kinds = {f.geom_type: f.convexity for f in holed.faces()}
    assert kinds[GeomType.CYLINDER] == Convexity.CONCAVE and kinds[GeomType.PLANE] == Convexity.SMOOTH
