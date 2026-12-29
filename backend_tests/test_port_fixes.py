"""Fixes from porting real machines to the fork.
Expected values are upstream build123d 0.14.0 on OCCT for the same code."""
from __future__ import annotations

import math

import pytest

import build123d as bd
from build123d import *  # noqa: F401,F403
from build123d import _gp


def _r(v):
    return tuple(round(c, 6) + 0.0 for c in v)


def test_version_matches_the_package():
    # build123d.__version__ is what MechFaber records as the language version
    import re
    from pathlib import Path
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert bd.__version__ == re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1)


def test_quarter_turn_matrix_entries_are_exact():
    # OCCT's gp_Quaternion::GetMatrix scales by 2 / |q|^2: a quarter turn gives exactly 0 and 1
    T = Location((1, 2, 3), (0, 0, 90)).wrapped.Transformation()
    rows = [[T.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]
    assert rows == [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] or rows == [[0.0, -1.0, 0.0], [1.0, 0.0, -0.0], [0.0, 0.0, 1.0]]


@pytest.mark.parametrize("turn", [math.pi / 2, -math.pi / 2])
@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
def test_a_quarter_turn_about_an_axis_is_exact_on_every_platform(axis, turn):
    # macOS's and Linux's sin(pi / 4) and cos(pi / 4) differ in the last digit
    m = _gp.gp_Quaternion(_gp.gp_Vec(*axis), turn).GetMatrix().m
    assert sorted(abs(c) for row in m for c in row) == [0.0] * 6 + [1.0] * 3


@pytest.mark.parametrize("seq", list(_gp.gp_EulerSequence))
def test_euler_round_trip(seq):
    q = _gp.gp_Quaternion()
    q.SetEulerAngles(seq, 0.3, -1.1, 2.0)
    m = q.GetMatrix().m
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    assert det == pytest.approx(1.0, abs=1e-14)
    a = q.GetEulerAngles(seq)
    p = _gp.gp_Quaternion()
    p.SetEulerAngles(seq, *a)
    assert abs(abs(p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w) - 1.0) < 1e-14


@pytest.mark.parametrize(
    "rot, axis, x_dir",
    [
        ((0, 0, 90), (0, 1, 0), (0, 0, 1)),
        ((0, 0, 90), (1, 0, 0), (0, 0, -1)),
        ((90, 0, 0), (0, 1, 0), (-1, 0, 0)),
        ((-90, 0, 0), (0, 1, 0), (1, 0, 0)),
        ((0, 0, 180), (0, 1, 0), (1, 0, 0)),
    ],
)
def test_revolute_joint_frame_on_a_rotated_parent(rot, axis, x_dir):
    # upstream 0.14: the joint's frame on a turned part; noise in the turn used to flip its x direction
    p = Box(10, 10, 10).moved(Location((1, 2, 3), rot))
    j = RevoluteJoint("j", p, axis=Axis((0, 0, 0), axis))
    assert _r(Plane(j.location).x_dir) == _r(x_dir)


def test_multisection_sweep_along_a_spline():
    # DaVinci P10_tail: 7 circles along a 6-point spline; the law is only C1 at the spline's knots
    pts = [(-267.5, 0, 262.0), (-275.0, 0, 225.0), (-300.0, 0, 185.0), (-326.0, 0, 135.0), (-333.0, 0, 81.525),
           (-320.0, 0, 37.025)]
    spine = Spline(*pts, tangents=[(0, 0, -1), (0, 0, -1)])
    secs = [Plane(spine ^ (i / 6)) * Circle(11.0 - 4.0 * i / 6) for i in range(7)]
    s = sweep(secs, path=spine, multisection=True)
    assert s.is_valid
    assert s.volume == pytest.approx(62861.14, rel=1e-5)


def test_a_refused_chamfer_says_why():
    # the kernel's own reason is in the message, after upstream's words
    b = Box(10, 10, 10)
    with pytest.raises(ValueError, match=r"^Failed creating a chamfer, try a smaller length value\(s\): chamfer: the active kernel refused") as e:
        chamfer(b.edges(), length=20)
    assert str(e.value.__cause__) in str(e.value)


def test_a_refused_fillet_says_why():
    # upstream's message word for word, the kernel's own reason as a note (tracebacks print it)
    b = Box(10, 10, 10)
    with pytest.raises(ValueError, match="^Failed creating a fillet with radius of 20") as e:
        fillet(b.edges(), radius=20)
    assert e.value.__notes__ == [f"The kernel's reason: {e.value.__cause__}"]
    assert "the active kernel refused" in e.value.__notes__[0]


def test_a_refused_fillets_edges_are_looked_for_when_its_message_is_read(monkeypatch):
    import copy
    import pickle

    from build123d.topology import three_d

    asked = []
    probe = three_d._fillet_probe
    monkeypatch.setattr(three_d, "_fillet_probe", lambda *a: asked.append(a) or probe(*a))
    b = Box(20, 20, 2)
    edges = b.edges()
    with pytest.raises(ValueError) as e:
        b.fillet(3, edges)
    assert not asked  # caught, not read: no edge was tried on its own
    for edge in edges:
        edge.locate(Pos(100, 0, 0))  # the message is of the edges as they were
    said = str(e.value)
    assert "on 8 of 12 edges (no starting solution: [1] at (-10, 0, 1)," in said
    n = len(asked)
    assert n == 12
    assert e.value.args == (said,) and repr(e.value) == f"FilletError({said!r})"
    for other in (copy.copy(e.value), pickle.loads(pickle.dumps(e.value))):
        assert str(other) == said and other.__notes__ == e.value.__notes__ and isinstance(other, ValueError)
    assert len(asked) == n  # worked out once
