"""mechfaber_cad_kernel._native: the step 4 module functions (curves, sweeps, lofts, surfaces, splits, STEP)."""

import math

import pytest

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError


@pytest.fixture(scope="module")
def k():
    return _native.select("solidcore")


def square(z=0.0, h=5.0):
    p = [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]
    return [("line", [*p[i], *p[(i + 1) % 4]]) for i in range(4)]


def test_interpolate_and_approximate(k):
    pts = [(x, x * x / 10, 0.0) for x in (0, 2, 4, 6, 8, 10)]
    s = _native.interpolate_points(k, pts)
    assert s["degree"] == 3 and s["mults"][0] == 4 and len(s["knots"]) == 6 and not s["periodic"]
    a = _native.approximate_points(k, [(i, 2 * i, 0) for i in range(11)], 1e-6, 1, 6)
    assert a["degree"] == 1 and len(a["poles"]) == 2
    with pytest.raises(KernelError):
        _native.interpolate_points(k, [(0, 0, 0), (0, 0, 0)])
    kind, data = _native.spline_through(k, pts)
    assert kind == "nurbs" and data[2] == pytest.approx(0.0)


def test_extrude_revolve_sweep_loft(k):
    s = _native.extrude_profile(k, square(), (0, 0, 1), 5.0, 0.0, True).shape
    assert s.volume == pytest.approx(500.0)
    open_ = _native.extrude_profile(k, square(), (0, 0, 1), 5.0, 0.0, False).shape
    assert open_.counts()["solids"] == 0
    line = [("line", [2, 0, 0, 2, 0, 3])]
    r = _native.revolve_profile(k, line, (0, 0, 0), (0, 0, 1), 2 * math.pi, False).shape
    assert r.mass_properties()["area"] == pytest.approx(12 * math.pi)
    disc = [("arc", [0, 0, 0, 0, 0, 1, 1, 0, 0, 1.0, 0.0, 2 * math.pi])]
    sw = _native.sweep(k, disc, [("line", [0, 0, 0, 0, 0, 10])], "follow").shape
    assert sw.volume == pytest.approx(10 * math.pi)
    lo = _native.loft(k, [square(0.0), square(10.0)], 1, True).shape
    assert lo.volume == pytest.approx(1000.0)


def test_surfaces_and_splits(k):
    a, b = ("line", [0, 0, 0, 10, 0, 0]), ("line", [0, 10, 0, 10, 10, 0])
    assert _native.ruled_surface(k, a, b).shape.mass_properties()["area"] == pytest.approx(100.0)
    box = k.box((10, 20, 30))
    sec = _native.section(k, box, (0, 0, 5), (1, 0, 0), (0, 1, 0)).shape
    assert sec.mass_properties()["area"] == pytest.approx(200.0)
    x, y = _native.split_plane(k, box, (5, 0, 0), (0, 1, 0), (0, 0, 1), 100.0)
    assert x.shape.volume + y.shape.volume == pytest.approx(6000.0)
    assert x.lineage["tracked"]
    assert _native.split_plane(k, box, (50, 0, 0), (0, 1, 0), (0, 0, 1), 100.0) is None
    sheet = k.planar_face(square())
    cut = _native.split_face(k, sheet, 0, [("line", [0, -5, 0, 0, 5, 0])]).shape
    assert cut.counts()["faces"] == 2


def test_step_assembly(k):
    text = _native.write_step_header(k, [("block", k.box((10, 10, 10)))], "block.step", "tests")
    assert "block.step" in text
    bodies, failures = _native.read_step_assembly(k, text)
    assert not failures and len(bodies) == 1
    name, item, shape, instances = bodies[0]
    assert name == "block" and item > 0 and len(instances) == 1
    assert shape.volume == pytest.approx(1000.0)
