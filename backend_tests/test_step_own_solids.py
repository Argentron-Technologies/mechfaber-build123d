"""STEP import: a product's own solids beside its components, and solids that could not be read."""

import pytest

import build123d as bd
from build123d import _exchange_step
from build123d.topology import _bridge


def _bodies(shape):
    return _exchange_step._leaf_geometry(shape)[0]


def test_a_products_own_solids_are_kept_beside_its_components(tmp_path, monkeypatch):
    # as Fusion writes a motor: the assembly holds the gearbox itself, and places the encoder in it
    motor = _bodies(bd.Box(10, 10, 10)) + _bodies(bd.Box(4, 4, 4))
    encoder = _bodies(bd.Box(2, 2, 2))
    shift = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 50.0], [0.0, 0.0, 0.0, 1.0]]
    products = [(1, "motor", [(b, None, 10) for b in motor], [], [(2, shift)]), (2, "encoder", [(b, None, 20) for b in encoder], [], [])]

    class Native:
        def read_step_tree(self, kernel, text):
            return products, [1], [], []

    monkeypatch.setattr(_exchange_step, "_native", Native())
    file = tmp_path / "motor.step"
    file.write_text("the tree above", encoding="utf-8")

    read = bd.import_step(file)

    assert sorted(round(s.volume, 6) for s in read.solids()) == [8, 64, 1000]
    assert read.label == "motor"
    assert [c.label for c in read.children] == ["", "encoder"]
    box = read.bounding_box()
    assert (round(box.min.X, 6), round(box.max.X, 6), round(box.max.Z, 6)) == (-5, 5, 51)


def test_a_file_with_a_solid_that_does_not_read_is_refused_by_name(tmp_path, monkeypatch):
    file = tmp_path / "two.step"
    bd.export_step(bd.Compound([bd.Box(1, 1, 1), bd.Pos(5, 0, 0) * bd.Box(1, 1, 1)]), file)
    real = _exchange_step._native.read_step_tree

    class Native:
        def read_step_tree(self, kernel, text):
            products, roots, loose, _ = real(kernel, text)
            return products, roots, loose, ["#40: a face without an outer loop"]

    monkeypatch.setattr(_exchange_step, "_native", Native())
    with pytest.raises(ValueError, match="1 of its solids could not be read: #40: a face without an outer loop"):
        bd.import_step(file)
