"""The native format keeps every solid of a compound as it is: its own faces and shells, in order."""

import io

import pytest

from build123d import Box, Compound, Location, Pos, Sphere, export_brep, import_brep
from build123d._kernel_ext import export_native, import_native

GROUPS = {
    # sharing one whole face, part of a face, an edge, and nothing
    "face": lambda: [Box(10, 10, 10), Pos(10, 0, 0) * Box(10, 10, 10)],
    "part of a face": lambda: [Box(10, 10, 10), Pos(7, 2, 0) * Box(4, 4, 4)],
    "edge": lambda: [Box(10, 10, 10), Pos(10, 10, 0) * Box(10, 10, 10)],
    "apart": lambda: [Box(10, 10, 10), Pos(30, 0, 0) * Box(1, 2, 3)],
    "one inside another": lambda: [Box(10, 10, 10), Sphere(2)],
    "overlapping": lambda: [Box(10, 10, 10), Pos(5, 0, 0) * Box(10, 10, 10)],
    "four in a row": lambda: [Pos(10 * i, 0, 0) * Box(10, 10, 5 + i) for i in range(4)],
}


def _native(shape, path):
    export_native(shape, path)
    return import_native(path)


def _brep(shape, path):
    export_brep(shape, path)
    return import_brep(path)


def _buffer(shape, _path):
    buffer = io.BytesIO()
    export_brep(shape, buffer)
    buffer.seek(0)
    return import_brep(buffer)


@pytest.mark.parametrize("trip", [_native, _brep, _buffer])
@pytest.mark.parametrize("group", GROUPS.values(), ids=GROUPS.keys())
def test_solids_come_back_as_they_went(tmp_path, group, trip):
    compound = Compound(group()).moved(Location((1, 2, 3), (10, 20, 30)))
    back = trip(compound, tmp_path / "x.brep")
    assert len(back.faces()) == len(compound.faces())
    assert len(back.shells()) == len(compound.shells())
    assert [s.volume for s in back.solids()] == pytest.approx([s.volume for s in compound.solids()], rel=1e-9)
    for a, b in zip(back.solids(), compound.solids()):
        assert (a.center() - b.center()).length < 1e-9
        assert len(a.faces()) == len(b.faces())


def test_a_compound_written_again_is_the_same_file(tmp_path):
    first = _native(Compound(GROUPS["face"]()), tmp_path / "a")
    export_native(first, tmp_path / "b")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
