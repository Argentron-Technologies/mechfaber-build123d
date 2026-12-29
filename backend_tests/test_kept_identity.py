"""Faces and edges a cut keeps of one cutter used at several places stay distinct wherever the part goes."""

import pytest

from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    Cylinder,
    GeomType,
    Location,
    Locations,
    Mode,
    Pos,
    Rot,
)

UP = (Align.CENTER, Align.CENTER, Align.MIN)
HOLES = [(-20, -8, 0), (20, -8, 0), (-20, 8, 0), (20, 8, 0)]


@pytest.fixture(name="plate")
def _plate():
    # cutters exactly as long as the plate is thick: each bore is the cutter's own side face, kept
    with BuildPart() as p:
        Box(50, 22, 7, align=UP)
        with Locations(*HOLES):
            Cylinder(1.25, 7, align=UP, mode=Mode.SUBTRACT)
    return p.part


def _whole(part):
    bores = part.faces().filter_by(GeomType.CYLINDER)
    return len(part.faces()), len(bores), len(part.edges()), len({hash(f) for f in part.faces()})


PLACED = {
    "moved": lambda p: p.moved(Location((5, 0, 0))),
    "Pos": lambda p: Pos(5, 0, 0) * p,
    "rotated": lambda p: Rot(10, 20, 30) * p,
    "half turn": lambda p: p.rotate(Axis.Z, 180),
    "moved twice": lambda p: p.moved(Location((5, 0, 0))).moved(Location((1, 2, 3), (0, 0, 90))),
    "located": lambda p: p.located(Location((1, 2, 3), (40, 0, 0))),
    "located after a move": lambda p: p.moved(Location((5, 0, 0))).located(Location((1, 2, 3))),
    "located at the origin": lambda p: p.moved(Location((5, 0, 0))).located(Location()),
}


@pytest.mark.parametrize("place", PLACED.values(), ids=PLACED.keys())
def test_a_placed_part_keeps_every_face_and_edge(plate, place):
    assert _whole(plate) == (10, 4, 24, 10)
    assert _whole(place(plate)) == (10, 4, 24, 10)


def test_a_part_moved_there_and_back_is_made_of_the_same_faces(plate):
    back = plate.moved(Location((5, 0, 0))).moved(Location((-5, 0, 0)))
    assert set(back.faces()) == set(plate.faces())
    assert set(back.edges()) == set(plate.edges())


@pytest.mark.parametrize("kind", ["faces", "edges"])
def test_a_sub_shape_moved_alone_is_the_moved_parts(plate, kind):
    move = Location((5, 1, 2), (10, 20, 30))
    alone = [s.moved(move) for s in getattr(plate, kind)()]
    there = getattr(plate.moved(move), kind)()
    assert [there.index(s) for s in alone] == list(range(len(there)))
    # and it is itself again when it comes back, by a second step
    home = [s.located(Location()) for s in alone]
    assert home == list(getattr(plate, kind)())


def test_a_moved_part_cut_again_keeps_its_bores(plate):
    slot = Pos(5, 0, 0) * Box(4, 4, 30)
    for part in (plate - slot, plate.moved(Location((5, 0, 0))) - slot):
        assert _whole(part)[1] == 4
        assert _whole(part) == _whole(part.moved(Location((0, 0, 9), (0, 30, 0))))


def test_a_cut_keeps_the_faces_of_the_moved_part_it_cuts(plate):
    moved = plate.moved(Location((5, 0, 0)))
    cut = moved - Pos(5, 0, 0) * Box(4, 4, 30)
    bores = cut.faces().filter_by(GeomType.CYLINDER)
    assert set(bores) == set(moved.faces().filter_by(GeomType.CYLINDER))
