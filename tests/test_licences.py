"""Keeps the licences of the packages apart: what each one says, ships and depends on. Needs none of them installed."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LGPL, APACHE = "GNU LESSER GENERAL PUBLIC LICENSE", "Apache License"
INTERFACE = "mechfaber-cad-kernel"

# folder: (licence it states, {licence file: a line of its text})
PACKAGES = {
    "interface": ("LGPL-2.1-only", {"LICENSE": LGPL}),
    "adapters/solidcore": ("LGPL-2.1-only AND Apache-2.0", {"licenses/LICENSE-LGPL-2.1.txt": LGPL, "licenses/LICENSE": APACHE}),
    "build123d": ("LGPL-2.1-only AND Apache-2.0", {"LICENSE": LGPL, "LICENSE-APACHE.txt": APACHE}),
}


def project(folder):
    return tomllib.loads((ROOT / folder / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def ours(requirements):
    """The packages of this repository a list of requirements names."""
    names = {re.match(r"[\w.-]+", r)[0] for r in requirements}
    return {n for n in names if n.startswith("mechfaber-")}


def test_every_package_is_listed_here():
    assert {p.parent.relative_to(ROOT).as_posix() for pattern in ("*/pyproject.toml", "adapters/*/pyproject.toml")
            for p in ROOT.glob(pattern)} == set(PACKAGES)


@pytest.mark.parametrize("folder", PACKAGES)
def test_a_package_states_its_licence_and_ships_the_text(folder):
    stated, files = PACKAGES[folder]
    licence = project(folder)["license"]
    assert (licence if isinstance(licence, str) else licence["text"]) == stated
    for name, line in files.items():
        assert line in (ROOT / folder / name).read_text(encoding="utf-8"), name


def test_dependencies_only_point_at_the_interface():
    assert ours(project("interface")["dependencies"]) == set()
    for folder in PACKAGES.keys() - {"interface"}:
        assert ours(project(folder)["dependencies"]) == {INTERFACE}, folder


def test_the_repository_is_lgpl():
    assert LGPL in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_a_file_of_build123d_keeps_its_licence_and_a_file_of_ours_is_lgpl():
    """A file states one licence: build123d's own headers stay as they came, and the files added here say LGPL."""
    apache, lgpl = set(), set()
    for p in (ROOT / "build123d/src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "Apache" in text:
            apache.add(p.name)
        if re.search(r"Lesser General Public|LGPL", text):
            lgpl.add(p.name)
    assert not apache & lgpl
    assert {"_gp.py", "_ocp_refusal.py", "_kernel_ext.py"} <= lgpl
    assert {"build_part.py", "geometry.py", "shape_core.py"} <= apache
