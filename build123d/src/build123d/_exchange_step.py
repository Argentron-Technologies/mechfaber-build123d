"""
STEP export and import with assembly structure, names, colours and units (faber backend of build123d).

Upstream build123d builds an OCCT XDE document and lets OCCT's STEP translator write it. Here the active
kernel writes and reads the whole file (ICadKernel ``write_step_tree`` / ``read_step_tree``): the product
structure, the B-rep and curve geometry, names (UTF-8), colours (predefined or RGB, transparency) and the
length unit. This module only turns build123d's assembly tree into the kernel's product nodes (names as
upstream's ``_create_xde`` gives them, each node's own or inherited colour, its location) and the kernel's
product tree back into build123d shapes.

Part of the faber backend of build123d (LGPL-2.1; see NOTICE).
"""

from __future__ import annotations

import re
import warnings
from datetime import datetime
from typing import Any

from mechfaber_cad_kernel import _native

from build123d._exchange_common import (
    default_name,
    effective_color,
    effective_names,
    is_identity,
    loc_matrix,
    local_node,
    tree_children,
)

# --------------------------------------------------------------------------------------------- writer


def _leaf_geometry(shape, scale=None) -> tuple[list[Any], list[list], list]:
    """(native bodies, curve pieces per edge, points) of a leaf shape, in its own frame (scaled about its
    origin by the gp_Trsf ``scale`` when one is given)."""
    from build123d.topology import _bridge, _topods
    from build123d.topology import _kgeom as kg
    from build123d.topology.shape_core import _leaves

    bodies, edges, points = [], [], []

    def pieces(e) -> list:
        out = []
        for pc in e.pieces:
            out.append((pc[0], [float(x) for x in pc[1]]))
        return out

    node = local_node(shape)
    if scale is not None:
        node = _topods.transformed(node, scale)
    for leaf in _leaves(node):
        k = leaf.kind
        if k in ("solid", "shell"):
            bodies.append(kg.shape_of(leaf.body))
        elif k == "face":
            bodies.append(kg.shape_of(_bridge.face_sheet(leaf)))
        elif k == "edge":
            edges.append(pieces(leaf))
        elif k == "wire":
            edges.extend(pieces(e) for e in leaf.edges)
        elif k == "vertex":
            points.append(tuple(leaf.p))
    return bodies, edges, points


def write_step(to_export, unit_name: str = "MM", timestamp: str | datetime | None = None) -> bytes:
    """The STEP file (bytes) of a shape or assembly. ``unit_name`` is the unit the shape's numbers are in
    (upstream's "shape units"): the file is written in millimetres, the geometry and locations scaled to
    them, as upstream's XDE writer does."""
    from build123d._gp import gp_Pnt, gp_Trsf
    from build123d.build_constants import UNITS_PER_METER
    from build123d.build_enums import Unit
    from build123d.topology import _bridge

    factor = 1000.0 / UNITS_PER_METER[Unit[unit_name]]
    scale = None
    if factor != 1.0:
        scale = gp_Trsf()
        scale.SetScale(gp_Pnt(0, 0, 0), factor)

    def placed(m):
        return m if scale is None else [[*r[:3], r[3] * factor] for r in m]

    names = effective_names(to_export, auto_naming=True)
    nodes: list = []

    def name_of(node) -> str:
        return names.get(id(node)) or default_name(node)

    def rgba(node):
        c = effective_color(node)
        return None if c is None else tuple(float(x) for x in tuple(c))

    def add(node, location) -> int:
        i = len(nodes)
        nodes.append(None)
        kids = tree_children(node)
        if kids:
            children = [add(child, placed(loc_matrix(child.location))) for child in kids]
            nodes[i] = (name_of(node), location, None, [], [], [], children)
        else:
            bodies, edges, points = _leaf_geometry(node, scale)
            nodes[i] = (name_of(node), location, rgba(node), bodies, edges, points, [])
        return i

    root = add(to_export, None)
    root_m = placed(loc_matrix(to_export.location))
    unit_name = "MM"
    root_place = None if is_identity(root_m, 1e-12) else (names.get(id(to_export)) or "", root_m)
    if timestamp is None:
        stamp = datetime.now().replace(microsecond=0).isoformat()
    elif isinstance(timestamp, datetime):
        stamp = timestamp.isoformat()
    else:
        stamp = str(timestamp)
    if root_place is not None and not root_place[0]:
        root_place = ("", root_m)
    try:
        text = _native.write_step_tree(_bridge.NK(), nodes, root, root_place, unit_name,
                                       to_export.label or "build123d model", stamp)
    except _bridge.KernelError as e:
        raise _bridge.refused("export_step", e) from None
    return text.encode("utf-8")


# --------------------------------------------------------------------------------------------- reader


def _location(m):
    from build123d._gp import gp_Trsf
    from build123d.geometry import Location

    return Location(gp_Trsf._of([row[:4] for row in m[:3]]))


def _is_ident4(m) -> bool:
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) <= 1e-12 for i in range(4) for j in range(4))


def _place_compound(comp, m) -> None:
    """Give an assembly Compound its own location: its node is its children placed by it."""
    from build123d._gp import gp_Trsf
    from build123d.topology import _bridge

    t = gp_Trsf._of([row[:4] for row in m[:3]])
    node = _bridge.transform_node(comp.wrapped, t)
    if node is comp.wrapped:
        from build123d._knodes import CompoundNode

        node = CompoundNode(node.children)
    node.loc = t
    comp._wrapped = node


def _is_open_surface(text: str, failure: str) -> bool:
    """Whether what could not be read (``#item: why``) is a surface model of open shells only: it bounds no
    material, so every solid of the file is there without it. A closed shell, or anything else, is not."""

    def record(item: str) -> str:
        found = re.search(rf"(?:^|;)\s*#{item}\s*=\s*([^;]*);", text, re.MULTILINE)
        return found.group(1) if found else ""

    item = re.match(r"#(\d+):", failure)
    model = re.match(r"SHELL_BASED_SURFACE_MODEL\s*\(\s*'(?:[^']|'')*'\s*,\s*\(([\s#\d,]*)\)\s*\)", record(item.group(1))) if item else None
    shells = re.findall(r"#(\d+)", model.group(1)) if model else []
    return bool(shells) and all(re.match(r"OPEN_SHELL\s*\(", record(shell)) for shell in shells)


def read_step(path: str):
    """import_step: the file's shapes as upstream returns them (see importers.import_step)."""
    from build123d._knodes import EdgeNode, FaceNode, ShellNode, SolidNode
    from build123d.geometry import Color
    from build123d.topology import Compound, Edge, Face, Shell, Solid, _bridge
    from build123d.topology import _kgeom as kg

    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        products, roots, loose, failures = _native.read_step_tree(_bridge.NK(), text)
    except _bridge.KernelError as e:
        raise ValueError(f"Failed to read STEP file {path}: {e}") from None
    surfaces = [str(f) for f in failures if _is_open_surface(text, str(f))]
    solids = [str(f) for f in failures if str(f) not in surfaces]
    if solids:
        # a part missing some of its solids is not the part: named, never left out
        raise ValueError(f"STEP file {path}: {len(solids)} of its solids could not be read: " + "; ".join(solids))
    for surface in surfaces:
        # a surface that bounds nothing takes no material with it; said, so nobody looks for it in vain
        warnings.warn(f"STEP file {path}: an open surface could not be read and is left out: {surface}", stacklevel=3)
    prod = {pd: (name, bodies, curves, kids) for pd, name, bodies, curves, kids in products}

    def leaf_shape(body):
        P = _bridge.Part(body)
        if kg.is_solid(body):
            parts = _bridge.body_solids(P) or [P]
            shapes = [Solid(SolidNode(p)) for p in parts]
            return shapes[0] if len(shapes) == 1 else Compound(shapes)
        S = _bridge.Sheet(body)
        if len(S._faces) == 1:
            return Face(FaceNode(S, 0))
        return Shell(ShellNode(S))

    def colour(c):
        return None if c is None else Color(*c)

    def gather(group):
        shapes = []
        for body, col, _ in group:
            s = leaf_shape(body)
            s.color = colour(col)
            shapes.append(s)
        if len(shapes) == 1:
            return shapes[0]
        out = Compound(shapes)
        if len({tuple(s.color) if s.color is not None else None for s in shapes}) == 1:
            out.color = shapes[0].color
        return out

    def place(shape, m) -> None:
        if _is_ident4(m):
            return
        if shape.children:
            _place_compound(shape, m)
        else:
            shape.move(_location(m))

    def geometry(bodies, curves):
        """A product's own geometry, unnamed; None when it has none."""
        if not bodies and curves:
            edges = [Edge(EdgeNode([(k, list(v)) for k, v in pieces])) for pieces, _ in curves]
            leaf = edges[0] if len(edges) == 1 else Compound(edges)
            cols = {c for _, c in curves}
            if len(cols) == 1 and None not in cols:
                leaf.color = colour(next(iter(cols)))
            return leaf
        if not bodies:
            return None
        reps: dict = {}
        for b in bodies:
            reps.setdefault(b[2], []).append(b)
        if len(reps) > 1:
            # a product whose geometry sits in several representations: one component per representation
            leaf = Compound()
            parts = []
            for group in reps.values():
                kid = gather(group)      # unnamed: a representation is not a product (OCCT names none)
                kid.label = ""
                parts.append(kid)
            leaf.children = parts
        else:
            leaf = gather(bodies)
        return leaf

    def build(pd: int, depth: int = 0):
        name, bodies, curves, kids = prod.get(pd, ("", [], [], []))
        if kids and depth < 64:
            comp = Compound()
            children = []
            own = geometry(bodies, curves)      # a product may hold solids of its own beside its components
            if own is not None:
                own.label = ""
                children.append(own)
            for child_pd, m in kids:
                sub = build(child_pd, depth + 1)
                if sub is None:
                    continue
                place(sub, m)
                children.append(sub)
            comp.children = children
            comp.label = name
            return comp
        leaf = geometry(bodies, curves)
        if leaf is not None:
            leaf.label = name
        return leaf

    root = Compound()
    top = [s for s in (build(pd) for pd in roots) if s is not None]
    for body, col in loose:
        s = leaf_shape(body)
        s.color = colour(col)
        top.append(s)
    if not top:
        raise ValueError(f"No shapes found in {path}")
    root.children = top
    if len(root.children) == 1:
        root = root.children[0]
        root.parent = None
    if isinstance(root, Compound) and len(root.children) == 1:
        placed = root.children[0]
        if (not placed.children and (placed.label == root.label or root.label.startswith("=>["))
                and root.location == _location([[1.0 if a == b else 0.0 for b in range(4)] for a in range(4)])):
            placed.parent = None
            if placed.color is None:
                placed.color = root.color
            root = placed
    return root
