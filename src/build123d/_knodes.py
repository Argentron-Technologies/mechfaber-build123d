"""
What ``Shape.wrapped`` holds in the faber backend of build123d.

Upstream build123d keeps an OCCT ``TopoDS_Shape`` in ``Shape.wrapped``. Here it is one of these small
node values instead, and the geometry behind them belongs to the active kernel (ICadKernel).
Solids, shells and faces live in a kernel body (held as a fork body, topology/_kbody.py, which owns the
active kernel's opaque handle and caches its neutral topology; ``node.handle`` gives the raw handle);
edges are exact curves (kernel curve spans with their ``(kind, data)`` pieces) that remember the body edge they were
read from, so a selection taken from a part goes back to that part's fillet / chamfer by index; wires
are ordered edges; vertices are points; compounds are tuples of nodes.

Any build123d class can be built from any node (``Part(Compound(x).wrapped)`` is a common upstream
idiom), so the node kind, not the Python class, says what a shape is.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Optional


class Node:
    # loc: the Location (build123d._gp.gp_Trsf, None = identity) the geometry is placed at, composed as OCCT
    # composes a TopoDS_Shape's; tsh: the record this node is a placement of (topology/_topods.py); kept: of a
    # face / edge placed on its own, the Location under loc that an operation kept it at
    __slots__ = ("loc", "tsh", "kept")
    kind = "?"

    @property
    def handle(self) -> Any:
        """The active kernel's ICadKernel shape handle behind this node (None for curves and points)."""
        body = getattr(self, "body", None)
        return None if body is None else body._shape

    def __repr__(self) -> str:
        return f"<{type(self).__name__}>"

    # The few read-only TopoDS_Shape queries scripts and upstream tests make on ``shape.wrapped``. They answer
    # with the same meaning (see topology/_topods.py); everything else OCCT has is not here.

    def IsNull(self) -> bool:
        return self.kind == "compound" and not self.children

    def IsPartner(self, other: "Node") -> bool:
        from build123d.topology import _topods

        return isinstance(other, Node) and _topods.is_partner(self, other)

    def IsSame(self, other: "Node") -> bool:
        from build123d.topology import _topods

        return isinstance(other, Node) and _topods.is_same(self, other)

    def IsEqual(self, other: "Node") -> bool:
        from build123d.topology import _topods

        return isinstance(other, Node) and _topods.is_equal(self, other)

    def Location(self):
        from build123d._gp import TopLoc_Location

        t = getattr(self, "loc", None)
        return TopLoc_Location(t) if t is not None else TopLoc_Location()

    def Located(self, location) -> "Node":
        """A partner of this node at the given TopLoc_Location (a copy; nodes are not changed in place)"""
        from build123d.topology import _topods

        return _topods.located(self, location.Transformation())

    def Moved(self, location) -> "Node":
        """A partner of this node moved by the given TopLoc_Location (a copy)"""
        from build123d.topology import _topods

        return _topods.moved(self, location.Transformation())

    def NbChildren(self) -> int:
        if self.kind == "compound":
            return len(self.children)
        if self.kind == "wire":
            return len(self.edges)
        return 0


class VertexNode(Node):
    __slots__ = ("p",)
    kind = "vertex"

    def __init__(self, p) -> None:
        self.p = (float(p[0]), float(p[1]), float(p[2]))

    def __repr__(self) -> str:
        return f"VertexNode{self.p}"


class EdgeNode(Node):
    """One edge: a chain of exact curve pieces (almost always one). ``src`` is (body, edge index) when the
    edge was read from a body; ``fwd`` says whether it runs along that body edge."""

    __slots__ = ("pieces", "src", "fwd", "_curve")
    kind = "edge"

    def __init__(self, pieces, src: Optional[tuple[Any, int]] = None, fwd: bool = True) -> None:
        self.pieces = tuple((k, list(v)) for k, v in pieces)
        self.src = src
        self.fwd = fwd
        self._curve = None

    def __repr__(self) -> str:
        return f"EdgeNode({'+'.join(k for k, _ in self.pieces)})"


class WireNode(Node):
    __slots__ = ("edges",)
    kind = "wire"

    def __init__(self, edges) -> None:
        self.edges = tuple(edges)


class FaceNode(Node):
    """Face ``index`` of ``body`` (a fork body). A free-standing face is a one-face sheet."""

    __slots__ = ("body", "index", "_sheet", "_memo")
    kind = "face"

    def __init__(self, body: Any, index: int = 0) -> None:
        self.body, self.index = body, index
        self._sheet = None
        self._memo = None  # values worked out for this face (topology/_bridge_faces._cached), living with it

    def __repr__(self) -> str:
        return f"FaceNode({self.index})"


class ShellNode(Node):
    __slots__ = ("body",)
    kind = "shell"

    def __init__(self, body: Any) -> None:
        self.body = body


class SolidNode(Node):
    __slots__ = ("body",)
    kind = "solid"

    def __init__(self, body: Any) -> None:
        self.body = body


class CompoundNode(Node):
    __slots__ = ("children",)
    kind = "compound"

    def __init__(self, children=()) -> None:
        self.children = tuple(children)


EMPTY = CompoundNode(())


def leaves(node: Optional[Node]) -> list[Node]:
    """The non-compound nodes under a node, in order (a compound's children flattened)"""
    if node is None:
        return []
    if node.kind == "compound":
        return [n for c in node.children for n in leaves(c)]
    return [node]
