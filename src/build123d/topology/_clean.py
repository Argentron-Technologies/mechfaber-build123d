"""
Shape.clean on the faber backend (upstream: ShapeUpgrade_UnifySameDomain): faces of one shell or solid that
lie on the same surface and share an edge are merged into one face, and edges on one curve that share a
vertex are joined - the kernel's ICadKernel ``unify_same_domain``. Loose edges and wires have their straight
runs joined where two edges meet at a point no other edge ends at (``unify_curves``).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from build123d._knodes import CompoundNode, FaceNode, Node, ShellNode, SolidNode

from . import _bridge as kb_


def _unify(shapes: list):
    try:
        return kb_.NK_native().unify_same_domain(kb_.NK(), shapes).shape
    except kb_.KernelError as e:
        raise kb_.refused("clean", e) from None


def clean_node(node: Node) -> Node:
    """node with same-domain faces merged (the node itself when there is nothing to merge)"""
    k = node.kind
    if k == "compound":
        if len(node.children) > 1 and all(c.kind == "face" for c in node.children):
            return _clean_faces(node)
        if len(node.children) > 1 and all(c.kind == "edge" for c in node.children):
            return _clean_edges(node, CompoundNode)
        kids = [clean_node(c) for c in node.children]
        if all(a is b for a, b in zip(kids, node.children)):
            return node
        out = CompoundNode(kids)
        out.loc = getattr(node, "loc", None)
        return out
    if k in ("solid", "shell"):
        return _clean_body(node)
    if k == "face":
        return _clean_face(node)
    if k == "wire":
        from build123d._knodes import WireNode

        return _clean_edges(node, WireNode)
    return node


def _clean_edges(node: Node, cls) -> Node:
    """Edges (of a compound or a wire) whose straight runs meet end to end, where no other edge ends, joined
    (the kernel's unify_curves)"""
    from build123d._knodes import EdgeNode

    edges = list(node.children if node.kind == "compound" else node.edges)
    if len(edges) < 2 or any(getattr(e, "loc", None) is not None for e in edges):
        return node
    try:
        merged = kb_.NK_native().unify_curves(kb_.NK(), [[(k, list(v)) for k, v in e.pieces] for e in edges], 1e-7)
    except kb_.KernelError as e:
        raise kb_.refused("clean", e) from None
    if len(merged) == len(edges):
        return node
    # an edge the unify left as it was stays the edge it was (its curve kind, a Bezier's say, included)
    given = [[(k, [float(x) for x in v]) for k, v in e.pieces] for e in edges]

    def kept(pcs):
        pcs = [(k, [float(x) for x in v]) for k, v in pcs]
        for e, g in zip(edges, given):
            if g == pcs:
                return e
        return EdgeNode(pcs)

    out = cls([kept(pcs) for pcs in merged])
    out.loc = getattr(node, "loc", None)
    return out


def _clean_faces(node: CompoundNode) -> Node:
    """A compound of faces with the faces on one surface that share an edge merged"""
    faces = list(node.children)
    S = kb_.Sheet(_unify([kb_.face_sheet(f)._shape for f in faces]))
    if len(S._faces) == len(faces):
        return node
    res = CompoundNode([FaceNode(S, i) for i in range(len(S._faces))])
    res.loc = getattr(node, "loc", None)
    return res


def _loop_edges(records: list) -> int:
    """How many edge uses the faces' loops have"""
    return sum(len(lp) for r in records for lp in r.loops)


def _clean_face(node: FaceNode) -> Node:
    """A face with its edges on one curve that meet at a vertex of their own joined (the kernel's
    unify_same_domain: a sketch fuse leaves a circle's closing vertex, UnifySameDomain takes it away)"""
    S = kb_.Sheet(_unify([kb_.face_sheet(node)._shape]))
    if len(S._faces) != 1 or _loop_edges(S._faces) == _loop_edges([node.body._faces[node.index]]):
        return node
    out = FaceNode(S, 0)
    out.loc = getattr(node, "loc", None)
    return out


def _clean_body(node: Node) -> Node:
    P = node.body
    shape = _unify([P._shape])
    c, before = shape.counts(), P._shape.counts()
    if c["faces"] == before["faces"] and c["edges"] == before["edges"]:
        return node
    new: Node = SolidNode(kb_.Part(shape)) if node.kind == "solid" else ShellNode(kb_._wrap_body(shape))
    new.loc = getattr(node, "loc", None)
    return new
