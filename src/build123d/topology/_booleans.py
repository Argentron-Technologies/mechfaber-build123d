"""
Booleans of build123d shapes on the faber backend: what Shape._bool_op hands to the kernel.

Upstream runs one OCCT BRepAlgoAPI algorithm on any mix of shapes. Here the operands' dimension picks the
kernel path: solids go through the kernel's 3D boolean; faces through ICadKernel ``faces_boolean`` (the faces
grouped by plane and combined by the kernel's 2D boolean); edges and wires are gathered (fuse) or trimmed by
curve intersection. Operands lying apart from the rest are kept as they are in a fuse (``overlap_groups``).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from build123d._knodes import CompoundNode, FaceNode, Node
from build123d._knodes import leaves as _leaves

from . import _bridge as kb_

_DIM = {"vertex": 0, "edge": 1, "wire": 1, "face": 2, "shell": 2, "solid": 3}
_NOPS = {"fuse": "fuse", "cut": "cut", "intersect": "common"}


def _dims(shapes: Sequence[Any]) -> set:
    return {_DIM[leaf.kind] for s in shapes for leaf in _leaves(s.wrapped)}


def _faces(op: str, fa: list, fb: list) -> list:
    """The kernel's boolean of faces (ICadKernel faces_boolean): operand faces left as they are come back as
    the same nodes"""

    every = fa + fb
    try:
        res = kb_.NK_native().faces_boolean(kb_.NK(), _NOPS[op], [kb_.face_sheet(f)._shape for f in fa],
                                            [kb_.face_sheet(f)._shape for f in fb])
    except kb_.KernelError as e:
        if e.code == "Unsupported":
            raise kb_.unsupported(f"{op} of faces: {e}") from None
        raise kb_.refused(op, e) from None
    out = []
    for r in res:
        if isinstance(r, int):
            out.append(every[r])
            continue
        S = kb_.Sheet(r.shape)
        S._cache["b3d_place_operands"] = every   # its edges an operand face had are those edges (kept)
        out.append(FaceNode(S, 0))
    return out


def _fused_edges(edges: list) -> list:
    """A fuse of curves: where curves lie on one another the overlap is kept once (OCCT's fuse shares it);
    each edge's parts on no earlier edge (the kernel's clip_curve), an edge on none of them as it is"""
    from ._intersect import clip_edges

    out: list = []
    for e in edges:
        box = kb_.node_bbox(e)
        near = [k for k in out if _boxes_meet(box, kb_.node_bbox(k))]
        if not near:
            out.append(e)
            continue
        pieces = clip_edges(e, near, "outside")
        whole = kb_.curve(e).length
        if sum(kb_.curve(p).length for p in pieces) >= whole - 1e-5 * max(1.0, whole):
            out.append(e)            # nothing of it lies on an earlier edge (a crossing is not an overlap)
            continue
        # the earlier edges it lies on are split where it leaves them: the shared parts are new edges of
        # both (OCCT's fuse), the rest of each edge its own
        for k in near:
            shared = [p for p in clip_edges(k, [e], "inside") if kb_.curve(p).length > 1e-5]
            if not shared:
                continue
            idx = next(i for i, x in enumerate(out) if x is k)
            out[idx:idx + 1] = shared + clip_edges(k, [e], "outside")
        out += pieces
    return _split_at_crossings(out)


def _split_at_crossings(edges: list) -> list:
    """Edges split where they cross or touch another inside (OCCT's fuse splits them there); an edge met
    nowhere inside stays as it is"""
    if len(edges) < 2:
        return edges
    from ._intersect import _curve_vs
    from .one_d import Edge

    boxes = [kb_.node_bbox(e) for e in edges]
    out: list = []
    for i, e in enumerate(edges):
        pts = []
        for j, o in enumerate(edges):
            if j != i and _boxes_meet(boxes[i], boxes[j]):
                pts += [n.p for n in _curve_vs(e, o, True) if n.kind == "vertex"]
        if not pts:
            out.append(e)
            continue
        edge = Edge(e)
        us = sorted({round(edge.param_at_point(p), 12) for p in pts})
        us = [u for u in us if 1e-9 < u < 1 - 1e-9]
        if not us:
            out.append(e)
            continue
        cuts = [0.0] + us + [1.0]
        out += [edge.trim(a, b).wrapped for a, b in zip(cuts, cuts[1:]) if b - a > 1e-12]
    return out


def _boxes_meet(a, b, tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return True
    return all(a[0][i] <= b[1][i] + tol and b[0][i] <= a[1][i] + tol for i in range(3))


def _fuse_apart(nodes: list, merge: bool = True) -> list:
    """A fuse of solids that keeps the operands lying apart from the rest as they are (their records and
    Locations, as OCCT's fuse does), fusing only the groups whose boxes meet (ICadKernel overlap_groups)"""
    try:
        groups = kb_.NK_native().overlap_groups(kb_.NK(), [n.body._shape for n in nodes], 1e-7)
    except kb_.KernelError as e:
        raise kb_.refused("fuse", e) from None
    out = []
    for g in groups:
        group = [nodes[i] for i in g]
        out += group if len(group) == 1 else kb_.boolean("fuse", CompoundNode(group[:1]), group[1:], merge)
    return out


def run(op: str, args: Sequence[Any], tools: Sequence[Any], merge: bool = True) -> Optional[Node]:
    """op ("fuse" / "cut" / "common") of the args with the tools: the result node, None when nothing is left"""
    from .two_d import Shell  # pylint: disable=import-outside-toplevel

    out = _run(op, args, tools, merge)
    if op == "cut" and out is not None and args and all(isinstance(s, Shell) for s in args):
        out = _as_shells(out)
    return out


def _as_shells(node: Node) -> Node:
    """The faces of a node joined into shells, one per connected group (what is left of a shell cut by
    OCCT is shells: the boolean keeps the faces joined)"""
    from .two_d import Face, Shell  # pylint: disable=import-outside-toplevel

    faces = [Face(l) for l in _leaves(node) if l.kind == "face"]
    if not faces:
        return node
    shells = [Shell(list(group)).wrapped for group in Face.sew_faces(faces)]
    return shells[0] if len(shells) == 1 else CompoundNode(shells)


def _run(op: str, args: Sequence[Any], tools: Sequence[Any], merge: bool = True) -> Optional[Node]:
    dims = _dims(args) | _dims(tools)
    kop = "intersect" if op == "common" else op
    if op == "fuse" and dims == {3}:
        leaves = [l for s in list(args) + list(tools) for l in _leaves(s.wrapped)]
        solids = _fuse_apart(leaves, merge)
        if not solids:
            return None
        return solids[0] if len(solids) == 1 else CompoundNode(solids)
    if op == "fuse" and 3 in dims:
        # OCCT's fuse takes arguments of one dimension only (its result is null otherwise)
        raise ValueError("a fuse of solids with shapes of another dimension")
    if 3 in dims and op != "fuse" and (3 not in _dims(args) or 3 not in _dims(tools)):
        from . import _intersect

        return _intersect.mixed_boolean(op, args, tools)
    if 3 in dims:
        a = CompoundNode([s.wrapped for s in args])
        if kop == "fuse" and not _dims(args) & {3}:
            a, tools = CompoundNode([s.wrapped for s in tools]), args
        solids = kb_.boolean(kop, a, [t.wrapped for t in tools], merge)
        if not solids:
            return None
        return solids[0] if len(solids) == 1 else CompoundNode(solids)
    if dims <= {2}:
        fa = [f.wrapped for s in args for f in s.faces()]
        fb = [f.wrapped for s in tools for f in s.faces()]
        faces = _faces(kop, fa, fb)
        if not faces:
            return None
        return faces[0] if len(faces) == 1 else CompoundNode(faces)
    if dims <= {1}:
        if op == "fuse":
            edges = _fused_edges([e.wrapped for s in list(args) + list(tools) for e in s.edges()])
            return edges[0] if len(edges) == 1 else CompoundNode(edges)
        from . import _intersect

        return _intersect.edges_boolean(op, args, tools)
    if op == "fuse":
        nodes = [s.wrapped for s in list(args) + list(tools)]
        return CompoundNode(nodes)
    from . import _intersect

    return _intersect.mixed_boolean(op, args, tools)
