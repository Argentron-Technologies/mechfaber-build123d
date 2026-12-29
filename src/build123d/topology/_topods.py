"""
TopoDS semantics on the faber backend's nodes: shared geometry ("TShape"), Location and sub-shape identity.

Upstream build123d leans on three properties of an OCCT ``TopoDS_Shape``: a shape is a geometry record (the
TShape) seen through a Location; relocating a shape (``moved`` / ``located`` / ``copy.copy``) keeps the record
and changes only the Location, so the copy is a *partner* of the original; and sub-shapes explored from a
located shape carry the composed Location. ``is_same`` is "same record, same Location", hashing follows it, and
a deep copy makes a new record.

The backend's nodes hold their geometry already placed (a moved solid is a moved kernel body), so these
semantics are kept as bookkeeping beside the geometry:

* ``node.tsh`` - the partner token: what the node is a placement of. Unset, a node is its own record;
  sub-shapes read from a kernel body are keyed by the body's token and their index in it, so every read of
  "face 3 of this solid" is the same shape, and so is face 3 of a moved copy of the solid (a partner).
* ``node.loc`` - the Location (a ``build123d._gp.gp_Trsf``, None for the identity) the geometry was placed
  at, composed as OCCT composes it: the sub-shapes of a located shape carry its Location, and a compound's
  members carry the compound's Location times their own.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Optional

from build123d._gp import gp_Trsf
from build123d._knodes import (
    CompoundNode,
    EdgeNode,
    FaceNode,
    Node,
    ShellNode,
    SolidNode,
    VertexNode,
    WireNode,
)

from . import _bridge as kb_


class Token:
    """An identity: the record a family of placed nodes / bodies are placements of"""

    __slots__ = ("__weakref__",)

    def __repr__(self) -> str:
        return f"<tshape {id(self):#x}>"


# ----------------------------------------------------------------------------- tokens


def body_token(P: Any) -> Token:
    """The record a kernel body (faber Part / Sheet) is a placement of"""
    cache = P._cache
    tok = cache.get("b3d_tsh")
    if tok is None:
        tok = cache["b3d_tsh"] = Token()
    return tok


def _face_token(P: Any, index: int) -> Any:
    if len(P._faces) == 1:
        return body_token(P)
    toks = P._cache.setdefault("b3d_face_tsh", {})
    tok = toks.get(index)
    if tok is None:
        tok = toks[index] = Token()
    return tok


def tshape(node: Node) -> Any:
    """Hashable key of the node's geometry record (shared by partners)"""
    tsh = getattr(node, "tsh", None)
    if tsh is not None:
        return tsh
    k = node.kind
    if k == "face":
        return face_key(node.body, node.index)
    if k in ("solid", "shell"):
        return (k, body_token(node.body))
    if k == "edge" and node.src is not None:
        return edge_key(node.src[0], node.src[1])
    return ("n", node)


def loc_of(node: Node) -> gp_Trsf:
    """The node's Location as a transform (a copy; the identity when unset)"""
    t = getattr(node, "loc", None)
    return gp_Trsf(t) if t is not None else gp_Trsf()


def loc_key(node: Node) -> Optional[tuple]:
    return _trsf_key(getattr(node, "loc", None))


def _trsf_key(t: Optional[gp_Trsf]) -> Optional[tuple]:
    if t is None or kb_.is_identity(t):
        return None
    return tuple(round(v, 9) + 0.0 for row in t.m for v in row)


def orientation(node: Node) -> bool:
    return getattr(node, "fwd", True)


def is_partner(a: Node, b: Node) -> bool:
    return a is b or tshape(a) == tshape(b)


def _node_kept(node: Node) -> Optional[gp_Trsf]:
    """Of a face / edge an operation kept, the Location of the operand sub-shape it is, in the frame of the
    body it is read from (the node's own Location is on top of it); None when it is not kept or unplaced"""
    kept = getattr(node, "kept", None)
    if kept is not None:
        return kept
    kind = node.kind
    if kind == "face":
        return kept_loc(node.body, "face", node.index)
    if kind == "edge" and getattr(node, "src", None) is not None:
        return kept_loc(node.src[0], "edge", node.src[1])
    return None


def _on(loc: Optional[gp_Trsf], kept: Optional[gp_Trsf]) -> Optional[gp_Trsf]:
    """The Location kept under loc, composed as OCCT composes a sub-shape's with its shape's"""
    if loc is None or kept is None:
        return kept if loc is None else loc
    return loc.Multiplied(kept)


def _same_loc_key(node: Node) -> Optional[tuple]:
    """The Location is_same compares: the node's own times, for a face / edge an operation kept, the Location
    of the operand sub-shape it is (OCCT's result keeps it, and moving the result composes with it: the bores
    one cutter made at several places stay apart wherever the part goes)"""
    return _trsf_key(_on(getattr(node, "loc", None), _node_kept(node)))


def is_same(a: Node, b: Node) -> bool:
    return a is b or (tshape(a) == tshape(b) and _same_loc_key(a) == _same_loc_key(b))


def is_equal(a: Node, b: Node) -> bool:
    return is_same(a, b) and orientation(a) == orientation(b)


def identity_key(node: Node) -> tuple:
    """What ``is_same`` compares, as one hashable value"""
    return (tshape(node), _same_loc_key(node))


def _set(node: Node, loc: Optional[gp_Trsf], tsh: Any) -> Node:
    node.loc = None if loc is None or kb_.is_identity(loc) else loc
    node.tsh = tsh
    return node


# ----------------------------------------------------------------------------- placement


def _rebody(P: Any, trsf: Optional[gp_Trsf], loc: Optional[gp_Trsf], token: Any) -> Any:
    """A body object for the placed node: transformed in the kernel (None: the same geometry), keyed by token"""
    if trsf is None or kb_.is_identity(trsf):
        Q = type(P)(kb_.handle(P))
        Q._cache.update({k: v for k, v in P._cache.items() if k not in ("b3d_tsh",)
                         and k not in ("b3d_face_tsh",)})
    else:
        Q = kb_.transform_body(P, kb_.row4(trsf))
    if token is not None:
        Q._cache["b3d_tsh"] = token
        Q._cache["b3d_kept"] = kept_map(P)   # a partner: what P kept of its operands, Q keeps too
        if "b3d_shared" in P._cache:
            Q._cache["b3d_shared"] = dict(P._cache["b3d_shared"])
    else:
        Q._cache["b3d_kept"] = {}            # a new record keeps nothing of P's operands
        Q._cache.pop("b3d_shared", None)
    return Q


def _placed(node: Node, trsf: gp_Trsf, compose: bool, keep: bool) -> Node:
    """node with its geometry moved by trsf. compose: the Location becomes trsf * loc (else it is kept);
    keep: the copy is a partner of node (else it is a new record)"""
    k = node.kind
    old = loc_of(node)
    loc = trsf.Multiplied(old) if compose else old
    tsh = tshape(node) if keep else None
    ident = kb_.is_identity(trsf)
    if k == "compound":
        new: Node = CompoundNode([_placed(c, trsf, compose, keep) for c in node.children])
    elif k == "vertex":
        new = VertexNode(node.p if ident else trsf._apply_point(node.p))
    elif k == "edge":
        if hasattr(node, "transformed"):  # exact curve edges (topology/_bridge_curves.py) place themselves
            new = node.transformed(kb_.row4(trsf))
        else:
            pieces = node.pieces if ident else kb_.transform_node(node, trsf).pieces
            new = EdgeNode(pieces, None, node.fwd)
    elif k == "wire":
        edges = [_placed(e, trsf, compose, keep) for e in node.edges]
        new = type(node)(edges, node.fwd) if hasattr(node, "transformed") else WireNode(edges)
    elif k == "face":
        P = node.body
        if len(P._faces) == 1:
            token = body_token(P) if keep else None
            new = FaceNode(_rebody(P, trsf, loc, token), node.index)
        else:
            token = _face_token(P, node.index) if keep else None
            new = FaceNode(_rebody(kb_.face_sheet(node), trsf, loc, token), 0)
    elif k in ("shell", "solid"):
        token = body_token(node.body) if keep else None
        new = (ShellNode if k == "shell" else SolidNode)(_rebody(node.body, trsf, loc, token))
    else:  # pragma: no cover
        raise TypeError(node)
    if keep and k in ("face", "edge"):
        new.kept = _node_kept(node)  # placed alone, it has left the body that says where it was kept
    return _set(new, loc, tsh)


def moved(node: Node, trsf: gp_Trsf) -> Node:
    """A partner of node placed by trsf on top of its Location (OCCT ``Moved``)"""
    return _placed(node, trsf, True, True)


def located(node: Node, target: gp_Trsf) -> Node:
    """A partner of node at Location target (OCCT ``Located``)"""
    delta = target.Multiplied(loc_of(node).Inverted())
    new = _placed(node, delta, True, True)
    new.loc = None if kb_.is_identity(target) else gp_Trsf(target)
    return new


def transformed(node: Node, trsf: gp_Trsf) -> Node:
    """A new record: node's geometry transformed by trsf under its unchanged Location
    (OCCT ``BRepBuilderAPI_Transform(shape, trsf, copy=True)``)"""
    out = _placed(node, trsf, False, False)
    if out is not None and out.kind == "compound" and trsf.IsNegative():
        out = _reverse_member_faces(out)
    return out


def _reverse_member_faces(node: Node) -> Node:
    """Under a mirror OCCT keeps a lone face's normal but reverses the faces a compound holds (their
    normals mirrored with the geometry, the faces REVERSED on their mirrored surfaces)"""
    if node.kind == "compound":
        children = [_reverse_member_faces(c) for c in node.children]
        if all(a is b for a, b in zip(children, node.children)):
            return node
        out = CompoundNode(children)
        for attr in ("loc", "tsh"):  # the compound keeps its Location and identity
            if getattr(node, attr, None) is not None:
                setattr(out, attr, getattr(node, attr))
        return out
    if node.kind == "face":
        from .two_d import Face  # pylint: disable=import-outside-toplevel

        flipped = Face(node)._flipped().wrapped
        if getattr(node, "loc", None) is not None and getattr(flipped, "loc", None) is None:
            flipped.loc = node.loc
        return flipped
    return node


def copied(node: Node) -> Node:
    """A new record with node's geometry and Location (OCCT ``BRepBuilderAPI_Copy``)"""
    return _placed(node, gp_Trsf(), False, False)


def relocation(trsf: Any) -> bool:
    """Is trsf only a change of Location (rigid, no mirror), which OCCT applies without copying"""
    s = trsf.ScaleFactor() if hasattr(trsf, "ScaleFactor") else 1.0
    return abs(abs(s) - 1.0) < 1e-9 and not trsf.IsNegative()


# ----------------------------------------------------------------------------- kept sub-shapes


_KEPT_TOL = 1e-9


def _close(a, b) -> bool:
    return all(abs(x - y) <= _KEPT_TOL * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def _same_edge(a, va, b, vb) -> bool:
    """Edge records a (corners va) and b (corners vb) the same curve between the same ends"""
    if not (_close((a.length,), (b.length,)) and _close(a.center, b.center)):
        return False
    ends_a = sorted(va[v] for v in a.vertices)
    ends_b = sorted(vb[v] for v in b.vertices)
    return all(_close(x, y) for x, y in zip(ends_a, ends_b))


def _operand_sources(P: Any, cache: dict) -> dict:
    """(kind, result index) -> [(operand body, operand index, operand Location)], from P's lineage: the
    operand faces / edges each result face / edge is the one continuation of"""
    out: dict = {}
    lin = cache.get("b3d_lineage")
    if lin is None:
        return out
    res, operands = lin
    lineage = res.lineage
    if not lineage["tracked"]:
        return out
    locs = cache.get("b3d_operand_locs") or [None] * len(operands)
    many: set = set()
    for (op, kind, i), rs in lineage["modified"]:
        if kind not in ("edge", "face") or op >= len(operands):
            continue
        if len(rs) != 1:
            many.update((kind, r) for r in rs)
            continue
        out.setdefault((kind, rs[0]), []).append((operands[op], i, locs[op]))
    for k in many:
        out.setdefault(k, []).append(None)
    return out


def kept_map(P: Any) -> dict:
    """(kind, index) -> (record key, Location), for the faces and edges of P an operation carried through
    untouched (OCCT: what a boolean does not modify keeps its TShape and Location, so it is the operand's
    sub-shape itself). From P's lineage: a result edge / face that is the one continuation of one operand edge
    / face, with the same ends and length (edge) or area and kept edges (face). A 2D boolean's faces
    (``b3d_place_operands``: the operand face nodes; the kernel keeps no lineage for it) are matched by place:
    an edge with the same ends and length as an operand face's edge is that edge."""
    cache = P._cache
    m = cache.get("b3d_kept")
    if m is not None:
        return m
    m = cache["b3d_kept"] = {}
    srcs = _operand_sources(P, cache)
    place = cache.get("b3d_place_operands")
    if not srcs and not place:
        return m
    faces, edges = P._topo()
    verts = cache["verts"]
    if place:
        cands = []
        for f in place:
            Q = f.body
            qf, qe = Q._topo()
            for e in dict.fromkeys(qf[f.index].edges):
                cands.append((Q, e, getattr(f, "loc", None), qe[e], Q._cache["verts"]))
        for r, a in enumerate(edges):
            hits = [c for c in cands if _same_edge(a, verts, c[3], c[4])]
            if len({(edge_key(c[0], c[1]), _trsf_key(c[2])) for c in hits}) == 1:
                Q, e, loc = hits[0][0], hits[0][1], hits[0][2]
                m[("edge", r)] = (edge_key(Q, e), _kept_loc(Q, "edge", e, loc))
        if cache.get("b3d_place_faces"):
            # a sew (OCCT BRepBuilderAPI_Sewing) rebuilds only the faces whose edges it merges: a face with
            # the area and the kept edges of an operand face is that face
            for r, a in enumerate(faces):
                hits = [m.get(("edge", e)) for e in a.edges]
                if None in hits:
                    continue
                kept = {(key, _trsf_key(loc)) for key, loc in hits}
                for f in place:
                    Q = f.body
                    qf = Q._topo()[0][f.index]
                    loc = getattr(f, "loc", None)
                    if len(qf.edges) != len(a.edges) or not _close((a.area,), (qf.area,)):
                        continue
                    if kept == {(edge_key(Q, e), _trsf_key(_kept_loc(Q, "edge", e, loc))) for e in qf.edges}:
                        m[("face", r)] = (face_key(Q, f.index), _kept_loc(Q, "face", f.index, loc))
                        break
        return m
    for kind in ("edge", "face"):  # edges first: a kept face has kept edges
        for (k, r), ss in srcs.items():
            if k != kind or len(ss) != 1 or ss[0] is None:
                continue
            Q, i, loc = ss[0]
            qf, qe = Q._topo()
            if kind == "edge":
                if not _same_edge(edges[r], verts, qe[i], Q._cache["verts"]):
                    continue
                m[("edge", r)] = (edge_key(Q, i), _kept_loc(Q, "edge", i, loc))
            else:
                a, b = faces[r], qf[i]
                if len(a.edges) != len(b.edges) or not _close((a.area,), (b.area,)):
                    continue
                kept = {m[("edge", e)][0] if ("edge", e) in m else None for e in a.edges}
                if None in kept or kept != {edge_key(Q, e) for e in b.edges}:
                    continue
                m[("face", r)] = (face_key(Q, i), _kept_loc(Q, "face", i, loc))
    return m


def _kept_loc(Q: Any, kind: str, index: int, loc: Any) -> Any:
    """The Location of sub-shape index of operand Q read at loc (loc times Q's own kept Location)"""
    return _on(loc, kept_loc(Q, kind, index))


def kept_loc(P: Any, kind: str, index: int) -> Any:
    """The Location a kept face / edge of P carries (its operand's), None when it is not kept or unplaced"""
    hit = kept_map(P).get((kind, index))
    return hit[1] if hit else None


def share(P: Any, kind: str, index: int, key: Any) -> None:
    """Make face / edge `index` of body P the record `key` is (a face two pieces of a split share)"""
    P._cache.setdefault("b3d_shared", {})[(kind, index)] = key


def edge_key(P: Any, index: int) -> Any:
    """The record key of edge `index` of body P"""
    shared = P._cache.get("b3d_shared")
    if shared and ("edge", index) in shared:
        return shared[("edge", index)]
    hit = kept_map(P).get(("edge", index))
    return hit[0] if hit else ("e", body_token(P), index)


def face_key(P: Any, index: int) -> Any:
    """The record key of face `index` of body P"""
    shared = P._cache.get("b3d_shared")
    if shared and ("face", index) in shared:
        return shared[("face", index)]
    hit = kept_map(P).get(("face", index))
    return hit[0] if hit else ("f", body_token(P), index)


# ----------------------------------------------------------------------------- sub-shapes


def _local_point(loc: Optional[gp_Trsf], p) -> tuple:
    q = loc.Inverted()._apply_point(p) if loc is not None else p
    return tuple(round(v, 6) + 0.0 for v in q)


def mark_sub(leaf: Node, sub: Node, root: Any = None) -> Node:
    """Give a sub-shape read from leaf the leaf's Location and a record key within it"""
    loc = getattr(leaf, "loc", None)
    if sub is leaf:
        return sub
    if getattr(sub, "loc", None) is None and loc is not None:
        sub.loc = loc
    if getattr(sub, "tsh", None) is None:
        k = sub.kind
        if k == "vertex":
            if root is None:
                root = tshape(leaf)
            # a vertex is its point (in the frame it was read in): a corner read through a face, an edge or a
            # wire is one vertex, and curves meeting at a point share it, as a joined wire's edges do in OCCT
            # (a deep copy's bodies are a family of their own: its corners are new vertices, as OCCT's copy
            # makes new TShapes, still shared among the copied shapes)
            sub.tsh = ("v", _family(leaf), _local_point(loc, sub.p))
    return sub


def _family(leaf: Node) -> Any:
    k = leaf.kind
    if k in ("solid", "shell", "face"):
        return leaf.body._cache.get("b3d_family")
    if k == "edge" and getattr(leaf, "src", None) is not None:
        return getattr(leaf.src[0], "_cache", {}).get("b3d_family")
    return None


def mark_family(node: Node, family: Any) -> Node:
    """Mark the bodies under node as one deep copy's (see _family)"""
    if node is None:
        return node
    if node.kind == "compound":
        for c in node.children:
            mark_family(c, family)
    elif node.kind in ("solid", "shell", "face"):
        node.body._cache["b3d_family"] = family
    return node


def root_of(leaf: Node) -> Any:
    """The record vertices / wires read from leaf are keyed by"""
    k = leaf.kind
    if k in ("solid", "shell", "face"):
        return body_token(leaf.body)
    if k == "edge" and leaf.src is not None:
        return body_token(leaf.src[0])
    return tshape(leaf)
