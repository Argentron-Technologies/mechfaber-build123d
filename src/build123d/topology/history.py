"""
build123d topology

name: history.py
by:   Gumyr (upstream); faber backend rewrite

desc:
    What an operation did to its inputs' sub-shapes, for Select.LAST and Select.NEW.

    Upstream build123d reads OCCT's Generated / Modified records. The faber backend reads the kernel's
    lineage (ICadKernel: which operand face / edge / vertex each result face / edge / vertex continues,
    and which are new) for every operation that went through ICadKernel. Operations still on the old
    layer keep no lineage: for them the same relation is read off the geometry - a sub-shape of the
    result *descends* from an input sub-shape when it is that sub-shape untouched or a rebuilt (trimmed,
    split) piece of it: a face on the same surface inside the input face, an edge on the input edge, a
    vertex at an input vertex. Upstream's rules then apply unchanged: a sub-shape is LAST when it descends
    from something the operation brought in, or from no input at all; NEW when it descends from no input.

license:

    Copyright 2025 Gumyr

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from typing_extensions import Self

_TOL = 1e-6


def tracked_subshapes(shapes: Iterable[Any]) -> list[Any]:
    """The sub-shapes of the given nodes a record can say something about: solids, faces, edges, vertices"""
    from .shape_core import _topods_entities

    out = []
    for s in shapes:
        for kind in ("solid", "face", "edge", "vertex"):
            out += _topods_entities(s, kind)
    return out


def _bodies_of(root: Any) -> list:
    """The distinct bodies under a node, in traversal order"""
    from .shape_core import _leaves

    out: list = []
    for leaf in _leaves(root):
        body = getattr(leaf, "body", None)
        if body is not None and all(body is not b for b in out):
            out.append(body)
    return out


def _index_key(node: Any, bodies: list) -> tuple | None:
    """A sub-shape as (kind, which body, index in that body): what a placed or transformed copy keeps of
    the shape it was made from (the kernel moves and transforms a body without renumbering it)"""
    if node.kind == "face":
        body, index = node.body, node.index
    elif node.kind == "edge" and node.src is not None:
        body, index = node.src
    elif node.kind == "vertex":
        for body in bodies:
            corners = body.vertices()
            if node.p in corners:
                index = corners.index(node.p)
                break
        else:
            return None
    elif node.kind == "solid":
        body, index = node.body, 0
    else:
        return None
    for ordinal, b in enumerate(bodies):
        if b is body:
            return (node.kind, ordinal, index)
    return None


def correspondence(copy_root: Any, base_root: Any) -> dict:
    """Each tracked sub-shape of a placed or transformed copy (by identity key) mapped to the sub-shape of the
    shape it was made from, so the copy answers Select.LAST / NEW from the record made for that shape"""
    from . import _topods

    base_bodies = _bodies_of(base_root)
    base = {}
    for node in tracked_subshapes([base_root]):
        key = _index_key(node, base_bodies)
        if key is not None:
            base.setdefault(key, node)
    copy_bodies = _bodies_of(copy_root)
    out = {}
    for node in tracked_subshapes([copy_root]):
        key = _index_key(node, copy_bodies)
        if key in base:
            out[_topods.identity_key(node)] = base[key]
    return out


class _Inputs:
    """The sub-shapes of a set of input nodes, by kind, for descent queries"""

    def __init__(self, nodes: Iterable[Any]):
        self.nodes = [n for n in nodes if n is not None]
        self._by_kind: dict[str, list] = {}

    def of(self, kind: str) -> list:
        hit = self._by_kind.get(kind)
        if hit is None:
            from .shape_core import _topods_entities

            hit = self._by_kind[kind] = [x for n in self.nodes for x in _topods_entities(n, kind)]
        return hit


def _bbox_near(a, b, tol=1e-6) -> bool:
    from . import _bridge as kb_

    ba, bb = kb_.node_bbox(a), kb_.node_bbox(b)
    if ba is None or bb is None:
        return True
    return all(ba[0][i] <= bb[1][i] + tol and bb[0][i] <= ba[1][i] + tol for i in range(3))


def _identical(node: Any, inputs: _Inputs) -> bool:
    """Is node one of the inputs' sub-shapes itself (the same record)"""
    from . import _topods

    if node.kind not in ("vertex", "edge", "face", "wire", "shell", "solid"):
        return False
    return any(_topods.is_partner(x, node) for x in inputs.of(node.kind))


def _descends(node: Any, inputs: _Inputs) -> bool:
    """Is node an input sub-shape, untouched or rebuilt into a piece of it"""
    from . import _bridge as kb_
    from . import _topods
    from ._intersect import _dist_to, _inside

    k = node.kind
    if k == "vertex":
        return any(math.dist(node.p, v.p) <= _TOL for v in inputs.of("vertex"))
    if k == "edge":
        c = kb_.curve(node)
        mid, t = c.point_at(0.5), c.tangent_at(0.5)
        for e in inputs.of("edge"):
            if _topods.is_partner(e, node):
                return True
            if not _bbox_near(node, e):
                continue
            if _dist_to(e, mid) <= _TOL and _dist_to(e, c.start) <= _TOL and _dist_to(e, c.end) <= _TOL:
                return True
        return False
    if k == "face":
        from ._split import _face_point

        p = _face_point(node)
        n = kb_.surface_normal(node, p)
        for f in inputs.of("face"):
            if _topods.is_partner(f, node):
                return True
            if not _bbox_near(node, f):
                continue
            if not _inside(f, p):
                continue
            nf = kb_.surface_normal(f, p)
            if abs(abs(sum(a * b for a, b in zip(n, nf))) - 1) < 1e-6:
                return True
        return False
    # OCCT records rebuilt vertices, edges and faces only: a wire, shell or solid descends when untouched
    from .shape_core import _geo_key

    if k in ("wire", "shell", "solid"):
        key = _geo_key(node)
        return any(_topods.is_partner(x, node) or _geo_key(x) == key for x in inputs.of(k))
    return False


class ShapeHistory:
    """What an operation did to its inputs (geometric stand-in for upstream's kernel record)"""

    def __init__(self, before: Iterable[Any] = (), brought: Iterable[Any] = ()) -> None:
        self.before = list(before)
        self.brought = list(brought)
        self._modified: list[tuple[Any, Any]] = []
        self._ib: _Inputs | None = None
        self._in: _Inputs | None = None

    @classmethod
    def of(cls, *shapes: object) -> ShapeHistory | None:
        """The record one of the shapes carries (a new, empty one when none does)"""
        for s in shapes:
            h = getattr(s, "_history", None)
            if isinstance(h, ShapeHistory):
                return h
        return cls()

    def add_modified(self, before: Any, after: Any) -> Self:
        """Note that an input sub-shape became a sub-shape of the result"""
        self._modified.append((before, after))
        return self

    def merge(self, later: ShapeHistory | None) -> Self:
        if later is not None and later is not self:
            self._modified += later._modified
        return self

    def with_inputs(self, before: Iterable[Any], brought_in: Iterable[Any]) -> Self:
        """Say which inputs were already there and which were brought in (this record, changed)"""
        self.before = list(before)
        self.brought = list(brought_in)
        self._ib = self._in = None
        self._sides = None
        return self

    def _before(self) -> _Inputs:
        if self._ib is None:
            self._ib = _Inputs(self.before)
        return self._ib

    def _brought(self) -> _Inputs:
        if self._in is None:
            self._in = _Inputs(self.brought)
        return self._in

    def _recorded(self, node: Any, inputs: list) -> bool:
        from . import _topods

        return any(_topods.is_same(after, node) and any(_topods.is_partner(before, i) for i in inputs)
                   for before, after in self._modified)

    def _side_ids(self) -> tuple[set, set]:
        """The bodies (by handle identity) of the solids before the operation and of those brought in"""
        hit = getattr(self, "_sides", None)
        if hit is None:
            from . import _bridge as kb_
            from .shape_core import _leaves

            def ids(nodes):
                return {kb_.body_id(l.body) for n in nodes if n is not None for l in _leaves(n)
                        if l.kind in ("solid", "shell")}

            hit = self._sides = (ids(self.before), ids(self.brought))
        return hit

    def _lineage(self, node: Any):
        """What the kernel's lineage says of a face / edge / vertex of the result: "new" (made by the operation),
        "brought" / "before" (continues a sub-shape of an operand brought in / already there), or None (no
        lineage for it, or an operand that is neither: the geometric reading decides)"""
        body, index = _body_index(node, self.result)
        lm = _lineage_map(body)
        if lm is None:
            return None
        origins, fresh, op_ids, tracked, _ = lm
        if not tracked:
            return None
        if (node.kind, index) in fresh:
            return "new"            # a construction from curves (no shape operand) makes all it has
        if not op_ids:
            return None
        ops = origins.get((node.kind, index))
        if not ops:
            return None
        before, brought = self._side_ids()
        sides = set()
        for o in ops:
            oid = op_ids[o]
            if oid in brought:
                sides.add("brought")
            elif oid in before:
                sides.add("before")
            else:
                return None
        return "brought" if "brought" in sides else "before"

    def _generated_sources(self, node: Any) -> set | None:
        """The operand sub-shapes the kernel's lineage says a face / edge / vertex of the result was generated
        from (OCCT's Generated: a fillet face from its edge), as (operand body id, kind, index); None when no
        tracked lineage covers it (the geometric reading decides)"""
        body, index = _body_index(node, self.result)
        lm = _lineage_map(body)
        if lm is None or not lm[3] or not lm[2]:
            return None
        op_ids, sources = lm[2], lm[4]
        return {(op_ids[op], kind, i) for op, kind, i in sources.get((node.kind, index), ())}

    def is_last(self, node: Any) -> bool:
        """Did the operation bring this sub-shape of the result in, or create it?"""
        # an input sub-shape carried through untouched is that input's, whatever lies on it
        if _identical(node, self._brought()):
            return True
        if node.kind != "vertex" and _identical(node, self._before()):  # a corner is shared by its edges
            return False
        said = self._lineage(node)
        if said is not None:
            return said != "before"
        if _descends(node, self._brought()):
            return True
        return not _descends(node, self._before())

    def is_new(self, node: Any) -> bool:
        """Did this sub-shape of the result exist in no input, in any form?"""
        if self._modified and any(after is node for _, after in self._modified):
            return False
        if _identical(node, self._brought()) or _identical(node, self._before()):
            return False
        said = self._lineage(node)
        if said is not None:
            return said == "new"
        return not (_descends(node, self._brought()) or _descends(node, self._before()))

    # ---- upstream's queries from the input side (geometric: the result the record was made for) ----

    @classmethod
    def from_relocation(cls, before: Any, after: Any) -> ShapeHistory:
        """The record of a relocation: every tracked sub-shape of before became its partner in after"""
        h = cls([before], [])
        h.result = after
        from . import _topods

        if _topods.loc_key(before) != _topods.loc_key(after):
            # each sub-shape became the occurrence of its TShape moved as the whole was (a compound can hold
            # one TShape at several Locations)
            motion = _topods.loc_of(after).Multiplied(_topods.loc_of(before).Inverted())
            by_key = {}
            for s in tracked_subshapes([after]):
                by_key.setdefault(_topods.identity_key(s), s)
            for sub in tracked_subshapes([before]):
                s = by_key.get(_topods.identity_key(_topods.moved(sub, motion)))
                if s is not None:
                    h._modified.append((sub, s))
        return h

    @property
    def wrapped(self) -> "_HistoryView":
        """The record under upstream's name for its OCCT BRepTools_History: the same queries, answered here"""
        return _HistoryView(self)

    @property
    def result(self) -> Any:
        return getattr(self, "_result", None)

    @result.setter
    def result(self, node: Any) -> None:
        self._result = node

    def _result_subs(self, kind: str) -> list:
        from .shape_core import _topods_entities

        r = self.result
        return [] if r is None else _topods_entities(r, kind)

    def modified(self, node: Any) -> list:
        """What an input sub-shape was rebuilt into, if anything (untouched: nothing); a solid, shell or wire
        only as the record holds it (a relocation)"""
        from . import _topods

        if node.kind not in ("vertex", "edge", "face", "wire", "shell", "solid"):
            return []
        # a shape is the TShape at its Location, as OCCT's history maps compare them (IsSame)
        recorded = [after for before, after in self._modified if _topods.is_same(before, node)]
        if recorded:
            # through every later rebuild merged into this record, as OCCT's merged history composes them
            out, todo, seen = [], list(recorded), set()
            while todo:
                s = todo.pop(0)
                key = _topods.identity_key(s)
                if key in seen:
                    continue
                seen.add(key)
                later = [after for before, after in self._modified
                         if _topods.is_same(before, s) and _topods.identity_key(after) != key]
                if later:
                    todo += later
                else:
                    out.append(s)
            return out
        if node.kind not in ("vertex", "edge", "face"):
            return []
        one = _Inputs([node])
        out = []
        for s in self._result_subs(node.kind):
            if _topods.is_partner(s, node) or _same_geometry(s, node):
                return []
            if _descends(s, one):
                out.append(s)
        return out

    def generated(self, node: Any) -> list:
        """What was made from an input sub-shape: the result's new edges lying on an input face, the new
        vertices on an input edge or face"""
        if node.kind not in ("edge", "face"):
            return []
        from . import _bridge as kb_
        from ._intersect import _inside

        body, index = _body_index(node, None)
        if body is not None:
            key = (kb_.body_id(body), node.kind, index)
            said, out = False, []
            for kind in ("face", "edge", "vertex"):
                for s in self._result_subs(kind):
                    src = self._generated_sources(s)
                    if src is not None:
                        said = True
                        if key in src:
                            out.append(s)
            if said:
                return out

        kinds = ("edge", "vertex") if node.kind == "face" else ("vertex",)
        out = []
        for kind in kinds:
            for s in self._result_subs(kind):
                if not self.is_new(s):
                    continue
                pts = [s.p] if kind == "vertex" else [_mid(s)]
                if all(_inside(node, p) for p in pts):
                    out.append(s)
        return out

    def is_removed(self, node: Any) -> bool:
        """Was an input sub-shape removed by the operation (nothing of it is in the result)?"""
        if self.result is None or node.kind not in ("vertex", "edge", "face"):
            return False
        from . import _topods

        if any(_topods.is_partner(s, node) or _same_geometry(s, node) for s in self._result_subs(node.kind)):
            return False
        return not self.modified(node)

    def trace(self, inputs: Iterable[Any]) -> "Trace":
        """The record read from the result's side for the given inputs"""
        return Trace(self, inputs)


def _body_index(node: Any, result: Any) -> tuple[Any, Any]:
    """(body, index) of a face / edge / vertex read from a body (a vertex, a point snapped to its body's corners,
    looked up among the corners of result's bodies that carry a lineage); (None, None) otherwise."""
    if node.kind == "face":
        return node.body, node.index
    if node.kind == "edge" and node.src is not None:
        return node.src
    if node.kind == "vertex" and result is not None:
        from .shape_core import _leaves

        for leaf in _leaves(result):
            if leaf.kind in ("solid", "shell") and "b3d_lineage" in leaf.body._cache:
                corners = leaf.body.vertices()
                if node.p in corners:
                    return leaf.body, corners.index(node.p)
    return None, None


class _HistoryView:
    """ShapeHistory.wrapped: BRepTools_History's queries (the fork's nodes answer TopoDS_Shape's IsSame /
    IsPartner the same way) over the record's inputs"""

    def __init__(self, history: ShapeHistory):
        self._h = history

    def _inputs(self) -> list:
        return tracked_subshapes(self._h.before + self._h.brought)

    def Modified(self, shape: Any) -> list:  # noqa: N802
        return self._h.modified(shape)

    def Generated(self, shape: Any) -> list:  # noqa: N802
        return self._h.generated(shape)

    def IsRemoved(self, shape: Any) -> bool:  # noqa: N802
        return self._h.is_removed(shape)

    def HasModified(self) -> bool:  # noqa: N802
        return any(self._h.modified(s) for s in self._inputs())

    def HasGenerated(self) -> bool:  # noqa: N802
        return any(self._h.generated(s) for s in self._inputs())

    def HasRemoved(self) -> bool:  # noqa: N802
        return any(self._h.is_removed(s) for s in self._inputs())


def _lineage_map(body: Any):
    """The lineage of the operation that made body, read once (the kernel computes it when first asked):
    (origins: (kind, result index) -> operand numbers it continues, fresh result entities, operand body ids,
    tracked, sources: (kind, result index) -> operand (number, kind, index) it was generated from); None when
    the body carries no lineage"""
    cache = getattr(body, "_cache", None)
    lin = cache.get("b3d_lineage") if cache else None
    if lin is None:
        return None
    lm = cache.get("b3d_lineage_map")
    if lm is None:
        from . import _bridge as kb_

        res, operands = lin
        lineage = res.lineage
        origins: dict = {}
        for (op, kind, i), rs in lineage["modified"]:
            for r in rs:
                origins.setdefault((kind, r), set()).add(op)
        sources: dict = {}
        for (op, kind, i), gk, rs in lineage["generated"]:
            for r in rs:
                sources.setdefault((gk, r), set()).add((op, kind, i))
        ops = [kb_.body_id(p) for p in operands] if lineage["tracked"] else []
        lm = cache["b3d_lineage_map"] = (origins, set(lineage["fresh"]), ops, bool(lineage["tracked"]), sources)
    return lm


def _mid(edge):
    from . import _bridge as kb_

    return kb_.curve(edge).point_at(0.5)


def _same_geometry(a, b) -> bool:
    from . import _bridge as kb_
    from .shape_core import _geo_key

    try:
        return _geo_key(a) == _geo_key(b)
    except kb_.CLEAN_ERRORS + (ValueError,):
        return False


class Trace:
    """A record read from the result's side, for one set of inputs"""

    def __init__(self, history: ShapeHistory, inputs: Iterable[Any]):
        self.history = history
        self.inputs = _Inputs(list(inputs))

    def is_untouched(self, node: Any) -> bool:
        if node.kind not in ("vertex", "edge", "face", "solid", "shell", "wire"):
            return False
        return _identical(node, self.inputs) or any(_same_geometry(node, x) for x in self.inputs.of(node.kind))

    def is_modified(self, node: Any) -> bool:
        return not self.is_untouched(node) and node.kind in ("vertex", "edge", "face") and _descends(node, self.inputs)

    def is_generated(self, node: Any) -> bool:
        if self.is_untouched(node) or self.is_modified(node):
            return False
        src = self.history._generated_sources(node)
        if src is not None:
            from . import _bridge as kb_
            from .shape_core import _leaves

            ids = {kb_.body_id(l.body) for n in self.inputs.nodes for l in _leaves(n) if l.kind in ("solid", "shell")}
            return any(s[0] in ids for s in src)
        from ._intersect import _inside

        if node.kind == "edge":
            p = _mid(node)
            return any(_inside(f, p) for f in self.inputs.of("face"))
        if node.kind == "vertex":
            return any(_inside(e, node.p) for e in self.inputs.of("edge")) or any(
                _inside(f, node.p) for f in self.inputs.of("face"))
        return False

    def is_descendant(self, node: Any) -> bool:
        return self.is_untouched(node) or self.is_modified(node) or self.is_generated(node)
