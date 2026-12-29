"""
Sheet metal on the faber backend: the kernel-level pieces

Upstream build123d's sheet metal (build_sheet, operations_sheet, sheet_utils)
reaches OCCT for: sewing faces into a shell (BRepBuilderAPI_Sewing), trimming
faces with solids or coplanar faces (surface booleans), the free face of a
revolved or extruded edge, the side of an edge a face's material lies on, and
the development of planar and cylindrical faces onto a plane (pcurves). This
module does each of those on the active kernel (ICadKernel), and installs
the sheet methods of upstream's ``Shell`` (``bends``, ``flats``, ``rims``,
``fold_lines``, ``_make_sheet``, ``_cut_sheet``, ``_sewn_sheet``, ``unfold``,
``extrude``, ``revolve``) on the backend's Shell. Where the backend's own
``Face.extrude`` / ``Face.revolve`` / ``Face.sew_faces`` / ``Solid.thicken``
are still refusals they are given these implementations too; an
implementation the backend already has is left alone.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d._knodes import CompoundNode, EdgeNode, FaceNode, Node, ShellNode
from build123d.build_enums import GeomType
from build123d.geometry import TOLERANCE, Axis, Matrix, Plane, Vector, VectorLike
from build123d.topology import _bridge as kb_
from build123d.topology import _bridge_faces as bf
from build123d.topology import _order
from build123d.topology import _kgeom as kg

SEW_TOLERANCE = 1e-4


# ----------------------------------------------------------------------------- bodies and wrapping


def _node(shape_or_node: Any) -> Node:
    return shape_or_node if isinstance(shape_or_node, Node) else shape_or_node.wrapped


def body_of(shape: Any) -> Any:
    """The ICadKernel shape of a face, shell or solid (one leaf)"""
    node = _node(shape)
    if isinstance(node, CompoundNode):
        leaves = [leaf for leaf in _leaves(node)]
        if len(leaves) != 1:
            raise ValueError("expected one face, shell or solid")
        node = leaves[0]
    if node.kind == "face":
        return kb_.face_sheet(node)._shape
    if node.kind in ("shell", "solid"):
        return node.body._shape
    raise ValueError(f"no kernel body for a {node.kind}")


def _leaves(node: Node) -> list[Node]:
    from build123d.topology.shape_core import _leaves as leaves  # pylint: disable=import-outside-toplevel

    return leaves(node)


def _face_map(lineage: dict) -> dict:
    """{(operand, face index): result face index} of the faces an operation kept one to one"""
    return {(op, i): out[0] for (op, kind, i), out in lineage["modified"] if kind == "face" and len(out) == 1}


def wrap(body: Any, origins: dict | None = None, operands: list | None = None) -> list:
    """build123d shapes of a kernel body: a Face for a lone face, a Shell for
    each connected open group of faces, a Solid for a closed one. With
    origins ({body face index: tag}) each shape says where the tagged faces
    went in it (_sewn_from: {tag: face index}). With operands (the face nodes a sew was given) the faces and
    edges the sew left as they were are those operands' own (topology/_topods.py kept_map), as OCCT's
    sewing returns the faces it does not modify"""
    from build123d.topology import Face, Shell, Solid  # pylint: disable=import-outside-toplevel
    from build123d._knodes import SolidNode  # pylint: disable=import-outside-toplevel

    from build123d.topology._kbody import ktopo, _rows  # pylint: disable=import-outside-toplevel

    sheet = kb_.Sheet(body)
    nf = len(sheet._faces)  # pylint: disable=protected-access
    if not nf:
        return []
    shells = _rows(ktopo(sheet)["adjacency"]["shell_faces"]) if nf > 1 else [[0]]
    out = []
    for faces in shells:
        others = [i for i in range(nf) if i not in set(faces)]
        try:
            taken = kb_.NK().remove_faces(body, others, True) if others else None
            part = taken.shape if taken is not None else body
            sewn, closed = kb_.NK().sew([part], 1e-6, True)
        except KernelError as err:
            raise kb_.refused("sheet", err) from None
        kept = kb_.Sheet(part)
        where = {i: i for i in range(nf)}
        if taken is not None:
            _keep(kept, [sheet], taken.lineage)
            where = {i: j for (_, i), j in _face_map(taken.lineage).items()}
        else:
            kept = sheet
        if operands is not None:
            kept._cache["b3d_place_operands"] = list(operands)
            kept._cache["b3d_place_faces"] = True
        if closed:
            solid = kb_.Part(sewn.shape)
            _keep(solid, [kept], sewn.lineage)
            moved = {i: j for (_, i), j in _face_map(sewn.lineage).items()}
            where = {i: moved[j] for i, j in where.items() if j in moved}
            shape = Solid(SolidNode(solid))
        elif len(faces) == 1:
            shape = Face(FaceNode(kept, 0))
        else:
            shape = Shell(ShellNode(kept))
        if origins is not None:
            shape._sewn_from = {origins[i]: j for i, j in where.items() if i in origins}  # pylint: disable=protected-access
        out.append(shape)
    return out


# ----------------------------------------------------------------------------- sewing and booleans


def sew(faces: Iterable[Any], tolerance: float = SEW_TOLERANCE) -> list:
    """Sew faces: the connected groups (Face, Shell, or Solid when closed)"""
    faces = list(faces)
    # each face the way round it is held (a face reversed by a flag turned over): the kernel orients
    # what it sews by its faces
    sheets = [kb_.oriented_sheet(_node(f)) for f in faces]
    if not sheets:
        return []
    try:
        sewn, _closed = kb_.NK().sew([s._shape for s in sheets], tolerance, True)
    except KernelError as err:
        raise kb_.refused("sew", err) from None
    body = sewn.shape
    _keep(kb_.Sheet(body), sheets, sewn.lineage)
    return wrap(body, {j: op for (op, _), j in _face_map(sewn.lineage).items()}, [_node(f) for f in faces])


def _keep(dst: Any, sources: list, lineage: dict) -> None:
    """What OCCT's sewing keeps of its faces, on an operation that keeps its operands' faces (sewing, taking
    faces out): each face's plane frame (OCCT's faces keep their Geom_Plane) and the order the faces were
    given in"""
    bf.carry_frames_by_lineage(dst, sources, lineage)
    _order.keep_order(dst, sources, lineage)


def make_shell(faces: Iterable[Any], tolerance: float = SEW_TOLERANCE):
    """One Shell from faces: a lone face in a shell of its own, several sewn

    Raises:
        ValueError: no faces, or faces that do not sew into one shell
    """
    from build123d.topology import Face, Shell  # pylint: disable=import-outside-toplevel

    faces = [f if not isinstance(f, Node) else Face(f) for f in faces]
    if not faces:
        raise ValueError("a shell needs at least one face")
    if len(faces) == 1:
        return Shell(ShellNode(kb_.face_sheet(faces[0].wrapped)))
    groups = sew(faces, tolerance)
    if len(groups) != 1:
        raise ValueError("the faces do not sew into one connected shell")
    group = groups[0]
    if isinstance(group, Face):
        return Shell(ShellNode(kb_.Sheet(kb_.handle(kb_.face_sheet(group.wrapped)))))
    if isinstance(group, Shell):
        return group
    return Shell(ShellNode(kb_.Sheet(kb_.handle(group.wrapped.body))))


def surface_boolean(op: str, face: Any, tools: Iterable[Any]) -> list:
    """The faces of a face after a boolean with solids or faces (cut, intersect, union)"""
    body = kb_.face_sheet(_node(face))._shape
    nop = {"union": "fuse", "cut": "cut", "intersect": "common"}[op]
    for tool in tools:
        for tool_body in _bodies_of(tool):
            try:
                body = kb_.NK().boolean(nop, body, [tool_body]).shape
            except KernelError as err:
                if getattr(err, "code", "") == "Empty":
                    return []
                raise kb_.refused(op, err) from None
    faces = []
    for shape in wrap(body):
        faces.extend(shape.faces())
    return faces


def _bodies_of(shape: Any) -> list[Any]:
    node = _node(shape)
    out = []
    for leaf in _leaves(node):
        if leaf.kind == "face":
            out.append(kb_.face_sheet(leaf)._shape)
        elif leaf.kind in ("shell", "solid"):
            out.append(leaf.body._shape)
    return out


# ----------------------------------------------------------------------------- faces from edges


def _curve_data(edge: Any) -> list:
    from build123d.topology import Edge, Wire  # pylint: disable=import-outside-toplevel

    data: list = []
    edges = edge.edges() if isinstance(edge, Wire) else [edge]
    for e in edges:
        data.extend(kb_.curve(e.wrapped).data())
    return data


def revolve_edge(edge: Any, angle: float, axis: Axis):
    """The surface an edge (or wire) sweeps turning ``angle`` degrees about an axis"""
    direction = axis.direction if angle >= 0 else -axis.direction  # the kernel turns positively only
    try:
        body = kg.revolve(_curve_data(edge), tuple(axis.position), tuple(direction), math.radians(abs(angle)), False)
    except KernelError as err:
        raise kb_.refused("revolve", err) from None
    return wrap(body)


def extrude_edge(edge: Any, direction: VectorLike):
    """The surface an edge (or wire) sweeps moving along a vector"""
    vec = Vector(direction)
    length = vec.length
    if length <= 0:
        raise ValueError("extrusion direction must be non-zero")
    try:
        body = kg.extrude_walls(_curve_data(edge), tuple(vec.normalized()), length)
    except KernelError as err:
        raise kb_.refused("extrude", err) from None
    return wrap(body)


def thicken(shape: Any, depth: float):
    """A solid from a face or shell offset ``depth`` along its normal"""
    from build123d.topology import Solid  # pylint: disable=import-outside-toplevel
    from build123d._knodes import SolidNode  # pylint: disable=import-outside-toplevel

    body = body_of(shape)
    try:
        solid = _native.thicken(kb_.NK(), body, float(depth), False).shape
    except KernelError as err:
        raise kb_.refused("thicken", err) from None
    return Solid(SolidNode(kb_.Part(solid)))


# ----------------------------------------------------------------------------- reading faces


def edge_key(edge: Any) -> tuple:
    """A key for an edge of a body: its body and index, else its geometry"""
    node = _node(edge)
    if isinstance(node, EdgeNode) and node.src is not None:
        return ("e", id(node.src[0]), node.src[1])
    from build123d.topology.shape_core import _geo_key  # pylint: disable=import-outside-toplevel

    return _geo_key(node)


def face_key(face: Any) -> tuple:
    """A key for a face of a body: the face's geometry record (OCCT's TShape),
    which every placement of it shares - a moved or relocated copy answers
    for the face it was moved from"""
    from build123d.topology._topods import tshape  # pylint: disable=import-outside-toplevel

    node = _node(face)
    if isinstance(node, FaceNode):
        return tshape(node)
    return ("n", id(node))


def face_normal_at(face: Any, point: VectorLike) -> Vector:
    """The face's (oriented) normal at a point on or near it"""
    return Vector(kb_.surface_normal(_node(face), tuple(Vector(point))))


def oriented_edges(face: Any) -> list[list]:
    """The face's loops as Edges in the direction the face walks them
    (material on the left about the normal)"""
    from build123d.topology import Edge  # pylint: disable=import-outside-toplevel

    return [[Edge(e) for e in loop] for loop in kb_.face_loops(_node(face))]


def _same_geometry(first, second, reverse: bool = False) -> bool:
    return all(
        (first.position_at(t) - second.position_at(1.0 - t if reverse else t)).length <= TOLERANCE
        for t in (0.0, 0.25, 0.5, 0.75, 1.0)
    )


def edge_occurrence(face: Any, edge: Any):
    """The edge as the face walks it: the same edge, else a moved copy of it"""
    from build123d.topology import Edge  # pylint: disable=import-outside-toplevel

    edge = edge if not isinstance(edge, Node) else Edge(edge)
    loops = oriented_edges(face)
    flat = [e for loop in loops for e in loop]
    key = edge_key(edge)
    for occurrence in flat:
        if edge_key(occurrence) == key:
            return occurrence
    for occurrence in flat:
        if _same_geometry(occurrence, edge) or _same_geometry(occurrence, edge, True):
            return occurrence
    # a moved copy (a partner): the same index in a body that is a moved copy
    node = _node(edge)
    if isinstance(node, EdgeNode) and node.src is not None:
        for occurrence in flat:
            onode = occurrence.wrapped
            if (
                onode.src is not None
                and onode.src[1] == node.src[1]
                and abs(occurrence.length - edge.length) <= TOLERANCE
            ):
                return occurrence
    return None


def material_side(face: Any, edge: Any) -> Vector:
    """The direction into a face's material across one of its edges: the face
    normal crossed with the edge's tangent as the face walks it, at the
    edge's middle

    Raises:
        ValueError: the edge is not an edge of the face
    """
    occurrence = edge_occurrence(face, edge)
    if occurrence is None:
        raise ValueError("the edge is not an edge of the face")
    middle = occurrence.position_at(0.5)
    tangent = occurrence.tangent_at(0.5).normalized()
    return face_normal_at(face, middle).cross(tangent)


def connected_faces(edge: Any, shell: Any, explore=None) -> list:
    """The faces of a shell that share an edge (upstream's
    topo_explore_connected_faces - ``explore`` when given - looked up where
    tests patch it)"""
    from build123d.topology import two_d, one_d  # pylint: disable=import-outside-toplevel

    if explore is None:
        explore = two_d.__dict__.get("topo_explore_connected_faces") or one_d.topo_explore_connected_faces
    found = explore(edge, shell)
    if found or not callable(getattr(shell, "faces", None)):
        return found
    # sewing makes new kernel edges, so an edge selected from the faces that
    # were sewn names its place in the sheet rather than an edge of it
    out = []
    for face in shell.faces():
        if any(_same_geometry(e, edge) or _same_geometry(e, edge, True) for e in face.edges()):
            out.append(face)
    return out


def cylinder_axis(face) -> Axis:
    """The axis of a cylindrical face, turned the way its u parameter turns about it (the frame the sheet's
    (u, v) maps take: upstream reads the face's own surface, whose frame may be left-handed where
    ``axis_of_rotation`` reports the axis OCCT stands it on)"""
    surf = face._surf()  # pylint: disable=protected-access
    if surf.kind == "cylinder":
        return Axis(surf.O, surf.Z)
    axis = face.axis_of_rotation
    if axis is None:
        raise ValueError("not a cylindrical face")
    return axis


def _shape(node):
    from build123d.topology.shape_core import _shape_of  # pylint: disable=import-outside-toplevel

    return _shape_of(node)


def faces_of(result: Any) -> list:
    """The faces in what an operation returned, whatever form it took: one
    shape, several, a compound of them, or nothing (upstream's _faces_of)"""
    from build123d.topology import Face, Shape  # pylint: disable=import-outside-toplevel

    if result is None:
        return []
    faces = []
    for shape in [result] if isinstance(result, Shape) else result:
        if shape is None or shape.is_empty:
            continue
        if isinstance(shape, Face):
            faces.append(shape)
        else:
            faces.extend(shape.faces())
    return faces


def _identity(node: Node) -> tuple:
    if isinstance(node, EdgeNode) and node.src is not None:
        return ("e", id(node.src[0]), node.src[1])
    if isinstance(node, FaceNode):
        return ("f", id(node.body), node.index)
    return ("n", id(node))


def find_same(query: Node, candidates: Iterable[Node]):
    """The candidate that is ``query`` (same body and index), else one that
    is the same geometry in the same place (upstream's find_same_topods,
    which also accepts a relocated partner)"""
    from build123d.topology.shape_core import _geo_key  # pylint: disable=import-outside-toplevel

    from build123d.topology import _topods  # pylint: disable=import-outside-toplevel

    candidates = list(candidates)
    key = _identity(query)
    for candidate in candidates:
        if candidate is query or _identity(candidate) == key or _topods.is_partner(candidate, query):
            return candidate
    # a geometry key that cannot be worked out is raised, never read as "no match"
    geo = _geo_key(query)
    for candidate in candidates:
        if _geo_key(candidate) == geo:
            return candidate
    return None


# ----------------------------------------------------------------------------- Shell's sheet methods


def _coplanar_pair(edge, sheet):
    """The two coplanar flats an edge lies between, if that is what it does."""
    from build123d.topology import Face  # pylint: disable=import-outside-toplevel

    beside = [Face(raw) if not hasattr(raw, "geom_type") else raw for raw in connected_faces(edge, sheet)]
    if len(beside) != 2 or any(f.geom_type != GeomType.PLANE for f in beside):
        return None
    normals = [f.normal_at(f.center()) for f in beside]
    if normals[0].cross(normals[1]).length > TOLERANCE:
        return None
    return beside[0], beside[1]


def _merge_coplanar_faces(faces: list, fresh: Iterable | None = None) -> tuple[list, list]:
    """Union touching coplanar faces (upstream's two_d._merge_coplanar_faces).

    With ``fresh`` given, only pairs with one of those faces in them are joined:
    material that has just arrived merges into what it touches, while a seam
    already in the sheet - a fold line - is left alone.
    """
    from build123d.topology import Face  # pylint: disable=import-outside-toplevel

    merged = list(faces)
    fresh_list = None if fresh is None else list(fresh)
    movable = [fresh_list is None or any(face.is_same(other) for other in fresh_list) for face in merged]
    records: list = []
    changed = True
    while changed:
        changed = False
        for i, first in enumerate(merged):
            if first.geom_type != GeomType.PLANE:
                continue
            for j in range(i + 1, len(merged)):
                second = merged[j]
                if (
                    second.geom_type != GeomType.PLANE
                    or not (movable[i] or movable[j])
                    or not first.is_coplanar(Plane(second))
                    or first.distance_to(second) > TOLERANCE
                ):
                    continue
                fused = first.fuse(second)
                if isinstance(fused, Face):
                    merged[i] = fused
                    movable[i] = True
                    merged.pop(j)
                    movable.pop(j)
                    if fused._history is not None:  # pylint: disable=protected-access
                        records.append(fused._history)  # pylint: disable=protected-access
                    changed = True
                    break
            if changed:
                break
    return merged, records


def _shell_bends(self):
    """The cylindrical faces of this Shell (every bend of a sheet metal shell)."""
    return self.faces().filter_by(GeomType.CYLINDER)


def _shell_flats(self):
    """The planar faces of this Shell (the flats of a sheet metal shell)."""
    return self.faces().filter_by(GeomType.PLANE)


def _shell_fold_lines(self):
    """The straight edges shared by two flats that still lie in one plane."""
    from build123d.topology import ShapeList  # pylint: disable=import-outside-toplevel

    return ShapeList(
        edge
        for edge in self.edges()
        if edge.geom_type == GeomType.LINE and _coplanar_pair(edge, self) is not None
    )


def _shell_rims(self):
    """The free edges of this sheet's flats: what ``flange`` and ``hem`` consume."""
    from build123d.topology import Face, ShapeList  # pylint: disable=import-outside-toplevel

    rims = ShapeList()
    for edge in self.edges():
        beside = connected_faces(edge, self)
        if len(beside) == 1 and Face(beside[0]).geom_type == GeomType.PLANE:
            rims.append(edge)
    return rims


def _shell_make_sheet(cls, faces, merge_coplanar=False):
    """Sew faces into a sheet metal reference shell (see upstream Shell._make_sheet)."""
    from build123d.topology import ShapeHistory  # pylint: disable=import-outside-toplevel

    face_list = list(faces)
    if merge_coplanar is True:
        face_list, _ = _merge_coplanar_faces(face_list)
    elif merge_coplanar:
        face_list, _ = _merge_coplanar_faces(face_list, merge_coplanar)
    records = [record for face in face_list if (record := ShapeHistory.of(face)) is not None]
    return cls._sewn_sheet(face_list, records)


def _shell_cut_sheet(self, *cutters):
    """Trim this sheet with cutters, keeping its flats and bends (see upstream
    Shell._cut_sheet): a Solid cuts every face it passes through, a Face only
    the planar sheet faces it is coplanar with."""
    from build123d.topology import Face, Shell  # pylint: disable=import-outside-toplevel

    remaining = list(self.faces())
    solids = [cutter for cutter in cutters if cutter._dim == 3]  # pylint: disable=protected-access
    planes = [cutter for cutter in cutters if isinstance(cutter, Face)]
    if solids:
        trimmed = []
        for face in remaining:
            trimmed.extend(surface_boolean("cut", face, solids))
        remaining = trimmed
    if planes:
        trimmed = []
        used: set[int] = set()
        for face in remaining:
            matching = [
                cutter
                for cutter in planes
                if face.geom_type == GeomType.PLANE
                and cutter.geom_type == GeomType.PLANE
                and face.is_coplanar(Plane(cutter))
            ]
            used.update(id(cutter) for cutter in matching)
            if not matching:
                trimmed.append(face)
                continue
            trimmed.extend(face_cut_coplanar(face, matching))
        if len(used) != len({id(cutter) for cutter in planes}):
            raise ValueError(
                "A Face cutter must be coplanar with a planar sheet face - use "
                "a Solid to cut across bends or curved faces"
            )
        remaining = trimmed
    return Shell._sewn_sheet(remaining, [])


def face_cut_coplanar(face, cutters) -> list:
    """A planar face less coplanar faces"""
    result = face.cut(*cutters)
    if result is None:
        return []
    return list(result.faces())


def _shell_sewn_sheet(cls, faces, records):
    """Sew faces into a sheet, check the invariant, and record the sewing."""
    from build123d.topology import ShapeHistory  # pylint: disable=import-outside-toplevel

    if not faces:
        return cls()
    for face in faces:
        if face.geom_type not in (GeomType.PLANE, GeomType.CYLINDER):
            raise ValueError("a sheet has only planar and cylindrical faces")
        if face.geom_type == GeomType.CYLINDER and (face.radius is None or face.radius <= 0):
            raise ValueError("a sheet's cylindrical faces need a positive radius")
    groups = sew(faces) if len(faces) > 1 else [faces[0]]
    if len(groups) != 1 or groups[0]._dim != 2:  # pylint: disable=protected-access
        raise ValueError("Sheet faces must sew into one connected shell")
    shell = make_shell([groups[0]]) if groups[0].__class__.__name__ == "Face" else groups[0]
    if not isinstance(shell, cls):
        shell = cls(shell.wrapped)
    if not shell.is_valid:
        raise ValueError("Sheet faces produced an invalid shell")
    if any(len(connected_faces(edge, shell)) > 2 for edge in shell.edges()):
        raise ValueError("Sheet faces produced non-manifold topology")
    record = ShapeHistory()
    for earlier in records:
        record.merge(earlier)
    # the sewing itself: each face given became a face of the shell (OCCT's sewing records it), so a face
    # rebuilt before the sewing traces on to the shell's face
    sewn_from = getattr(groups[0], "_sewn_from", None)
    if sewn_from is not None and shell.wrapped is groups[0].wrapped:
        nodes = {node.index: node for node in (f.wrapped for f in shell.faces())}
        for k, j in sewn_from.items():
            if j in nodes:
                record.add_modified(faces[k].wrapped, nodes[j])
    return shell._made_by(record.with_inputs([f.wrapped for f in faces], []))  # pylint: disable=protected-access


def _shell_unfold(self, sheet_parameters):
    """Develop this planar/cylindrical shell onto ``Plane.XY`` (see upstream Shell.unfold)."""
    # pylint: disable=import-outside-toplevel
    from build123d.sheet_utils import FaceMap, SheetMetalParameters, UnfoldOutput, _unfold_shell
    from build123d.topology import Face

    if not isinstance(sheet_parameters, SheetMetalParameters):
        raise TypeError("sheet_parameters must be a SheetMetalParameters")
    if not self:
        raise ValueError("unfold requires a non-empty Shell")
    flat, developments = _unfold_shell(self, sheet_parameters)
    face_map = FaceMap()
    for flat_face, development in developments:
        face_map[Face(flat_face)] = development.unfolded(Face(development.source))
    return UnfoldOutput(flat, face_map)


def _shell_extrude(cls, obj, direction):
    """Extrude a Wire into a Shell."""
    groups = extrude_edge(obj, direction)
    faces = [f for g in groups for f in g.faces()]
    return make_shell(faces)


def _shell_revolve(cls, profile, angle, axis):
    """Revolve a 1D profile around an axis into a Shell."""
    groups = revolve_edge(profile, angle, axis)
    faces = [f for g in groups for f in g.faces()]
    return make_shell(faces)


def _face_extrude(cls, obj, direction):
    """Extrude an Edge into a Face."""
    faces = [f for g in extrude_edge(obj, direction) for f in g.faces()]
    if len(faces) != 1:
        raise ValueError("extruding an edge gave more than one face")
    return faces[0]


def _face_revolve(cls, profile, angle, axis):
    """Revolve an Edge around an axis into a Face."""
    faces = [f for g in revolve_edge(profile, angle, axis) for f in g.faces()]
    if len(faces) != 1:
        raise ValueError("revolving an edge gave more than one face")
    return faces[0]


def _face_sew_faces(cls, faces):
    """Sew faces into the connected groups they form (each a ShapeList of faces)."""
    from build123d.topology import ShapeList  # pylint: disable=import-outside-toplevel

    return [ShapeList(group.faces()) for group in sew(list(faces))]


def _solid_thicken(cls, surface, depth: float, normal_override=None):
    """Thicken a face or shell along its normal (or the given direction)."""
    if normal_override is not None:
        normal = surface.faces()[0].normal_at(surface.faces()[0].center())
        if Vector(normal_override).dot(normal) < 0:
            depth = -depth
    return thicken(surface, depth)


def offset_surface(shape, amount: float):
    """A face or shell moved ``amount`` along its normals (kernel offset_sheet)"""
    if amount == 0:
        return shape
    try:
        body = _native.offset_sheet(kb_.NK(), body_of(shape) if len(shape.faces()) == 1 or shape.wrapped.kind != "compound"
                                    else make_shell(shape.faces()).wrapped.body._shape, float(amount)).shape
    except KernelError as err:
        raise kb_.refused("offset", err) from None
    shapes = wrap(body)
    if shape.__class__.__name__ == "Face":
        return shapes[0].faces()[0]
    return shapes[0] if shapes[0].__class__.__name__ == "Shell" else make_shell(shapes[0].faces())


def _sheet_of_face(face):
    """The sheet a face was selected from (upstream's Face._sheet_selected_from)"""
    parent = face.topo_parent
    if (
        parent is None
        or parent.is_empty
        or (len(parent.faces()) < 2 and parent.__class__.__name__ != "Shell")
    ):
        raise ValueError(
            "this face was not selected from a sheet, so its neighbours are "
            "unknown - take it from the sheet, as in sheet.flats()[0]"
        )
    return parent


def _face_fold_lines(self):
    """The straight edges this flat shares with a coplanar flat of its sheet."""
    from build123d.topology import ShapeList  # pylint: disable=import-outside-toplevel

    sheet = _sheet_of_face(self)
    out = ShapeList()
    for edge in self.edges():
        if edge.geom_type != GeomType.LINE:
            continue
        pair = _coplanar_pair(edge, sheet)
        if pair is not None and any(not other.is_same(self) for other in pair):
            out.append(edge)
    return out


def _face_rims(self):
    """The free edges of this flat: what ``flange`` and ``hem`` consume."""
    from build123d.topology import ShapeList  # pylint: disable=import-outside-toplevel

    sheet = _sheet_of_face(self)
    return ShapeList(edge for edge in self.edges() if len(connected_faces(edge, sheet)) == 1)


def _sew_shell_constructor(shell_cls) -> None:
    """Shell(faces) sews the faces where their edges coincide, as upstream; faces
    that don't make one connected shell are held as given (upstream raises)"""
    original = shell_cls.__init__
    if getattr(original, "_sheet_fallback", False):
        return

    def __init__(self, obj=None, *args, **kwargs):
        if isinstance(obj, Iterable) and not isinstance(obj, (Node, str)) and not hasattr(obj, "wrapped"):
            faces = list(obj)
            if len(faces) > 1 and all(getattr(f, "_dim", None) == 2 for f in faces):
                try:
                    groups = sew([f for shape in faces for f in shape.faces()])
                except kb_.BackendError:
                    groups = []
                if len(groups) == 1 and groups[0].__class__.__name__ in ("Shell", "Face"):
                    obj = groups[0].wrapped if groups[0].__class__.__name__ == "Shell" else make_shell(groups).wrapped
        original(self, obj, *args, **kwargs)

    __init__._sheet_fallback = True  # type: ignore[attr-defined]
    __init__.__doc__ = original.__doc__
    shell_cls.__init__ = __init__


def _is_refusal(func) -> bool:
    """Is a backend method still the 'not supported' stub?"""
    code = getattr(getattr(func, "__func__", func), "__code__", None)
    if code is None:
        return False
    return "unsupported" in code.co_names and code.co_code.__len__() < 64


def install() -> None:
    """Give the backend's Shell upstream's sheet methods, and fill in the
    edge-to-face constructors the backend still refuses"""
    # pylint: disable=import-outside-toplevel
    from build123d.topology import Face, Shell, Solid

    shell_methods = {
        "bends": _shell_bends,
        "flats": _shell_flats,
        "fold_lines": _shell_fold_lines,
        "rims": _shell_rims,
        "_cut_sheet": _shell_cut_sheet,
        "unfold": _shell_unfold,
    }
    for name, func in shell_methods.items():
        if name not in Shell.__dict__:
            setattr(Shell, name, func)
    for name, func in {"_sewn_sheet": _shell_sewn_sheet, "_make_sheet": _shell_make_sheet}.items():
        if name not in Shell.__dict__ or _is_refusal(Shell.__dict__[name]):
            setattr(Shell, name, classmethod(func))
    for cls, name, func in (
        (Shell, "extrude", _shell_extrude),
        (Shell, "revolve", _shell_revolve),
        (Face, "extrude", _face_extrude),
        (Face, "revolve", _face_revolve),
        (Face, "sew_faces", _face_sew_faces),
        (Solid, "thicken", _solid_thicken),
    ):
        current = cls.__dict__.get(name)
        if current is None or _is_refusal(current):
            setattr(cls, name, classmethod(func))
    for name, func in {"fold_lines": _face_fold_lines, "rims": _face_rims}.items():
        if name not in Face.__dict__:
            setattr(Face, name, func)
    _sew_shell_constructor(Shell)


# ----------------------------------------------------------------------------- a face's (u, v)
#
# Upstream reaches a face's parameter space through OCCT (UVFrame, uv_face,
# param_at_point, derivative_at). The sheet code only meets planes and
# cylinders, whose parameters are affine to the flat. Their frames are kept
# here: a plane's (u, v) are coordinates in ``plane_frame``; a cylinder's u is
# the angle about its axis from the direction to the face's centre, v the
# distance along the axis. The geometry is the kernel's flat development
# (surface_uv, develop_edges, write_flat_edges) on those frames as surface
# values.

_UV_SAMPLES = 32


class _Param:
    """The (u, v) system of a planar or cylindrical face, as a surface value for the kernel's flat
    development (``definition``)"""

    def __init__(self, face=None, *, origin=None, x_dir=None, z_dir=None, radius=None):
        if face is not None and face.geom_type == GeomType.PLANE:
            self.kind = "plane"
            self.frame = plane_frame(face)
            return
        self.kind = "cylinder"
        if face is not None:
            if face.geom_type != GeomType.CYLINDER:
                raise ValueError("only planar and cylindrical faces have a flat (u, v) here")
            axis = cylinder_axis(face)
            origin, z_dir, radius = axis.position, axis.direction, face.radius
            radial = face.center() - origin
            radial = radial - z_dir * radial.dot(z_dir)
            if radial.length < 1e-9:
                radial = Vector(1, 0, 0) - z_dir * z_dir.X
            x_dir = radial
        self.origin = Vector(origin)
        self.z_dir = Vector(z_dir).normalized()
        x_dir = Vector(x_dir)
        self.x_dir = (x_dir - self.z_dir * x_dir.dot(self.z_dir)).normalized()
        self.y_dir = self.z_dir.cross(self.x_dir)
        self.radius = float(radius)

    def definition(self) -> tuple:
        """The surface value: a plane in ``plane_frame``'s axes, a cylinder with u = 0 along x_dir"""
        if self.kind == "plane":
            f = self.frame
            return (1, [*f.origin, *f.x_dir, *f.y_dir], True)
        return (2, [*self.origin, *self.x_dir, *self.y_dir, self.radius], True)

    def _eval(self, u: float, v: float) -> dict:
        try:
            return _native.surface_eval(_nk(), self.definition(), [(float(u), float(v))])
        except KernelError as err:
            raise kb_.refused("surface", err) from None

    def point(self, u: float, v: float) -> Vector:
        """The surface point at (u, v) (the kernel's surface_eval)"""
        return Vector(*self._eval(u, v)["points"][0])

    def uvs(self, points) -> list[tuple[float, float]]:
        """(u, v) of points on the surface, u in [-pi, pi] (the kernel's surface_uv)"""
        uv = _native.FlatFrame.surface_uv(_nk(), self.definition(), [tuple(p) for p in points], near=(0.0, 0.0))
        return [(float(u), float(v)) for u, v in uv]

    def derivative(self, u: float, v: float, du: int, dv: int) -> Vector:
        """The first derivative in u (du=1) or v (the kernel's surface_eval)"""
        return Vector(*self._eval(u, v)["du" if du else "dv"][0])


def _nk():
    return kb_.NK()


_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def param_at_point(face, point: VectorLike, normalize: bool = False) -> tuple[float, float]:
    """The face's (u, v) at a point on it (unnormalised)"""
    del normalize
    return _Param(face).uvs([point])[0]


def derivative_at(face, u: float, v: float, du: int, dv: int, normalize: bool = False) -> Vector:
    """The derivative of the face's surface in u (du=1) or v (dv=1)"""
    del normalize
    return _Param(face).derivative(u, v, du, dv)


def uv_bounds(face) -> tuple[float, float, float, float]:
    """u min, u max, v min, v max of a face in its (u, v)"""
    node = face.wrapped
    try:
        bounds, _, _ = _native.face_uv_bounds(_nk(), node.body._shape, int(node.index), _Param(face).definition())
    except KernelError as err:
        raise kb_.refused("uv bounds", err) from None
    return tuple(bounds)


def _face_from_edges(loops, flip_to=None):
    from build123d.topology import Face, Wire  # pylint: disable=import-outside-toplevel

    face = Face(Wire(loops[0]), [Wire(loop) for loop in loops[1:]])
    if flip_to is not None and face.normal_at(face.center()).dot(flip_to) < 0:
        face = -face
    return face


def uv_face(face):
    """The face laid out in its own (u, v) as a planar face on Plane.XY (the kernel's develop_edges)"""
    from build123d.topology import uv_write as uw  # pylint: disable=import-outside-toplevel

    param = _Param(face)
    if param.kind == "plane":
        return face.moved(param.frame.location.inverse())
    loops = uw.develop(uw.kernel_frame(param.definition(), _IDENTITY), oriented_edges(face), 0.0, _UV_SAMPLES)
    return _face_from_edges(loops, Vector(0, 0, 1))


def write_uv(param: _Param, planar):
    """The faces on the surface whose (u, v) outline is a planar face on Plane.XY (outline written by the
    kernel's write_flat_edges, imprinted onto a patch of the cylinder)"""
    from build123d.topology import Edge, _split, uv_write as uw  # pylint: disable=import-outside-toplevel

    if param.kind == "plane":
        return [planar.moved(param.frame.location)]
    box = planar.bounding_box()
    u0, u1, v0, v1 = box.min.X, box.max.X, box.min.Y, box.max.Y
    line = Edge.make_line(param.point(u0, v0), param.point(u0, v1))
    patches = revolve_edge(line, math.degrees(u1 - u0), Axis(param.origin, param.z_dir))
    patch = patches[0].faces()[0]
    if abs(planar.area - (u1 - u0) * (v1 - v0)) <= 1e-9 * max(1.0, planar.area):
        return [patch]
    written, _ = uw.write(uw.kernel_frame(param.definition(), _IDENTITY), planar.edges())
    curves = []
    for image in written:
        curves.extend(kb_.curve(image.wrapped).data())
    try:
        split = kg.imprint(kb_.face_sheet(patch.wrapped), 0, curves)
    except KernelError as err:
        raise kb_.refused("write onto a cylinder", err) from None
    kept = []
    for piece in wrap(split):
        for f in piece.faces():
            # a point inside the piece, the middle of one of its triangles (its centre can sit on the
            # outline it is cut along, or outside a piece that wraps round a notch)
            u, v = param.uvs([_split._face_point(f.wrapped)])[0]  # pylint: disable=protected-access
            if planar.is_inside(Vector(u, v, 0)):
                kept.append(f)
    return kept


class SheetUVFrame:
    """A flat coordinate system laid onto a planar or cylindrical face
    (upstream's UVFrame for the surfaces sheet metal has): ``mapping`` takes a
    flat (x, y) to the face's (u, v)"""

    def __init__(self, face, mapping, param: _Param | None = None):
        self.face = face
        self.mapping = mapping
        self._param = param if param is not None else _Param(face)

    def to_uv(self, x: float, y: float) -> Vector:
        """The parameters a flat point lands on"""
        return self.mapping.multiply(Vector(x, y, 0))

    def lift(self, planar):
        """A planar face's image on the uv plane (the kernel's exact affine image)"""
        from build123d.topology import uv_write as uw  # pylint: disable=import-outside-toplevel

        frame = uw.kernel_frame(uw.XY_PLANE, self.mapping)
        loops = [uw.write(frame, loop)[0] for loop in oriented_edges(planar)]
        return _face_from_edges(loops, Vector(0, 0, 1))

    def write_face(self, planar):
        """The faces on the surface a flat planar face lands on"""
        from build123d.topology import ShapeList  # pylint: disable=import-outside-toplevel

        return ShapeList(write_uv(self._param, self.lift(planar)))


def cylinder_frame(axis_point, along, spoke, radius, mapping) -> SheetUVFrame:
    """A frame onto a cylinder given by its axis and the direction of u = 0"""
    param = _Param(origin=axis_point, x_dir=spoke, z_dir=along, radius=radius)
    return SheetUVFrame(None, mapping, param)


def plane_frame(face) -> Plane:
    """A frame on a planar face: z its normal, the origin the foot of the
    world origin, x the world X (else Y) laid on the plane - taken where the
    face was made and carried by any rigid move since, as a surface's own
    frame moves with it"""
    from build123d.topology import Face  # pylint: disable=import-outside-toplevel

    node = face.wrapped
    body = getattr(node, "body", None)
    cache = getattr(body, "_cache", None) or {}
    root, moves = cache.get("b3d_root"), cache.get("b3d_moves")
    if root is not None and moves and isinstance(node, FaceNode) and node.index < len(root._faces):
        frame = _world_plane_frame(Face(FaceNode(root, node.index)))
        points = [tuple(frame.origin), tuple(frame.origin + frame.x_dir), tuple(frame.origin + frame.z_dir)]
        for m4 in moves:
            move = Matrix([[m4[r][c] for r in range(4)] for c in range(4)])  # m4 acts on row vectors
            points = [tuple(move.multiply(Vector(p))) for p in points]
        origin, x_end, z_end = (Vector(p) for p in points)
        return Plane(origin=origin, x_dir=x_end - origin, z_dir=z_end - origin)
    return _world_plane_frame(face)


def _world_plane_frame(face) -> Plane:
    normal = face.normal_at(face.center()).normalized()
    center = face.center()
    origin = normal * center.dot(normal)  # the foot of the world origin
    for ref in (Vector(1, 0, 0), Vector(0, 1, 0)):
        x_dir = ref - normal * ref.dot(normal)
        if x_dir.length > 1e-6:
            return Plane(origin=origin, x_dir=x_dir.normalized(), z_dir=normal)
    raise ValueError("degenerate plane")  # pragma: no cover
