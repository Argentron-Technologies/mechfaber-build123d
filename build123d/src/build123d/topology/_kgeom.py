"""
The fork's curve, sweep, loft, surface, split and STEP constructions on ICadKernel: thin calls of the trait's step 4 methods (``mechfaber_cad_kernel._native``), returning native shape
handles the fork's bodies take as they are (``topology/_kbody.py``).

Curves cross as the pieces the fork already holds (``("line" | "arc" | "nurbs", [numbers])``); shapes as handles
(a fork body's ``_shape``). The arguments keep the old adapter's spelling, so a call site changes only its
receiver.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Sequence

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel import types as kt

from . import _kbody


def _k() -> Any:
    return _kbody.kernel()


# results' lineage until a fork body takes the handle (Part.__init__: _cache["b3d_lineage"], read by history.py
# for Select.LAST / NEW): (OpResult, operand bodies), by the handle's body
_LINEAGE: dict = {}


def _keep(res: Any, operands: Sequence = ()) -> Any:
    """The result's shape; its lineage kept for the fork body that wraps it."""
    if len(_LINEAGE) > 512:
        _LINEAGE.clear()
    _LINEAGE[res.shape.body_key] = (res, list(operands))
    return res.shape


def take_lineage(shape: Any) -> Any:
    """The (OpResult, operands) a step 4 construction left for this handle, once."""
    return _LINEAGE.pop(shape.body_key, None) if _LINEAGE else None


def _pieces(data: Sequence) -> list:
    return [(k, [float(x) for x in v]) for k, v in data]


def shape_of(h: Any) -> Any:
    """The native handle of a handle or a fork body."""
    if _kbody.is_native(h):
        return h
    return h._shape


# ------------------------------------------------------------------------------------------- curves

def interpolate(points: Sequence, degree: int = 3, start: Any = None, end: Any = None) -> tuple:
    """The kernel's spline through points: one ("nurbs", data) piece."""
    t0 = None if start is None else tuple(float(c) for c in start)
    t1 = None if end is None else tuple(float(c) for c in end)
    return _native.spline_through(_k(), [tuple(map(float, p)) for p in points], int(degree), t0, t1)


def project(shape: Any, face: int, curves: Sequence, direction: Sequence[float]) -> list:
    """The curves projected along direction onto face `face`: [[pieces] per projected curve]."""
    return _native.project_curves(_k(), shape_of(shape), int(face), _pieces(curves), tuple(direction))


# ------------------------------------------------------------------------------------------- sweeps

def extrude(curves: Sequence, direction: Sequence[float], dist: float, draft: float, cap: bool) -> Any:
    return _keep(_native.extrude_profile(_k(), _pieces(curves), tuple(direction), float(dist), float(draft), bool(cap)))


def extrude_walls(curves: Sequence, direction: Sequence[float], dist: float) -> Any:
    """The uncapped walls of a chain swept along direction, each facing direction x its curve's tangent
    (OCCT's prism faces), however the chain winds"""
    return _keep(_native.extrude_walls(_k(), _pieces(curves), tuple(direction), float(dist)))


def revolve(curves: Sequence, origin: Sequence[float], axis: Sequence[float], angle: float, cap: bool) -> Any:
    return _keep(_native.revolve_profile(_k(), _pieces(curves), tuple(origin), tuple(axis), float(angle), bool(cap)))


def sweep(profile: Sequence, path: Sequence, frame: str, up: Any, cap: bool, transition: str = "transformed") -> Any:
    """transition: how the profile crosses a corner of the path ("transformed", "right", "round")"""
    return _keep(_native.sweep(_k(), _pieces(profile), _pieces(path), frame, None if up is None else tuple(up),
                               bool(cap), transition))


def loft(sections: Sequence[Sequence], degree: int, cap: bool) -> Any:
    return _keep(_native.loft(_k(), [_pieces(s) for s in sections], int(degree), bool(cap)))


# ------------------------------------------------------------------------------------------- surfaces

def surface(spec: Any) -> Any:
    """A sheet for a mechfaber_cad_kernel.types surface spec (Ruled, Fill, Network, GridSurface, RationalGrid)."""
    k = _k()
    if isinstance(spec, kt.Ruled):
        return _keep(_native.ruled_surface(k, _pieces([spec.a])[0], _pieces([spec.b])[0]))
    if isinstance(spec, kt.Fill):
        return _keep(_native.fill_surface(k, _pieces(spec.boundary)))
    if isinstance(spec, kt.Network):
        return _keep(_native.network_surface(k, _pieces(spec.us), _pieces(spec.vs)))
    if isinstance(spec, kt.GridSurface):
        return _keep(_native.grid_surface(k, spec.points, int(spec.rows), int(spec.cols), bool(spec.interpolate)))
    if isinstance(spec, kt.RationalGrid):
        return _keep(_native.rational_grid_surface(k, spec.points, [float(w) for w in spec.weights], int(spec.rows),
                                                   int(spec.cols), int(spec.u_degree), int(spec.v_degree)))
    raise TypeError(f"surface: {type(spec).__name__}")


def face(loops: Sequence) -> Any:
    """Planar face(s) bounded by closed loops of pieces."""
    return _k().planar_face(_pieces(loops))


def sew(shapes: Sequence, tol: float) -> tuple:
    return _k().sew([shape_of(s) for s in shapes], float(tol))


def is_solid(h: Any) -> bool:
    return shape_of(h).counts()["solids"] > 0


# ------------------------------------------------------------------------------------------- splits

def imprint(shape: Any, face: int, curves: Sequence) -> Any:
    """The body with face `face` split along curves lying on it (lineage against `shape`, a fork body)."""
    return _keep(_native.split_face(_k(), shape_of(shape), int(face), _pieces(curves)), [shape])


def split(shape: Any, origin: Sequence[float], x_dir: Sequence[float], y_dir: Sequence[float], extent: float):
    """(behind, in front) of the plane bounded at +-extent, or None when it misses (lineage against `shape`, a fork
    body)."""
    r = _native.split_plane(_k(), shape_of(shape), tuple(origin), tuple(x_dir), tuple(y_dir), float(extent))
    return None if r is None else tuple(_keep(x, [shape]) for x in r)


# ------------------------------------------------------------------------------------------- STEP

def read_step(text: str) -> list:
    """[(name, item, shape, [instance placements])] and failures of a STEP file's solids."""
    return _native.read_step_assembly(_k(), text)
