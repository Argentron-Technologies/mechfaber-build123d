"""
OCP (OpenCascade's Python binding) refused, with the build123d replacement named.

This build123d does not run on OCCT: ``Shape.wrapped`` is the active kernel's node, not a
``TopoDS_Shape``. Scripts (and the upstream build123d modules not yet ported) may still ``import OCP...``:
the import succeeds and every name is a placeholder class, but *using* one (calling it, calling a method
on it, instantiating it) raises ``OCPNotAvailable`` naming what to write instead. ``isinstance`` checks
against a placeholder are simply False, so code that only tests types keeps working.

The finder sits first on ``sys.meta_path`` for the ``OCP`` package only, so a real OCP installed in the same
environment is shadowed once build123d is imported: OCCT calls on this backend's shapes could never work.

Part of the mechfaber build123d fork (Apache-2.0, as build123d).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types

# names scripts reach for, and what to write instead
HINTS = {
    "BRepCheck_Analyzer": "shape.is_valid",
    "BRep_Tool": "the shape's own queries (edge.position_at / tangent_at, face.normal_at, wire.is_closed, shell.is_manifold ...)",
    "BRepOffsetAPI_MakeOffset": "offset(face_or_sketch, amount, kind=Kind.ARC) (2D offset)",
    "BRepOffsetAPI_MakeOffsetShape": "offset(part, amount, openings=..., kind=...) or Solid.offset_3d",
    "BRepOffset_Skin": "offset(part, amount, openings=..., kind=...)",
    "BinTools": "export_native(shape, path) / import_native(path)",
    "BRepTools": "export_native(shape, path) / import_native(path)",
    "STEPControl_Reader": "import_step(path)",
    "STEPControl_Writer": "export_step(shape, path)",
    "BRepGProp": "shape.volume / shape.area / shape.center()",
    "GProp_GProps": "shape.volume / shape.area / shape.center()",
    "ShapeFix_Shape": "nothing: results are valid or refused by the kernel (shape.is_valid to check)",
    "TopExp": "shape.edges() / faces() / vertices() and topo_explore_connected_edges / _faces",
    "TopExp_Explorer": "shape.edges() / faces() / vertices()",
    "TopTools_IndexedDataMapOfShapeListOfShape": "topo_explore_connected_faces(edge) / connected edges",
    "TopoDS": "the build123d classes (Edge(...), Face(...), Solid(...)); Part(x.wrapped) re-wraps",
    "BRepLib": "nothing: edges carry exact 3D curves already",
    "GeomAbs_Arc": "Kind.ARC",
    "GeomAbs_Intersection": "Kind.INTERSECTION",
}


class OCPNotAvailable(NotImplementedError):
    """An OCP (OCCT) name was used with this build123d (it has no OCP)"""


def _message(path: str) -> str:
    leaf = path.split(".")[-1]
    head = path.split(".")[1] if path.count(".") >= 1 else path
    hint = HINTS.get(leaf) or HINTS.get(head)
    msg = (f"{path}: OCP/OpenCascade is not available: this build123d runs on the mechfaber CAD kernel, "
           f"and shape.wrapped is that kernel's handle, not a TopoDS_Shape.")
    if hint:
        msg += f" Use {hint} instead."
    else:
        msg += " Rewrite this with the build123d API."
    return msg


class _RefusedMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _refused(f"{cls._ocp_path}.{name}")

    def __call__(cls, *args, **kwargs):
        raise OCPNotAvailable(_message(cls._ocp_path))

    def __repr__(cls):
        return f"<refused OCP name {cls._ocp_path}>"


def _refused(path: str) -> type:
    return _RefusedMeta(path.split(".")[-1], (), {"_ocp_path": path})


class _RefusedModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = _refused(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "OCP" or fullname.startswith("OCP."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _RefusedModule(spec.name)
        m.__path__ = []  # a package, so submodules import
        m.__doc__ = "Refused: this build123d has no OCP (see build123d._ocp_refusal)"
        return m

    def exec_module(self, module):
        pass


_FINDER = _Finder()


def install() -> None:
    if _FINDER not in sys.meta_path:
        for name in [n for n in sys.modules if n == "OCP" or n.startswith("OCP.")]:
            del sys.modules[name]
        sys.meta_path.insert(0, _FINDER)
