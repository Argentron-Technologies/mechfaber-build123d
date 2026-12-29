"""
Extensions of the faber backend to the build123d namespace (not in upstream build123d), on ICadKernel.

- ``use_backend(id)``: pick the kernel explicitly (a host whose environment is cleared cannot use
  MECHFABER_CAD_KERNEL). Call it before the first shape is made.
- ``__backend__`` (module attribute of build123d, computed on access): "<kernel id> <kernel version>".
- ``native_format()``: the id of the active kernel's native format, "<kernel id>-native".
- ``export_native(shape, path)`` / ``import_native(path)``: the active kernel's native format, tagged with
  the kernel id and version that wrote it. Deterministic (the same shape gives the same bytes, and
  export -> import -> export is byte-identical); writes only the exact path given, once; the format never
  depends on the file name or extension.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import os
from typing import Any

from mechfaber_cad_kernel.errors import KernelError


def use_backend(kernel_id: str) -> Any:
    """Select the kernel ``kernel_id`` for this process (before the first shape).

    Loads it now, so an unknown one fails here (LookupError). Takes precedence over MECHFABER_CAD_KERNEL.
    Returns the kernel.
    """
    from build123d.topology import _kbody

    try:
        return _kbody.use_kernel(kernel_id)
    except KernelError as e:
        raise LookupError(str(e)) from None


def backend() -> str:
    """'<kernel id> <kernel version>' of the active kernel"""
    from build123d.topology import _kbody

    k = _kbody.kernel()
    return f"{k.id} {k.version}"


def native_format() -> str:
    """The format id of the active kernel's native files: '<kernel id>-native'"""
    from build123d.topology import _kbody

    return f"{_kbody.kernel().id}-native"


def _bodies(shape) -> list:
    from build123d.topology.shape_core import _leaves

    out = []
    for leaf in _leaves(shape.wrapped):
        if leaf.kind in ("solid", "shell"):
            out.append(leaf.body)
        elif leaf.kind == "face":
            from build123d.topology import _bridge

            out.append(_bridge.face_sheet(leaf))
        else:
            raise ValueError(f"export_native: a {leaf.kind} has no native body (solids, shells, faces only)")
    return out


def joined(bodies: list) -> Any:
    """One native shape of several bodies: solids side by side, each with its own faces and shells also where
    two touch (no boolean); sheets sewn (ICadKernel); solids and sheets together are refused."""
    from build123d.topology import _bridge

    shapes = [b._shape for b in bodies]
    if len(shapes) == 1:
        return shapes[0]
    solid = [s.counts()["solids"] > 0 for s in shapes]
    k = _bridge.NK()
    try:
        if all(solid):
            return _bridge.NK_native().compound(k, shapes)
        if not any(solid):
            return k.sew(shapes, 1e-6)[0]
    except KernelError as e:
        raise _bridge.refused("join", e) from None
    raise ValueError("solids and faces together have no one native body: export them separately")


def export_native(to_export, file_path: os.PathLike | str) -> bool:
    """Write a shape in the active kernel's native format to exactly ``file_path`` (any name / extension)."""
    bodies = _bodies(to_export)
    if not bodies:
        raise ValueError("export_native: nothing to export")
    data = bytes(joined(bodies).native_encode())
    with open(file_path, "wb") as f:
        f.write(data)
    return True


def import_native(file_path: os.PathLike | str):
    """Read a file written by export_native. Refuses a file another kernel wrote."""
    from mechfaber_cad_kernel.types import NativeBytes

    from build123d.topology import _bridge

    with open(file_path, "rb") as f:
        data = f.read()
    nb = NativeBytes.from_bytes(data)
    if nb is None:
        raise ValueError(f"import_native: {file_path} is not a tagged native file")
    kid = _bridge.NK().id
    if nb.kernel_id != kid:
        raise ValueError(
            f"import_native: {file_path} was written by kernel {nb.kernel_id!r} ({nb.kernel_version}); "
            f"the active kernel is {kid!r}: rebuild it from its script or exchange it as STEP"
        )
    try:
        body = _bridge.NK().native_decode(data)
    except KernelError as e:
        raise ValueError(f"import_native: {e}") from None
    return _bridge.decoded_shape(body)
