"""Finding the kernel adapter this process works on.

An adapter is an installed package with an entry point in the group ``mechfaber_cad_kernel.adapters``: its name is
the kernel's id, its value the adapter's compiled module (``solidcore = "mechfaber_cad_solidcore._native"``).

Which one is used: select(<id>), else the environment variable MECHFABER_CAD_KERNEL, else the only one installed.
A process works on one kernel: the choice is final once the adapter is loaded, because shapes of two kernels
cannot be mixed.
"""
from __future__ import annotations

import importlib
import os
from importlib.metadata import entry_points
from types import ModuleType

ENTRY_POINT_GROUP = "mechfaber_cad_kernel.adapters"
ENV = "MECHFABER_CAD_KERNEL"

_selected: str | None = None
_loaded: tuple[str, ModuleType] | None = None


def _installed() -> dict[str, str]:
    """The installed adapters: kernel id -> module name."""
    return {ep.name: ep.value for ep in entry_points(group=ENTRY_POINT_GROUP)}


def available() -> list[str]:
    """The ids of the installed kernel adapters."""
    return sorted(_installed())


def default_id() -> str:
    """The id of the kernel this process works on, or will once a shape is made."""
    if _loaded:
        return _loaded[0]
    chosen = _selected or os.environ.get(ENV)
    if chosen:
        return chosen
    ids = available()
    if len(ids) == 1:
        return ids[0]
    if not ids:
        raise ImportError("no CAD kernel adapter is installed; install one, such as mechfaber-cad-solidcore")
    raise ImportError(f"several CAD kernel adapters are installed ({', '.join(ids)}): name one in {ENV}")


def select(kernel_id: str) -> ModuleType:
    """Choose the kernel by id and load it now, so that a missing or unfit adapter fails here."""
    global _selected
    if _loaded and _loaded[0] != kernel_id:
        raise RuntimeError(f"this process already works on the kernel {_loaded[0]!r}; {kernel_id!r} needs a new process")
    before, _selected = _selected, kernel_id
    try:
        return module()
    except ImportError:
        _selected = before
        raise


def module() -> ModuleType:
    """The compiled module of the kernel this process works on (what ``mechfaber_cad_kernel._native`` is)."""
    global _loaded
    if _loaded is None:
        kernel_id = default_id()
        # an adapter that is on the path but not installed (a source checkout) is found by its name
        name = _installed().get(kernel_id, f"mechfaber_cad_{kernel_id}._native")
        try:
            adapter = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name is None or (name != e.name and not name.startswith(e.name + ".")):
                raise
            raise ImportError(f"no adapter for the kernel {kernel_id!r}; installed: {available() or 'none'}") from e
        _check_version(kernel_id, adapter)
        _loaded = (kernel_id, adapter)
    return _loaded[1]


def _check_version(kernel_id: str, adapter: ModuleType) -> None:
    """Refuse an adapter built for another major version of this interface."""
    from . import INTERFACE_VERSION

    built_for = str(getattr(adapter, "INTERFACE_VERSION", "none"))
    if built_for.split(".")[0] != INTERFACE_VERSION.split(".")[0]:
        raise ImportError(f"the adapter for {kernel_id!r} was built for version {built_for} of the kernel interface; "
                          f"this mechfaber_cad_kernel is {INTERFACE_VERSION}")
