"""mechfaber_cad_kernel: one Python interface to B-rep CAD kernels.

    kernel -> adapter (mechfaber_cad_<id>) -> mechfaber_cad_kernel (this interface) -> your code, or build123d

No kernel is in this package. It holds the neutral data types (types), the neutral errors (errors), the choice of
the installed adapter (registry), and ``_native``, which is the chosen adapter's compiled module.
"""
from __future__ import annotations

# major: changes that need every adapter rebuilt; the same number is in the crate mfcad-py
INTERFACE_VERSION = "2.0"

from . import errors, types  # noqa: E402
from .errors import KernelError  # noqa: E402
from .registry import available, default_id, select  # noqa: E402

__all__ = ["INTERFACE_VERSION", "KernelError", "available", "default_id", "errors", "select", "types"]
