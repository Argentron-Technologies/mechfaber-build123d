"""The neutral error model.

Every adapter raises KernelError with one of the neutral codes below. The kernel's own code and message travel
along for diagnostics only: nothing above the line may branch on them.
"""
from __future__ import annotations

# refusals: the kernel could not build what was asked
INVALID_INPUT = "InvalidInput"    # bad arguments the kernel detected (degenerate profile, zero length)
EMPTY = "Empty"                   # the result has no material (boolean, section miss)
TOO_LARGE = "TooLarge"            # a size does not fit (fillet / chamfer / shell / offset radius, no room)
NOT_SOLID = "NotSolid"            # the result is not a sound closed solid (self-touching, open, inside out)
FAILED = "Failed"                 # the algorithm gave up (generic; the message says why)
UNSUPPORTED = "Unsupported"       # the adapter lacks this capability or this case
IMPORT_FAILED = "ImportFailed"    # exchange data could not be read (or was written by another kernel)
# a crash caught inside the kernel (panic, Standard_Failure, PK fault)
INTERNAL = "Internal"

CODES = frozenset({INVALID_INPUT, EMPTY, TOO_LARGE, NOT_SOLID, FAILED, UNSUPPORTED, IMPORT_FAILED, INTERNAL})


class KernelError(Exception):
    """A kernel refused or failed an operation.

    code         one of CODES (neutral)
    message      human readable, starting with the operation's name
    kernel_code  the kernel's own code (diagnostics only)
    kernel_id    the adapter that raised it
    remedy       a suggestion the kernel gave (e.g. "max radius 2.38"), or None
    """

    def __init__(self, code: str, message: str, *, kernel_code: str | None = None, kernel_id: str = "",
                 remedy: str | None = None) -> None:
        if code not in CODES:
            raise ValueError(f"KernelError: {code!r} is not a neutral code ({sorted(CODES)})")
        super().__init__(code, message)
        self.code, self.message = code, message
        self.kernel_code = kernel_code if kernel_code is not None else code
        self.kernel_id, self.remedy = kernel_id, remedy

    def __str__(self) -> str:
        return self.message

    def __reduce__(self):  # type: ignore[no-untyped-def]  # picklable across batch worker processes
        return (_rebuild, (self.code, self.message, self.kernel_code, self.kernel_id, self.remedy))


def _rebuild(code: str, message: str, kernel_code: str, kernel_id: str, remedy: str | None) -> KernelError:
    return KernelError(code, message, kernel_code=kernel_code, kernel_id=kernel_id, remedy=remedy)


def unsupported(kernel_id: str, op: str) -> KernelError:
    return KernelError(UNSUPPORTED, f"{op}() is not available on kernel {kernel_id}", kernel_id=kernel_id)
