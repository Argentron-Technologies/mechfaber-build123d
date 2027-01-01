<img src="https://raw.githubusercontent.com/Argentron-Technologies/MechFaber.CadKernel/main/docs/icon.png" width="96" alt="MechFaber">

# mechfaber-build123d

A Kernel Independent implementation for build123d.

[build123d](https://github.com/gumyr/build123d) is a Python CAD library written on Open CASCADE Technology. This
is a modified copy of build123d 0.14.0 that names no geometry kernel. It reaches one only through
`mechfaber_cad_kernel`, the interface in the same repository:

    kernel -> adapter -> mechfaber-cad-kernel (the interface) -> mechfaber-build123d

Any kernel with an adapter can be behind it. There is one adapter today, `mechfaber-cad-solidcore`, for
[solidcore](https://github.com/Argentron-Technologies/solidcore).

It is not the upstream project and is not endorsed by it. Please report problems with this package here, not there.

## Use

Install it with a kernel:

```sh
pip install "mechfaber-build123d[solidcore]"
```

The import name is unchanged, so scripts keep `from build123d import *`:

```python
from build123d import *

with BuildPart() as part:
    Box(40, 30, 10)
    fillet(part.edges().filter_by(Axis.Z), 3)

export_step(part.part, "plate.step")
```

It takes the place of upstream build123d. Both install a package called `build123d`, so uninstall one before you
install the other.

## What differs from upstream

- `import OCP` is refused, and the error names the build123d call to use instead.
- `export_brep` and `import_brep` use the kernel's own format, not Open CASCADE's.
- Some of build123d's own tests fail on solidcore. The repository's README says which and why.

## Tests

`tests` comes from upstream; `backend_tests` covers what this version changes. The repository's README says how
to run them.

## Licence

LGPL 2.1 ([LICENSE](LICENSE)) for this version's changes and additions, copyright (c) 2026-27 Argentron Technologies
Private Limited. The code of build123d in it, copyright Roger Maitland and the build123d contributors, stays under the
Apache License 2.0 ([LICENSE-APACHE.txt](LICENSE-APACHE.txt)). See [NOTICE](NOTICE).
