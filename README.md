<p align="center">
  <img src="docs/hero.png" width="100%" alt="mechfaber-build123d, part of MechFaber Community: kernel-independent build123d. Beside the title, a bearing bracket with four counterbored holes, modelled and drawn by the library.">
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: LGPL-2.1" src="https://img.shields.io/badge/licence-LGPL--2.1-c24a0b?style=flat-square"></a>
  <img alt="Python 3.11 to 3.14" src="https://img.shields.io/badge/Python-3.11_to_3.14-1a1c1f?style=flat-square">
  <img alt="Based on build123d 0.14.0" src="https://img.shields.io/badge/based_on-build123d_0.14.0-1a1c1f?style=flat-square">
  <img alt="Windows, Linux and macOS" src="https://img.shields.io/badge/runs_on-Windows_%7C_Linux_%7C_macOS-1a1c1f?style=flat-square">
</p>

<p align="center">
  <a href="#model-a-part">Model a part</a> ·
  <a href="#how-it-fits-together">Architecture</a> ·
  <a href="#moving-from-build123d">Moving from build123d</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#licence">Licence</a>
</p>

**mechfaber-build123d is [build123d](https://github.com/gumyr/build123d), the Python CAD library, with a geometry kernel
you can replace.** You write the same `from build123d import *`. Underneath, it reaches its kernel through one small
interface, and today that kernel is [solidcore](https://github.com/Argentron-Technologies/solidcore).

It is part of the **MechFaber Community** project, the open-source side of [MechFaber](https://mechfaber.com), and runs
the CAD scripts in MechFaber.

> This is a modified version of build123d, by Argentron Technologies. It is not the build123d project and is not endorsed
> by it. Please report problems with this version here, not there.

## Model a part

```sh
pip install "mechfaber-build123d[solidcore]"
```

It needs Python 3.11 to 3.14 and no compiler: the kernel comes finished, for Windows x64, Linux x64 and macOS on Apple
silicon. If you have the original build123d, uninstall it first: this takes its place.

This is the bracket in the picture above:

```python
from build123d import *

# A bearing bracket: a base with four counterbored holes, an upright wall and a bore for a 608 bearing.
with BuildPart() as bracket:
    Box(80, 50, 8, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((0, 20, 8)):
        Box(80, 10, 52, align=(Align.CENTER, Align.CENTER, Align.MIN))
    fillet(bracket.edges().filter_by(Axis.X).filter_by_position(Axis.Z, 7.9, 8.1).sort_by(Axis.Y)[-1], 6)
    fillet(bracket.edges().filter_by(Axis.Y).group_by(Axis.Z)[-1], 24)
    with Locations((0, -7, 8)):
        with GridLocations(56, 18, 2, 2):
            CounterBoreHole(radius=2.75, counter_bore_radius=5, counter_bore_depth=3)
    with Locations(Plane((0, 15, 36), z_dir=(0, -1, 0))):
        Hole(radius=11)

part = bracket.part
print(f"{part.volume:.3f} mm³, valid: {part.is_valid}")
export_step(part, "bracket.step")
export_gltf(part, "bracket.glb", binary=True)
```

```text
66526.869 mm³, valid: True
```

The same volume worked out by hand is 66526.869 mm³.

## Why use it

- **The build123d you know.** The import name and the API are build123d 0.14.0's, and we run
  [its own tests](#how-close-it-is-to-the-original) on this version.
- **The kernel is a choice.** build123d's code here names no kernel. A new one is one adapter package, and your scripts
  stay as they are.
- **No Open CASCADE to install.** With the solidcore adapter, the kernel is one compiled module.

## How it fits together

```mermaid
flowchart TB
    script["Your script<br/>from build123d import *"] --> b
    b["build123d<br/>mechfaber-build123d"] --> i
    i["The interface<br/>mechfaber-cad-kernel"] --> s
    i -.-> n["your kernel's adapter"]
    s["The adapter<br/>mechfaber-cad-solidcore"] --> k["solidcore"]
```

| | Folder | Package | Licence |
|---|---|---|---|
| 1. Interface | [`interface`](interface) | `mechfaber-cad-kernel` | LGPL-2.1 |
| 2. Adapters, one per kernel | in [MechFaber.CadKernel](https://github.com/Argentron-Technologies/MechFaber.CadKernel) | `mechfaber-cad-solidcore` | LGPL-2.1, and Apache-2.0 for the solidcore in it |
| 3. build123d | [`build123d`](build123d) | `mechfaber-build123d` | LGPL-2.1, and Apache-2.0 for the original build123d code |

build123d and the adapters each depend on the interface, and never on each other. An adapter for Open CASCADE
Technology, `mechfaber-cad-occt`, is planned and not written yet. [Adding a kernel](docs/adding-a-kernel.md) shows
how to write one.

This repository is plain Python. The adapter is compiled in MechFaber.CadKernel, in the same build as the .NET package,
and used here as a finished wheel. [`kernel.txt`](kernel.txt) names the release it is taken from.

## Moving from build123d

It takes the place of the original: both install a package called `build123d`, so uninstall one before you install the
other. Most scripts need no change. These do:

- `import OCP` is refused, and the error names the build123d call to use instead.
- `export_brep` and `import_brep` use the kernel's own format, not Open CASCADE's. Use STEP to exchange files.

### How close it is to the original

build123d's own test suite has 3,278 tests. On solidcore, 53 of them fail on Windows and macOS, and 54 on Linux (version
0.14.0.post16). The one more is a letter in Liberation Sans, Linux's stand-in for Arial, that the kernel refuses to grow
by 0.3 mm; in that font it fails on Windows too. The original's example scripts are not part of that run. [The list of failures](.github/known_failures.txt) is in the
repository. The main groups are:

- shapes wrapped a whole turn around a cylinder, which come out without a seam edge;
- some surfaces and offsets the kernel refuses, such as surface patches with constraints;
- extrusions and sewing, which keep no history for `Select.LAST` and `Select.NEW` in some cases;
- edges, vertices and seams that come in another order or place, so a script that picks one by its number can pick
  another. Select by position, axis or type instead.

## Install from source

This needs no compiler either. With [uv](https://docs.astral.sh/uv/), in a clone of this repository:

```sh
uv venv
bash .github/install.sh -e interface -e "build123d[solidcore]"
```

Then run the tests:

```sh
uv run --no-project python -m pytest tests/test_licences.py   # the licences and dependencies of the packages
bash .github/test.sh                                          # everything else
```

## Support the project

MechFaber Community is built and maintained by Argentron Technologies. If it is useful to you or your company,
[sponsor it on GitHub](https://github.com/sponsors/Argentron-Technologies). build123d itself is the work of Roger
Maitland and its contributors: [support them too](https://github.com/gumyr/build123d).

## Licence

Copyright (c) 2026-27 Argentron Technologies Private Limited.

**This repository is under the GNU Lesser General Public License 2.1** ([LICENSE](LICENSE)). Work by others that it
contains or builds on keeps its own licence:

| What | Where | Licence |
|---|---|---|
| Argentron's code: the interface, and our changes and additions to build123d | the whole repository | LGPL-2.1 |
| Code translated from Open CASCADE Technology | `build123d/src/build123d/_gp.py` | LGPL-2.1 |
| The original build123d code, copyright Roger Maitland and the build123d contributors | in `build123d` | Apache-2.0 |
| solidcore | not in this repository; the adapter's package contains it | Apache-2.0 |

The original build123d, without our changes, is at [gumyr/build123d](https://github.com/gumyr/build123d). The text of the
Apache License 2.0 is in [build123d/LICENSE-APACHE.txt](build123d/LICENSE-APACHE.txt), and
[build123d/NOTICE](build123d/NOTICE) has the copyright notices.

The MechFaber name and logo are the property of Argentron Technologies Private Limited. The licences above cover the code,
not the name or the logo.
