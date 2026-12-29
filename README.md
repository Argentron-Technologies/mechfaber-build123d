# mechfaber-build123d

A Kernel Independent implementation for build123d.

| | Folder | Package | Licence |
|---|---|---|---|
| 1. Interface | [`interface`](interface) | `mechfaber-cad-kernel` | LGPL-2.1 |
| 2. Adapters, one per kernel | [`adapters/solidcore`](adapters/solidcore) | `mechfaber-cad-solidcore` | LGPL-2.1 |
| 3. build123d | [`build123d`](build123d) | `mechfaber-build123d` | Apache-2.0, one file LGPL-2.1 |

build123d and the adapters each depend on the interface, and never on each other. An adapter for Open CASCADE
Technology, `mechfaber-cad-occt`, is planned and not written yet. [adapters/README.md](adapters/README.md) says how to add
one.

## Use

```sh
pip install "mechfaber-build123d[solidcore]"
```

[build123d/README.md](build123d/README.md) shows a script and what differs from upstream build123d.

## Build and test

You need Python 3.11 or later, Rust and a C++ compiler.

```sh
git submodule update --init third_party/MechFaber.CadKernel
git -C third_party/MechFaber.CadKernel submodule update --init third_party/draco
pip install -e interface ./adapters/solidcore -e "build123d[development]"
python -m pytest tests                      # the licences and dependencies of the packages
python -m pytest interface/tests
python -m pytest adapters/solidcore/tests
python -m pytest build123d/tests build123d/backend_tests
```

`third_party/MechFaber.CadKernel` has the Rust side of the kernels, which the .NET packages use too.

## Licence

Each folder has its own licence file, as the table says. Changes and additions are copyright (c) 2026-27 Argentron
Technologies Private Limited. build123d is copyright Roger Maitland and the build123d contributors.
