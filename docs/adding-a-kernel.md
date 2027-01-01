# Adding a kernel

An adapter is one package, `mechfaber-cad-<id>`, with one kernel compiled into it. It depends on the interface and on
nothing else here. build123d needs no change.

The compiled side is not in this repository. It is in
[MechFaber.CadKernel](https://github.com/Argentron-Technologies/MechFaber.CadKernel), which the .NET packages come from
too. The folders named below are there, and solidcore is the example.

## 1. Implement `ICadKernel`

`ICadKernel` is a Rust trait, in `Abstraction`. In short:

- Millimetres, radians, right-handed axes, 4x4 row-vector matrices (`p' = p . A + t`).
- Shapes are immutable: every operation returns a new one.
- A result is valid or refused, with a neutral `ErrorCode`. Map your kernel's codes in one place.
- Retries, healing and seam handling stay inside the implementation.
- A method your kernel cannot answer returns `Unsupported`, and its capability is not claimed.

`Adapters/SolidCore/adapter` is the example. Its `tests` run the conformance cases every kernel must pass.

## 2. Make the package

`Bindings/Python/SolidCore` is the example. The compiled module is a few lines, because `Bindings/Python/native` holds
the code all adapters share:

```rust
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    MyKernel::register();
    mfcad_py::init(m)
}
```

In `pyproject.toml`, register the module under the kernel's id:

```toml
[project.entry-points."mechfaber_cad_kernel.adapters"]
<id> = "mechfaber_cad_<id>._native"
```

Add the folder to `members` in the root `Cargo.toml`.

## 3. Run build123d on it

Install the adapter, set `MECHFABER_CAD_KERNEL=<id>`, and run `build123d/tests` and `build123d/backend_tests` here.
