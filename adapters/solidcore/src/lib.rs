//! `mechfaber_cad_solidcore._native`: the solidcore kernel for mechfaber_cad_kernel.
//!
//! All the Python code is in mfcad-py and works on any `ICadKernel`; this module registers solidcore's.

use pyo3::prelude::*;

/// The kernel makes and drops very many small vectors; the system's allocator (Windows' above all) is slow at that.
/// Not on macOS: see Cargo.toml.
#[cfg(not(target_os = "macos"))]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    mfcad_solidcore::SolidcoreKernel::register();
    mfcad_py::init(m)
}
