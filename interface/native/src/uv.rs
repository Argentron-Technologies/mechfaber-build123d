//! Parity group uv's trait methods for Python, as module functions taking the `Kernel` first:
//! the geodesic margin of a face's boundary (Face.offset_2d on a surface that does not unroll).
//! Kept apart from lib.rs so parallel additions merge cleanly.

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::{edges_out, surface_in, Kernel, Py2, Shape};

/// geodesic_margin(kernel, shape, face, surface, stretch, distance, tolerance) -> [region pieces]
/// (ICadKernel.geodesic_margin; each region `Kernel.planar_face` input)
#[pyfunction]
fn geodesic_margin<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape, face: u32, surface: (u8, Vec<f64>, bool), stretch: [f64; 2],
                        distance: f64, tolerance: f64) -> PyResult<Bound<'py, PyList>> {
    let (s, sh, k) = (surface_in(surface), shape.s.clone(), kernel.k.clone());
    let id = k.id();
    let r = py.allow_threads(|| k.geodesic_margin(&sh, face, &s, stretch, distance, tolerance)).py(py, id)?;
    edges_out(py, &r)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geodesic_margin, m)?)?;
    Ok(())
}
