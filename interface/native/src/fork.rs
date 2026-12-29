//! Parity group fork's trait methods for Python, as module functions taking the `Kernel` first:
//! the plane OCCT's BRepLib_FindSurface fits through edges. Kept apart from lib.rs so parallel
//! additions merge cleanly.

use pyo3::prelude::*;

use mfcad_kernel::curves6b::CurveSpan;

use crate::{Curve, Kernel, Py2};

type SpanIn<'py> = (PyRef<'py, Curve>, f64, f64, bool);

/// plane_fit_normal(kernel, spans, closed) -> (x, y, z) (ICadKernel.plane_fit_normal; a span is
/// `(curve, u0, u1, fwd)`)
#[pyfunction]
fn plane_fit_normal(py: Python<'_>, kernel: &Kernel, spans: Vec<SpanIn<'_>>, closed: bool) -> PyResult<(f64, f64, f64)> {
    let s: Vec<CurveSpan> = spans.iter().map(|s| CurveSpan { curve: s.0.c.clone(), u0: s.1, u1: s.2, fwd: s.3 }).collect();
    let k = kernel.k.clone();
    let id = k.id();
    let n = py.allow_threads(|| k.plane_fit_normal(&s, closed)).py(py, id)?;
    Ok((n[0], n[1], n[2]))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_fit_normal, m)?)?;
    Ok(())
}
