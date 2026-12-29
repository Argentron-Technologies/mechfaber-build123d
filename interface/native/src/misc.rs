//! Adapter-fix group misc trait methods for Python, as module functions taking the `Kernel` first:
//! a sheet turned over. Kept apart from lib.rs so parallel additions merge cleanly.

use pyo3::prelude::*;

use crate::{Kernel, OpResult, Py2, Shape};

/// turn_over_sheet(kernel, shape) -> OpResult (ICadKernel.turn_over_sheet: every face of a sheet
/// the other way round)
#[pyfunction]
fn turn_over_sheet(py: Python<'_>, kernel: &Kernel, shape: &Shape) -> PyResult<OpResult> {
    let s = shape.s.clone();
    let k = kernel.k.clone();
    let id = k.id();
    let r = py.allow_threads(move || k.turn_over_sheet(&s)).py(py, id)?;
    OpResult::wrap(py, r)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(turn_over_sheet, m)?)?;
    Ok(())
}
