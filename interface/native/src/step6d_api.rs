//! Step 6d-api trait methods for Python, as module functions taking the `Kernel` first (as
//! step4.rs): geometry for build123d API the fork lacked. Curves cross as step4.rs's pieces
//! `[(kind, [numbers...]), ...]`. Kept apart from lib.rs so parallel additions merge cleanly.

use pyo3::prelude::*;

use crate::step4::{one, Pieces};
use crate::{Kernel, OpResult, Py2};

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

/// extrude_walls(kernel, pieces, direction, distance) -> OpResult: the uncapped walls of a chain swept
/// along direction, each facing direction x its piece's tangent (OCCT's prism faces)
#[pyfunction]
fn extrude_walls(py: Python<'_>, kernel: &Kernel, pieces: Pieces, direction: [f64; 3], distance: f64) -> PyResult<OpResult> {
    let p = one(&pieces)?;
    call!(py, kernel, |k| k.extrude_walls(&p, direction, distance)).and_then(|r| OpResult::wrap(py, r))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extrude_walls, m)?)?;
    Ok(())
}
