//! Step 6c-geom trait methods for Python, as module functions taking the `Kernel` first (as
//! step4.rs): unify-same-domain, booleans of faces on several planes, splits by sheets, primitive
//! order, convexity, surfaces from curve chains, 2D corner blends, faces on surfaces, a face's
//! boundary in (u, v), projection from a point and a curve's split parameters. Curves cross as
//! step4.rs's pieces `[(kind, [numbers...]), ...]`. Kept apart from lib.rs so parallel additions
//! merge cleanly.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use mfcad_kernel::{ConvexityQuery, Corner2d, FaceResult};

use crate::step4::{empty, one, push, to_py, Pieces};
use crate::{surface_in, Kernel, OpResult, Py2, Shape};

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

fn many(curves: &[Pieces]) -> PyResult<mfcad_kernel::EdgePieces> {
    let mut p = empty();
    for c in curves {
        push(&mut p, c)?;
    }
    Ok(p)
}

/// unify_same_domain(kernel, [shapes]) -> OpResult
#[pyfunction]
fn unify_same_domain(py: Python<'_>, kernel: &Kernel, shapes: Vec<PyRef<'_, Shape>>) -> PyResult<OpResult> {
    let s = crate::shapes(&shapes);
    call!(py, kernel, |k| k.unify_same_domain(&s)).and_then(|r| OpResult::wrap(py, r))
}

/// faces_boolean(kernel, op, [one-face sheets a], [b]) -> [int (an operand left as it is, its index in a + b) | OpResult]
#[pyfunction]
fn faces_boolean(py: Python<'_>, kernel: &Kernel, op: &str, a: Vec<PyRef<'_, Shape>>, b: Vec<PyRef<'_, Shape>>) -> PyResult<Vec<PyObject>> {
    let (op, sa, sb) = (crate::op_name(op)?, crate::shapes(&a), crate::shapes(&b));
    let r = call!(py, kernel, |k| k.faces_boolean(op, &sa, &sb))?;
    r.into_iter()
        .map(|x| match x {
            FaceResult::Input(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
            FaceResult::Made(o) => Ok(Py::new(py, OpResult::wrap(py, o)?)?.into_any()),
        })
        .collect()
}

/// compound(kernel, [solids]) -> Shape (one shape, no boolean: each solid keeps its own faces and shells)
#[pyfunction]
fn compound(py: Python<'_>, kernel: &Kernel, shapes: Vec<PyRef<'_, Shape>>) -> PyResult<Shape> {
    let s = crate::shapes(&shapes);
    Ok(Shape { n: Default::default(), s: call!(py, kernel, |k| k.compound(&s))? })
}

/// overlap_groups(kernel, [shapes], gap) -> [[index]]
#[pyfunction]
fn overlap_groups(py: Python<'_>, kernel: &Kernel, shapes: Vec<PyRef<'_, Shape>>, gap: f64) -> PyResult<Vec<Vec<u32>>> {
    let s = crate::shapes(&shapes);
    call!(py, kernel, |k| k.overlap_groups(&s, gap))
}

/// split_sheet_by(kernel, sheet, tool) -> [(OpResult, [side per face])] (+1 the tool normal's side)
#[pyfunction]
fn split_sheet_by(py: Python<'_>, kernel: &Kernel, shape: &Shape, tool: &Shape) -> PyResult<Vec<(OpResult, Vec<i8>)>> {
    let (s, t) = (shape.s.clone(), tool.s.clone());
    let r = call!(py, kernel, |k| k.split_sheet_by(&s, &t))?;
    r.pieces.into_iter().zip(r.sides).map(|(p, sd)| Ok((OpResult::wrap(py, p)?, sd))).collect()
}

/// split_solid_by_sheet(kernel, solid, sheet) -> ([OpResult behind], [OpResult in front])
#[pyfunction]
fn split_solid_by_sheet(py: Python<'_>, kernel: &Kernel, shape: &Shape, sheet: &Shape) -> PyResult<(Vec<OpResult>, Vec<OpResult>)> {
    let (s, t) = (shape.s.clone(), sheet.s.clone());
    let r = call!(py, kernel, |k| k.split_solid_by_sheet(&s, &t))?;
    let back = r.back.into_iter().map(|x| OpResult::wrap(py, x)).collect::<PyResult<_>>()?;
    let front = r.front.into_iter().map(|x| OpResult::wrap(py, x)).collect::<PyResult<_>>()?;
    Ok((back, front))
}

/// primitive_order(kernel, shape, frame (4x4 or None)) -> None | ([faces], [(edge, forward)], [points])
#[pyfunction]
#[pyo3(signature = (kernel, shape, frame=None))]
#[allow(clippy::type_complexity)]
fn primitive_order(py: Python<'_>, kernel: &Kernel, shape: &Shape, frame: Option<&Bound<'_, PyAny>>) -> PyResult<Option<(Vec<u32>, Vec<(u32, bool)>, Vec<[f64; 3]>)>> {
    let (s, f) = (shape.s.clone(), crate::placement_of(py, frame)?);
    let r = call!(py, kernel, |k| k.primitive_order(&s, &f))?;
    Ok(r.map(|o| (o.faces, o.edges, o.vertices)))
}

/// convexity(kernel, shape, ("face", f) | ("edge", e, f1, f2) | ("corner", f, point)) -> 0 smooth, 1 convex, 2 concave, 3 saddle
#[pyfunction]
fn convexity(py: Python<'_>, kernel: &Kernel, shape: &Shape, query: &Bound<'_, PyAny>) -> PyResult<u8> {
    let kind: String = query.get_item(0)?.extract()?;
    let q = match kind.as_str() {
        "face" => ConvexityQuery::Face(query.get_item(1)?.extract()?),
        "edge" => ConvexityQuery::Edge { edge: query.get_item(1)?.extract()?, faces: [query.get_item(2)?.extract()?, query.get_item(3)?.extract()?] },
        "corner" => ConvexityQuery::Corner { face: query.get_item(1)?.extract()?, point: query.get_item(2)?.extract()? },
        _ => return Err(PyValueError::new_err(format!("convexity query {kind:?}: face, edge or corner"))),
    };
    let s = shape.s.clone();
    call!(py, kernel, |k| k.convexity(&s, &q))
}

/// ruled_between(kernel, pieces a, pieces b) -> OpResult
#[pyfunction]
fn ruled_between(py: Python<'_>, kernel: &Kernel, a: Pieces, b: Pieces) -> PyResult<OpResult> {
    let (pa, pb) = (one(&a)?, one(&b)?);
    call!(py, kernel, |k| k.ruled_between(&pa, &pb)).and_then(|r| OpResult::wrap(py, r))
}

/// gordon_surface(kernel, [profile pieces], [guide pieces]) -> OpResult
#[pyfunction]
fn gordon_surface(py: Python<'_>, kernel: &Kernel, profiles: Vec<Pieces>, guides: Vec<Pieces>) -> PyResult<OpResult> {
    let (p, g) = (many(&profiles)?, many(&guides)?);
    call!(py, kernel, |k| k.gordon_surface(&p, &g)).and_then(|r| OpResult::wrap(py, r))
}

/// bezier_surface(kernel, [points rows*cols], [weights], rows, cols) -> OpResult
#[pyfunction]
fn bezier_surface(py: Python<'_>, kernel: &Kernel, points: Vec<[f64; 3]>, weights: Vec<f64>, rows: u32, cols: u32) -> PyResult<OpResult> {
    let flat: Vec<f64> = points.iter().flatten().copied().collect();
    call!(py, kernel, |k| k.bezier_surface(&flat, &weights, rows, cols)).and_then(|r| OpResult::wrap(py, r))
}

/// corner_blend_2d(kernel, shape, face, [corner points], radius) or (..., distance, distance2, reference point|None) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, corners, size, size2=None, reference=None))]
#[allow(clippy::too_many_arguments)]
fn corner_blend_2d(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, corners: Vec<[f64; 3]>, size: f64, size2: Option<f64>, reference: Option<[f64; 3]>)
    -> PyResult<OpResult> {
    let blend = match size2 {
        None => Corner2d::Fillet(size),
        Some(d2) => Corner2d::Chamfer { first: size, second: d2, reference },
    };
    let (s, pts): (_, Vec<f64>) = (shape.s.clone(), corners.iter().flatten().copied().collect());
    call!(py, kernel, |k| k.corner_blend_2d(&s, face, &pts, &blend)).and_then(|r| OpResult::wrap(py, r))
}

/// face_on_surface(kernel, shape, face, [[edge pieces] per loop, outer first]) -> (OpResult, reversed)
#[pyfunction]
fn face_on_surface(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, loops: Vec<Vec<Pieces>>) -> PyResult<(OpResult, bool)> {
    let mut p = empty();
    let mut offsets = Vec::new();
    for lp in &loops {
        offsets.push(p.edges() as u32);
        for e in lp {
            push(&mut p, e)?;
        }
    }
    let s = shape.s.clone();
    let (r, rev) = call!(py, kernel, |k| k.face_on_surface(&s, face, &p, &offsets))?;
    Ok((OpResult::wrap(py, r)?, rev))
}

/// face_uv_boundary(kernel, shape, face, surface) -> ([pieces per edge, (u, v, 0)], [edges per loop])
#[pyfunction]
fn face_uv_boundary(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, surface: (u8, Vec<f64>, bool)) -> PyResult<(Py<pyo3::types::PyList>, Vec<u32>)> {
    let (s, d) = (shape.s.clone(), surface_in(surface));
    let (p, counts) = call!(py, kernel, |k| k.face_uv_boundary(&s, face, &d))?;
    Ok((to_py(py, &p)?, counts))
}

/// project_curves_from(kernel, shape, face, pieces, centre) -> [[pieces] per projected curve]
#[pyfunction]
fn project_curves_from(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, curves: Pieces, centre: [f64; 3]) -> PyResult<Py<pyo3::types::PyList>> {
    let mut p = empty();
    for c in &curves {
        push(&mut p, &vec![c.clone()])?;
    }
    let s = shape.s.clone();
    let r = call!(py, kernel, |k| k.project_curves_from(&s, face, &p, centre))?;
    to_py(py, &r)
}

/// curve_split_params(kernel, pieces, plane=(origin, normal) | None, targets=[clip targets]) -> [fraction]
#[pyfunction]
#[pyo3(signature = (kernel, curve, plane=None, targets=None))]
fn curve_split_params(py: Python<'_>, kernel: &Kernel, curve: Pieces, plane: Option<([f64; 3], [f64; 3])>, targets: Option<Vec<Bound<'_, PyAny>>>) -> PyResult<Vec<f64>> {
    let c = one(&curve)?;
    let ts = targets.unwrap_or_default().iter().map(|t| crate::step3b_target(py, t)).collect::<PyResult<Vec<_>>>()?;
    let pl = plane.map(|(o, n)| [o, n]);
    call!(py, kernel, |k| k.curve_split_params(&c, pl, &ts))
}

/// unify_curves(kernel, [pieces per edge], tolerance) -> [[pieces] per edge] (collinear runs joined)
#[pyfunction]
fn unify_curves(py: Python<'_>, kernel: &Kernel, curves: Vec<Pieces>, tolerance: f64) -> PyResult<Py<pyo3::types::PyList>> {
    let c = many(&curves)?;
    let r = call!(py, kernel, |k| k.unify_curves(&c, tolerance))?;
    to_py(py, &r)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unify_same_domain, m)?)?;
    m.add_function(wrap_pyfunction!(faces_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(compound, m)?)?;
    m.add_function(wrap_pyfunction!(overlap_groups, m)?)?;
    m.add_function(wrap_pyfunction!(split_sheet_by, m)?)?;
    m.add_function(wrap_pyfunction!(split_solid_by_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(primitive_order, m)?)?;
    m.add_function(wrap_pyfunction!(convexity, m)?)?;
    m.add_function(wrap_pyfunction!(ruled_between, m)?)?;
    m.add_function(wrap_pyfunction!(gordon_surface, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_surface, m)?)?;
    m.add_function(wrap_pyfunction!(corner_blend_2d, m)?)?;
    m.add_function(wrap_pyfunction!(face_on_surface, m)?)?;
    m.add_function(wrap_pyfunction!(face_uv_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(project_curves_from, m)?)?;
    m.add_function(wrap_pyfunction!(curve_split_params, m)?)?;
    m.add_function(wrap_pyfunction!(unify_curves, m)?)?;
    Ok(())
}
