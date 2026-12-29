//! Step 6c-core trait methods for Python, as module functions taking the `Kernel` first
//! (`_native.offset_wire_2d(kernel, spans, normal, distance, round)`), and batched forms of the
//! step 6b-curves span queries (one crossing for a whole list of spans). Kept apart from lib.rs so
//! parallel additions merge cleanly.
//!
//! A span crosses as `(curve, u0, u1, fwd)`, as in step6b_curves.rs.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use mfcad_kernel::curves6b::CurveSpan;

use crate::{Curve, Kernel, OpResult, Py2, Shape};

type SpanIn<'py> = (PyRef<'py, Curve>, f64, f64, bool);

fn spans_in(v: &[SpanIn<'_>]) -> Vec<CurveSpan> {
    v.iter().map(|s| CurveSpan { curve: s.0.c.clone(), u0: s.1, u1: s.2, fwd: s.3 }).collect()
}

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

/// planar_face_toward(kernel, [[span]] (outer loop first), normal=None) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, loops, normal=None))]
fn planar_face_toward(py: Python<'_>, kernel: &Kernel, loops: Vec<Vec<SpanIn<'_>>>, normal: Option<[f64; 3]>) -> PyResult<OpResult> {
    let lps: Vec<Vec<CurveSpan>> = loops.iter().map(|l| spans_in(l)).collect();
    call!(py, kernel, |k| k.planar_face_toward(&lps, normal)).and_then(|r| OpResult::wrap(py, r))
}

/// offset_wire_2d(kernel, [span], normal, distance, round) -> [[pieces]] (one edge per piece)
#[pyfunction]
fn offset_wire_2d<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, normal: [f64; 3], distance: f64, round: bool) -> PyResult<Bound<'py, PyList>> {
    let s = spans_in(&spans);
    let p = call!(py, kernel, |k| k.offset_wire_2d(&s, normal, distance, round))?;
    crate::step3b_piece_lists(py, &p)
}

/// oriented_bbox(kernel, [Shape], [span]) -> (centre, (x, y, z axes), half extents) or None
#[pyfunction]
#[allow(clippy::type_complexity)]
fn oriented_bbox(py: Python<'_>, kernel: &Kernel, shapes: Vec<PyRef<'_, Shape>>, spans: Vec<SpanIn<'_>>)
    -> PyResult<Option<([f64; 3], [[f64; 3]; 3], [f64; 3])>> {
    let (sh, sp) = (crate::shapes(&shapes), spans_in(&spans));
    Ok(call!(py, kernel, |k| k.oriented_bbox(&sh, &sp))?.map(|b| (b.center, b.axes, b.half)))
}

/// span_bboxes(kernel, [span]) -> [(xmin, ymin, zmin, xmax, ymax, zmax)]
#[pyfunction]
fn span_bboxes(py: Python<'_>, kernel: &Kernel, spans: Vec<SpanIn<'_>>) -> PyResult<Vec<[f64; 6]>> {
    let s = spans_in(&spans);
    let b = call!(py, kernel, |k| k.span_bboxes(&s))?;
    Ok(b.chunks_exact(6).map(|q| [q[0], q[1], q[2], q[3], q[4], q[5]]).collect())
}

/// spline_recognition(kernel, shape) -> {"face_kind": [..], "face_origin": [(x, y, z)], "face_dir",
/// "face_radius", "face_concave", "edge_kind", "edge_center", "edge_radius", "edge_dir"}
#[pyfunction]
fn spline_recognition<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape) -> PyResult<Bound<'py, PyDict>> {
    let s = shape.s.clone();
    let r = call!(py, kernel, |k| k.spline_recognition(&s))?;
    recognition_dict(py, r)
}

pub(crate) fn recognition_dict(py: Python<'_>, r: mfcad_kernel::SplineRecognition) -> PyResult<Bound<'_, PyDict>> {
    let tri = |v: &[f64]| -> Vec<(f64, f64, f64)> { v.chunks_exact(3).map(|q| (q[0], q[1], q[2])).collect() };
    let d = PyDict::new(py);
    d.set_item("face_kind", r.face_kind.clone())?;
    d.set_item("face_origin", tri(&r.face_origin))?;
    d.set_item("face_dir", tri(&r.face_dir))?;
    d.set_item("face_radius", r.face_radius.clone())?;
    d.set_item("face_concave", r.face_concave.iter().map(|c| *c != 0).collect::<Vec<bool>>())?;
    d.set_item("edge_kind", r.edge_kind.clone())?;
    d.set_item("edge_center", tri(&r.edge_center))?;
    d.set_item("edge_radius", r.edge_radius.clone())?;
    d.set_item("edge_dir", tri(&r.edge_dir))?;
    Ok(d)
}

/// edge_pieces_exact(kernel, shape) -> [[pieces]] per edge (rational circles as arcs)
#[pyfunction]
fn edge_pieces_exact<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape) -> PyResult<Bound<'py, PyList>> {
    let s = shape.s.clone();
    let p = call!(py, kernel, |k| k.edge_pieces_exact(&s))?;
    crate::step3b_piece_lists(py, &p)
}

/// spans_points_at_fractions(kernel, [span], [fraction]) -> [[(u, (x, y, z))]] per span: the batched
/// span_points_at_fractions (one crossing for a list of edges)
#[pyfunction]
#[allow(clippy::type_complexity)]
fn spans_points_at_fractions(py: Python<'_>, kernel: &Kernel, spans: Vec<SpanIn<'_>>, fractions: Vec<f64>)
    -> PyResult<Vec<Vec<(f64, (f64, f64, f64))>>> {
    let s = spans_in(&spans);
    call!(py, kernel, |k| {
        s.iter()
            .map(|sp| {
                let u = k.span_params_at_fractions(sp, &fractions)?;
                let p = k.curve_derivs(&sp.curve, &u, 0)?;
                Ok(u.into_iter().zip(p.chunks_exact(3).map(|q| (q[0], q[1], q[2]))).collect())
            })
            .collect::<mfcad_kernel::KResult<Vec<_>>>()
    })
}

/// face_surface_bundle(kernel, shape, faces, plane_frame=None, plane_normal=None) -> [((kind, data, sense),
/// {"ranges", "axis", "extrusion", "periodic"}, ((u0, u1, v0, v1), seam_u, seam_v))] per face: the batched
/// face_surface_def + surface_info + face_uv_bounds (one crossing for a body's faces)
#[pyfunction]
#[pyo3(signature = (kernel, shape, faces, plane_frame=None, plane_normal=None))]
fn face_surface_bundle<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape, faces: Vec<u32>, plane_frame: Option<([f64; 3], [f64; 3])>,
                            plane_normal: Option<[f64; 3]>) -> PyResult<Bound<'py, PyList>> {
    let (s, fr) = (shape.s.clone(), plane_frame.map(|(x, y)| [x, y]));
    let got = call!(py, kernel, |k| {
        faces
            .iter()
            .map(|&f| {
                let d = k.face_surface_def(&s, f, fr, plane_normal)?;
                let i = k.surface_info(&d)?;
                let b = k.face_uv_bounds(&s, f, &d)?;
                Ok((d, i, b))
            })
            .collect::<mfcad_kernel::KResult<Vec<_>>>()
    })?;
    let out = PyList::empty(py);
    for (d, i, b) in got {
        let info = PyDict::new(py);
        info.set_item("ranges", (i.ranges[0], i.ranges[1], i.ranges[2], i.ranges[3]))?;
        info.set_item("axis", i.axis)?;
        info.set_item("extrusion", i.extrusion)?;
        info.set_item("periodic", (i.periodic[0], i.periodic[1]))?;
        let bb = b.bounds;
        out.append(((d.kind, d.data, d.sense), info, ((bb[0], bb[1], bb[2], bb[3]), b.seam_u, b.seam_v)))?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(planar_face_toward, m)?)?;
    m.add_function(wrap_pyfunction!(offset_wire_2d, m)?)?;
    m.add_function(wrap_pyfunction!(oriented_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(span_bboxes, m)?)?;
    m.add_function(wrap_pyfunction!(spline_recognition, m)?)?;
    m.add_function(wrap_pyfunction!(edge_pieces_exact, m)?)?;
    m.add_function(wrap_pyfunction!(spans_points_at_fractions, m)?)?;
    m.add_function(wrap_pyfunction!(face_surface_bundle, m)?)?;
    Ok(())
}
