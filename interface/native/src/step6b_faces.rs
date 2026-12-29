//! Step 5 and step 6b-faces trait methods for Python, as module functions taking the `Kernel`
//! first (`_native.thicken(kernel, shape, ...)`): the blends and offsets of step 5 (until now
//! reachable from C only) and the face parameterisation, face queries, tangent chains, ray hits
//! and validity check of step 6b-faces. Kept apart from lib.rs so parallel additions merge cleanly.
//!
//! Surfaces cross as `(kind, [numbers], sense)` (`SurfaceDef`, `FaceSurfaces`' layouts).

use pyo3::prelude::*;
use pyo3::types::PyDict;

use mfcad_kernel::ChamferSecond;

use crate::{arr, arr_k, flat, surface_in, Kernel, OpResult, Py2, Shape};

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

// ------------------------------------------------------------------ step 5: blends (shell, offset_solid, thicken, draft: step6r.rs)



/// offset_sheet(kernel, shape, distance) -> OpResult
#[pyfunction]
fn offset_sheet(py: Python<'_>, kernel: &Kernel, shape: &Shape, distance: f64) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.offset_sheet(&s, distance)).and_then(|r| OpResult::wrap(py, r))
}



/// chamfer_sided(kernel, shape, edges, faces, distance, second, angle=False) -> OpResult: a second
/// distance along each edge's other face, or (angle) an angle in radians to the named face.
#[pyfunction]
#[pyo3(signature = (kernel, shape, edges, faces, distance, second, angle=false))]
#[allow(clippy::too_many_arguments)]
fn chamfer_sided(py: Python<'_>, kernel: &Kernel, shape: &Shape, edges: Vec<u32>, faces: Vec<u32>, distance: f64, second: f64, angle: bool)
    -> PyResult<OpResult> {
    let s = shape.s.clone();
    let sec = if angle { ChamferSecond::Angle(second) } else { ChamferSecond::Distance(second) };
    call!(py, kernel, |k| k.chamfer_sided(&s, &edges, &faces, distance, sec)).and_then(|r| OpResult::wrap(py, r))
}

/// fillet_variable(kernel, shape, edge, start, radii) -> OpResult
#[pyfunction]
fn fillet_variable(py: Python<'_>, kernel: &Kernel, shape: &Shape, edge: u32, start: [f64; 3], radii: Vec<f64>) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.fillet_variable(&s, edge, start, &radii)).and_then(|r| OpResult::wrap(py, r))
}

// ------------------------------------------------------------------ step 6b-faces

/// thicken_sheet(kernel, sheet, thickness, symmetric=False) -> OpResult (a closed sheet too: the wall to its offset)
#[pyfunction]
#[pyo3(signature = (kernel, shape, thickness, symmetric=false))]
fn thicken_sheet(py: Python<'_>, kernel: &Kernel, shape: &Shape, thickness: f64, symmetric: bool) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.thicken_sheet(&s, thickness, symmetric)).and_then(|r| OpResult::wrap(py, r))
}

/// sew_gap(kernel, shapes) -> the largest corner gap (within the kernel's resolution) a sew closes anyway
#[pyfunction]
fn sew_gap(py: Python<'_>, kernel: &Kernel, shapes: Vec<PyRef<'_, Shape>>) -> PyResult<f64> {
    let s: Vec<mfcad_kernel::Shape> = shapes.iter().map(|x| x.s.clone()).collect();
    call!(py, kernel, |k| k.sew_gap(&s))
}

/// transform_faces(kernel, shape, placement (4x4 column-vector)) -> OpResult (a planar sheet under a
/// degenerate map rebuilt from its mapped boundary; anything else as Kernel.transform)
#[pyfunction]
fn transform_faces(py: Python<'_>, kernel: &Kernel, shape: &Shape, placement: &Bound<'_, PyAny>) -> PyResult<OpResult> {
    let (s, p) = (shape.s.clone(), crate::placement_of(py, Some(placement))?);
    call!(py, kernel, |k| k.transform_faces(&s, &p)).and_then(|r| OpResult::wrap(py, r))
}

/// face_widths(kernel, shape, [(face, edge)]) -> [how far the face reaches from the edge]
#[pyfunction]
fn face_widths(py: Python<'_>, kernel: &Kernel, shape: &Shape, pairs: Vec<[u32; 2]>) -> PyResult<Vec<f64>> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.face_widths(&s, &pairs))
}

/// boolean_checked(kernel, op, target, tools) -> OpResult ("fuse" | "cut" | "common"; an unsound result is refused,
/// never retried)
#[pyfunction]
fn boolean_checked(py: Python<'_>, kernel: &Kernel, op: &str, target: &Shape, tools: Vec<PyRef<'_, Shape>>) -> PyResult<OpResult> {
    let (op, t, ts) = (crate::op_name(op)?, target.s.clone(), crate::shapes(&tools));
    call!(py, kernel, |k| k.boolean_checked(op, &t, &ts)).and_then(|r| OpResult::wrap(py, r))
}

/// boolean_unmerged(kernel, op, target, tools) -> OpResult (boolean_checked leaving faces on one surface unmerged:
/// build123d's clean=False)
#[pyfunction]
fn boolean_unmerged(py: Python<'_>, kernel: &Kernel, op: &str, target: &Shape, tools: Vec<PyRef<'_, Shape>>) -> PyResult<OpResult> {
    let (op, t, ts) = (crate::op_name(op)?, target.s.clone(), crate::shapes(&tools));
    call!(py, kernel, |k| k.boolean_unmerged(op, &t, &ts)).and_then(|r| OpResult::wrap(py, r))
}

/// split_sheet_plane(kernel, sheet, origin, normal, extent) -> [(OpResult, [side per face])] (+1 the normal's side)
#[pyfunction]
fn split_sheet_plane(py: Python<'_>, kernel: &Kernel, shape: &Shape, origin: [f64; 3], normal: [f64; 3], extent: f64)
    -> PyResult<Vec<(OpResult, Vec<i8>)>> {
    let s = shape.s.clone();
    let r = call!(py, kernel, |k| k.split_sheet_plane(&s, origin, normal, extent))?;
    r.pieces.into_iter().zip(r.sides).map(|(p, sd)| Ok((OpResult::wrap(py, p)?, sd))).collect()
}

/// face_interior_point(kernel, shape, face, surface, bounds) -> a point on the face's material
#[pyfunction]
fn face_interior_point(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, surface: (u8, Vec<f64>, bool), bounds: [f64; 4])
    -> PyResult<[f64; 3]> {
    let (s, d) = (shape.s.clone(), surface_in(surface));
    call!(py, kernel, |k| k.face_interior_point(&s, face, &d, bounds))
}

/// signed_distances(kernel, shape, points (n, 3)) -> [distance to the faces, + on their normals' side]
#[pyfunction]
fn signed_distances(py: Python<'_>, kernel: &Kernel, shape: &Shape, points: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let (s, p) = (shape.s.clone(), flat(py, points)?);
    call!(py, kernel, |k| k.signed_distances(&s, &p))
}

/// planar_boolean(kernel, op, [sheets a], [sheets b]) -> [OpResult, one one-face sheet per result face]
#[pyfunction]
fn planar_boolean(py: Python<'_>, kernel: &Kernel, op: &str, a: Vec<PyRef<'_, Shape>>, b: Vec<PyRef<'_, Shape>>) -> PyResult<Vec<OpResult>> {
    let (op, sa, sb) = (crate::op_name(op)?, crate::shapes(&a), crate::shapes(&b));
    let r = call!(py, kernel, |k| k.planar_boolean(op, &sa, &sb))?;
    r.into_iter().map(|x| OpResult::wrap(py, x)).collect()
}

/// closest_points(kernel, target_a, target_b) -> (distance, point on a, point on b); targets as clip_curve's
/// (("solid", shape) | ("faces", shape[, faces]) | ("point", p) | ("curves", [[pieces]])), one at least a shape
#[pyfunction]
fn closest_points(py: Python<'_>, kernel: &Kernel, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<(f64, [f64; 3], [f64; 3])> {
    let (ta, tb) = (crate::step3b_target(py, a)?, crate::step3b_target(py, b)?);
    call!(py, kernel, |k| k.closest_points(&ta, &tb))
}

/// fill_boundary(kernel, [pieces per boundary curve]) -> OpResult (a closed boundary filled smoothly)
#[pyfunction]
fn fill_boundary(py: Python<'_>, kernel: &Kernel, boundary: Vec<Vec<(String, Vec<f64>)>>) -> PyResult<OpResult> {
    let b = crate::step3b_pieces(&boundary)?;
    call!(py, kernel, |k| k.fill_boundary(&b)).and_then(|r| OpResult::wrap(py, r))
}

/// check_valid(kernel, shape) -> None when the validity check passes, else the failed test.
#[pyfunction]
fn check_valid(py: Python<'_>, kernel: &Kernel, shape: &Shape) -> PyResult<Option<String>> {
    let s = shape.s.clone();
    let v = call!(py, kernel, |k| k.check_valid(&s))?;
    Ok(if v.valid { None } else { Some(v.reason.unwrap_or_default()) })
}

/// tangent_chain(kernel, shape, edges, first_faces=None) -> (edges, first face of each)
#[pyfunction]
#[pyo3(signature = (kernel, shape, edges, first_faces=None))]
fn tangent_chain(py: Python<'_>, kernel: &Kernel, shape: &Shape, edges: Vec<u32>, first_faces: Option<Vec<u32>>) -> PyResult<(Vec<u32>, Vec<u32>)> {
    let (s, f) = (shape.s.clone(), first_faces.unwrap_or_default());
    call!(py, kernel, |k| k.tangent_chain(&s, &edges, &f))
}

/// face_surface_def(kernel, shape, face, plane_frame=None, plane_normal=None) -> (kind, [numbers], sense)
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, plane_frame=None, plane_normal=None))]
fn face_surface_def(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, plane_frame: Option<([f64; 3], [f64; 3])>,
                    plane_normal: Option<[f64; 3]>) -> PyResult<(u8, Vec<f64>, bool)> {
    let (s, fr) = (shape.s.clone(), plane_frame.map(|(x, y)| [x, y]));
    let d = call!(py, kernel, |k| k.face_surface_def(&s, face, fr, plane_normal))?;
    Ok((d.kind, d.data, d.sense))
}

/// surface_eval(kernel, surface, uv (n, 2)) -> {"points", "du", "dv", "duu", "duv", "dvv", "normals": (n, 3),
/// "k_min", "k_max": (n,)}
#[pyfunction]
fn surface_eval<'py>(py: Python<'py>, kernel: &Kernel, surface: (u8, Vec<f64>, bool), uv: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let (d, uv) = (surface_in(surface), flat(py, uv)?);
    let r = call!(py, kernel, |k| k.surface_eval(&d, &uv))?;
    let out = PyDict::new(py);
    out.set_item("points", arr_k(py, r.points, 3)?)?;
    out.set_item("du", arr_k(py, r.du, 3)?)?;
    out.set_item("dv", arr_k(py, r.dv, 3)?)?;
    out.set_item("duu", arr_k(py, r.duu, 3)?)?;
    out.set_item("duv", arr_k(py, r.duv, 3)?)?;
    out.set_item("dvv", arr_k(py, r.dvv, 3)?)?;
    out.set_item("normals", arr_k(py, r.normals, 3)?)?;
    out.set_item("k_min", arr(py, r.k_min))?;
    out.set_item("k_max", arr(py, r.k_max))?;
    Ok(out)
}

/// surface_params(kernel, surface, points (n, 3), bounds=None) -> (n, 3) array of (u, v, gap)
#[pyfunction]
#[pyo3(signature = (kernel, surface, points, bounds=None))]
fn surface_params<'py>(py: Python<'py>, kernel: &Kernel, surface: (u8, Vec<f64>, bool), points: &Bound<'_, PyAny>, bounds: Option<[f64; 4]>)
    -> PyResult<Bound<'py, PyAny>> {
    let (d, p) = (surface_in(surface), flat(py, points)?);
    let r = call!(py, kernel, |k| k.surface_params(&d, &p, bounds))?;
    arr_k(py, r, 3)
}

/// face_uv_bounds(kernel, shape, face, surface) -> ((u0, u1, v0, v1), seam u or None, seam v or None)
#[pyfunction]
#[allow(clippy::type_complexity)]
fn face_uv_bounds(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, surface: (u8, Vec<f64>, bool))
    -> PyResult<((f64, f64, f64, f64), Option<f64>, Option<f64>)> {
    let (s, d) = (shape.s.clone(), surface_in(surface));
    let r = call!(py, kernel, |k| k.face_uv_bounds(&s, face, &d))?;
    let b = r.bounds;
    Ok(((b[0], b[1], b[2], b[3]), r.seam_u, r.seam_v))
}

/// surface_info(kernel, surface) -> {"ranges": (u0, u1, v0, v1), "axis", "extrusion" (or None), "periodic": (u, v)}
#[pyfunction]
fn surface_info<'py>(py: Python<'py>, kernel: &Kernel, surface: (u8, Vec<f64>, bool)) -> PyResult<Bound<'py, PyDict>> {
    let d = surface_in(surface);
    let r = call!(py, kernel, |k| k.surface_info(&d))?;
    let out = PyDict::new(py);
    out.set_item("ranges", (r.ranges[0], r.ranges[1], r.ranges[2], r.ranges[3]))?;
    out.set_item("axis", r.axis)?;
    out.set_item("extrusion", r.extrusion)?;
    out.set_item("periodic", (r.periodic[0], r.periodic[1]))?;
    Ok(out)
}

/// points_on_face(kernel, shape, face, points (n, 3), tol=0) -> [bool]
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, points, tol=0.0))]
fn points_on_face(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, points: &Bound<'_, PyAny>, tol: f64) -> PyResult<Vec<bool>> {
    let (s, p) = (shape.s.clone(), flat(py, points)?);
    call!(py, kernel, |k| k.points_on_face(&s, face, &p, tol))
}

/// face_normals_at(kernel, shape, face, points (n, 3)) -> (n, 3) outward unit normals
#[pyfunction]
fn face_normals_at<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape, face: u32, points: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let (s, p) = (shape.s.clone(), flat(py, points)?);
    let r = call!(py, kernel, |k| k.face_normals_at(&s, face, &p))?;
    arr_k(py, r, 3)
}

/// ray_hits(kernel, shape, origins (n, 3), directions (n, 3)) -> (offsets (n+1,), faces, points (m, 3), distances)
#[pyfunction]
#[allow(clippy::type_complexity)]
fn ray_hits<'py>(py: Python<'py>, kernel: &Kernel, shape: &Shape, origins: &Bound<'_, PyAny>, directions: &Bound<'_, PyAny>)
    -> PyResult<(Vec<u32>, Vec<u32>, Bound<'py, PyAny>, Vec<f64>)> {
    let (s, o, d) = (shape.s.clone(), flat(py, origins)?, flat(py, directions)?);
    let r = call!(py, kernel, |k| k.ray_hits(&s, &o, &d))?;
    Ok((r.offsets, r.face, arr_k(py, r.point, 3)?, r.distance))
}

/// transform_values(kernel, placement (4x4 column-vector), directions, points) -> (unit directions moved, points
/// moved): values a caller keeps beside a shape, carried through the shape's placement.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn transform_values(py: Python<'_>, kernel: &Kernel, placement: &Bound<'_, PyAny>, directions: Vec<[f64; 3]>, points: Vec<[f64; 3]>)
    -> PyResult<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
    let _ = kernel;
    let p = crate::placement_of(py, Some(placement))?;
    let d = directions.into_iter().map(|v| mfcad_kernel::placement::normalized(p.apply_vector(v))).collect();
    Ok((d, points.into_iter().map(|q| p.apply_point(q)).collect()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transform_values, m)?)?;
    m.add_function(wrap_pyfunction!(offset_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(chamfer_sided, m)?)?;
    m.add_function(wrap_pyfunction!(fillet_variable, m)?)?;
    m.add_function(wrap_pyfunction!(thicken_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(sew_gap, m)?)?;
    m.add_function(wrap_pyfunction!(transform_faces, m)?)?;
    m.add_function(wrap_pyfunction!(face_widths, m)?)?;
    m.add_function(wrap_pyfunction!(boolean_checked, m)?)?;
    m.add_function(wrap_pyfunction!(boolean_unmerged, m)?)?;
    m.add_function(wrap_pyfunction!(split_sheet_plane, m)?)?;
    m.add_function(wrap_pyfunction!(face_interior_point, m)?)?;
    m.add_function(wrap_pyfunction!(signed_distances, m)?)?;
    m.add_function(wrap_pyfunction!(planar_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(closest_points, m)?)?;
    m.add_function(wrap_pyfunction!(fill_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(check_valid, m)?)?;
    m.add_function(wrap_pyfunction!(tangent_chain, m)?)?;
    m.add_function(wrap_pyfunction!(face_surface_def, m)?)?;
    m.add_function(wrap_pyfunction!(surface_eval, m)?)?;
    m.add_function(wrap_pyfunction!(surface_params, m)?)?;
    m.add_function(wrap_pyfunction!(face_uv_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(surface_info, m)?)?;
    m.add_function(wrap_pyfunction!(points_on_face, m)?)?;
    m.add_function(wrap_pyfunction!(face_normals_at, m)?)?;
    m.add_function(wrap_pyfunction!(ray_hits, m)?)?;
    Ok(())
}
