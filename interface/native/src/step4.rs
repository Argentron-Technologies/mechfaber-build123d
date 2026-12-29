//! Step 4 trait methods for Python (the remaining geometry), as module functions taking the
//! `Kernel` first: `_native.sweep(kernel, profile, path, ...)`. Kept apart from lib.rs so the
//! additions of parallel steps merge cleanly.
//!
//! Curves cross as lists of pieces `[(kind, [numbers...]), ...]` ("line" / "arc" / "nurbs",
//! `Shape.edge_pieces`' layouts), the pieces of one profile end to end; a list of curves is a list
//! of such lists. Shapes come back as `OpResult` (`.shape`, `.lineage`), STEP bodies as `Shape`.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use mfcad_kernel::columns::piece_kind;
use mfcad_kernel::{EdgePieces, Interpolation, PathPiece, RailSection, SplineCurve, StepHeader, SweepFrame, SweepLaws, SweepOrientation, SweepTransition};

use crate::{flat, Kernel, OpResult, Py2, Shape};

pub(crate) type Pieces = Vec<(String, Vec<f64>)>;

pub(crate) fn kind_of(kind: &str) -> PyResult<u8> {
    match kind {
        "line" => Ok(piece_kind::LINE),
        "arc" => Ok(piece_kind::ARC),
        "nurbs" => Ok(piece_kind::NURBS),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("piece kind {kind:?}: line, arc or nurbs"))),
    }
}

pub(crate) fn push(p: &mut EdgePieces, pieces: &Pieces) -> PyResult<()> {
    for (kind, d) in pieces {
        p.kind.push(kind_of(kind)?);
        p.data.extend_from_slice(d);
        p.data_offsets.push(p.data.len() as u32);
    }
    p.edge_offsets.push(p.kind.len() as u32);
    Ok(())
}

pub(crate) fn empty() -> EdgePieces {
    EdgePieces { edge_offsets: vec![0], data_offsets: vec![0], ..EdgePieces::default() }
}

/// One curve (pieces end to end) as one edge.
pub(crate) fn one(pieces: &Pieces) -> PyResult<EdgePieces> {
    let mut p = empty();
    push(&mut p, pieces)?;
    Ok(p)
}

/// Every piece as its own curve (rails).
pub(crate) fn each(pieces: &Pieces) -> PyResult<EdgePieces> {
    let mut p = empty();
    for pc in pieces {
        push(&mut p, &vec![pc.clone()])?;
    }
    Ok(p)
}

pub(crate) fn to_py(py: Python<'_>, p: &EdgePieces) -> PyResult<Py<PyList>> {
    let out = PyList::empty(py);
    for i in 0..p.edges() {
        let row = PyList::empty(py);
        for (kind, d) in p.pieces(i) {
            let name = match kind {
                piece_kind::LINE => "line",
                piece_kind::ARC => "arc",
                _ => "nurbs",
            };
            row.append((name, PyList::new(py, d)?))?;
        }
        out.append(row)?;
    }
    Ok(out.unbind())
}

fn spline_dict(py: Python<'_>, s: SplineCurve) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("degree", s.degree)?;
    d.set_item("poles", s.poles.chunks(3).map(|c| (c[0], c[1], c[2])).collect::<Vec<_>>())?;
    d.set_item("weights", if s.weights.is_empty() { None } else { Some(s.weights) })?;
    d.set_item("knots", s.knots)?;
    d.set_item("mults", s.mults)?;
    d.set_item("periodic", s.periodic)?;
    Ok(d.unbind())
}

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

// ------------------------------------------------------------------ curves

/// interpolate_points(kernel, points, params=None, periodic=False, tangents=None, flags=None, scale=True,
/// tol=1e-6) -> {"degree", "poles", "weights", "knots", "mults", "periodic"} (OCCT GeomAPI_Interpolate's spline)
#[pyfunction]
#[pyo3(signature = (kernel, points, params=None, periodic=false, tangents=None, flags=None, scale=true, tol=1e-6))]
#[allow(clippy::too_many_arguments)]
fn interpolate_points(
    py: Python<'_>,
    kernel: &Kernel,
    points: &Bound<'_, PyAny>,
    params: Option<Vec<f64>>,
    periodic: bool,
    tangents: Option<&Bound<'_, PyAny>>,
    flags: Option<Vec<bool>>,
    scale: bool,
    tol: f64,
) -> PyResult<Py<PyDict>> {
    let pts = flat(py, points)?;
    let how = Interpolation {
        params: params.unwrap_or_default(),
        periodic,
        tangents: match tangents {
            Some(t) => flat(py, t)?,
            None => vec![],
        },
        tangent_flags: flags.unwrap_or_default(),
        scale,
        tolerance: tol,
    };
    let s = call!(py, kernel, |k| k.interpolate_points(&pts, &how))?;
    spline_dict(py, s)
}

/// approximate_points(kernel, points, tol, min_degree, max_degree) -> spline dict (OCCT GeomAPI_PointsToBSpline's)
#[pyfunction]
fn approximate_points(py: Python<'_>, kernel: &Kernel, points: &Bound<'_, PyAny>, tol: f64, min_degree: u32, max_degree: u32) -> PyResult<Py<PyDict>> {
    let pts = flat(py, points)?;
    let s = call!(py, kernel, |k| k.approximate_points(&pts, tol, min_degree, max_degree))?;
    spline_dict(py, s)
}

/// spline_through(kernel, points, degree=3, start=None, end=None) -> (kind, numbers): the kernel's own spline
#[pyfunction]
#[pyo3(signature = (kernel, points, degree=3, start=None, end=None))]
fn spline_through(
    py: Python<'_>,
    kernel: &Kernel,
    points: &Bound<'_, PyAny>,
    degree: u32,
    start: Option<[f64; 3]>,
    end: Option<[f64; 3]>,
) -> PyResult<(String, Vec<f64>)> {
    let pts = flat(py, points)?;
    let p = call!(py, kernel, |k| k.spline_through(&pts, degree, start, end))?;
    let (_, d) = p.pieces(0)[0];
    Ok(("nurbs".to_string(), d.to_vec()))
}

/// offset_curve(kernel, piece, distance, left, tol) -> ([pieces], normal)
#[pyfunction]
fn offset_curve(py: Python<'_>, kernel: &Kernel, piece: (String, Vec<f64>), distance: f64, left: bool, tol: f64) -> PyResult<(Py<PyList>, [f64; 3])> {
    let c = one(&vec![piece])?;
    let (p, n) = call!(py, kernel, |k| k.offset_curve(&c, distance, left, tol))?;
    let l = to_py(py, &p)?;
    let flat_list = PyList::empty(py);
    for row in l.bind(py).iter() {
        for pc in row.downcast::<PyList>()?.iter() {
            flat_list.append(pc)?;
        }
    }
    Ok((flat_list.unbind(), n))
}

/// project_curves(kernel, shape, face, pieces, direction) -> [[pieces] per projected curve]
#[pyfunction]
fn project_curves(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, pieces: Pieces, direction: [f64; 3]) -> PyResult<Py<PyList>> {
    let (c, s) = (each(&pieces)?, shape.s.clone());
    let p = call!(py, kernel, |k| k.project_curves(&s, face, &c, direction))?;
    to_py(py, &p)
}

/// curve_crossings(kernel, piece_a, piece_b, tol) -> [(a, b, (x, y, z))]
#[pyfunction]
fn curve_crossings(py: Python<'_>, kernel: &Kernel, a: (String, Vec<f64>), b: (String, Vec<f64>), tol: f64) -> PyResult<Vec<(f64, f64, [f64; 3])>> {
    let (pa, pb) = (one(&vec![a])?, one(&vec![b])?);
    let x = call!(py, kernel, |k| k.curve_crossings(&pa, &pb, tol))?;
    Ok(x.iter().map(|c| (c.a, c.b, c.point)).collect())
}

// ------------------------------------------------------------------ sweeps

/// extrude_profile(kernel, pieces, direction (unit), distance, draft=0, cap=True) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, pieces, direction, distance, draft=0.0, cap=true))]
fn extrude_profile(py: Python<'_>, kernel: &Kernel, pieces: Pieces, direction: [f64; 3], distance: f64, draft: f64, cap: bool) -> PyResult<OpResult> {
    let p = one(&pieces)?;
    let r = call!(py, kernel, |k| k.extrude_profile(&p, direction, distance, draft, cap))?;
    OpResult::wrap(py, r)
}

/// revolve_profile(kernel, pieces, origin, axis, angle (radians), cap=True) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, pieces, origin, axis, angle, cap=true))]
fn revolve_profile(py: Python<'_>, kernel: &Kernel, pieces: Pieces, origin: [f64; 3], axis: [f64; 3], angle: f64, cap: bool) -> PyResult<OpResult> {
    let p = one(&pieces)?;
    let r = call!(py, kernel, |k| k.revolve_profile(&p, origin, axis, angle, cap))?;
    OpResult::wrap(py, r)
}

/// sweep(kernel, profile, path, frame="follow" | "translate" | "upright", up=None, cap=True,
/// transition="transformed" | "right" | "round") -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, profile, path, frame="follow", up=None, cap=true, transition="transformed"))]
#[allow(clippy::too_many_arguments)]
fn sweep(py: Python<'_>, kernel: &Kernel, profile: Pieces, path: Pieces, frame: &str, up: Option<[f64; 3]>, cap: bool, transition: &str) -> PyResult<OpResult> {
    let t = match transition {
        "transformed" => SweepTransition::Transformed,
        "right" => SweepTransition::Right,
        "round" => SweepTransition::Round,
        other => return Err(pyo3::exceptions::PyValueError::new_err(format!("sweep: transition {other:?}"))),
    };
    let f = match frame {
        "translate" => SweepFrame::Translate,
        "frenet" => SweepFrame::Frenet,
        "upright" => SweepFrame::Upright(up.unwrap_or([0.0, 0.0, 1.0])),
        _ => SweepFrame::Follow,
    };
    let (p, q) = (one(&profile)?, one(&path)?);
    let r = call!(py, kernel, |k| k.sweep(&p, &q, f, t, cap))?;
    OpResult::wrap(py, r)
}

/// sweep_laws(kernel, profile, normal, path, twist=0, end_scale=1, rails=[], orientation="perpendicular",
/// direction=None) -> OpResult. path pieces: ("line", [a3, b3]) | ("arc", [centre3, axis3, start3, angle])
/// | ("helix", [centre3, axis3, start3, angle, rise])
#[pyfunction]
#[pyo3(signature = (kernel, profile, normal, path, twist=0.0, end_scale=1.0, rails=vec![], orientation="perpendicular", direction=None))]
#[allow(clippy::too_many_arguments)]
fn sweep_laws(
    py: Python<'_>,
    kernel: &Kernel,
    profile: Pieces,
    normal: [f64; 3],
    path: Pieces,
    twist: f64,
    end_scale: f64,
    rails: Pieces,
    orientation: &str,
    direction: Option<[f64; 3]>,
) -> PyResult<OpResult> {
    let bad = || pyo3::exceptions::PyValueError::new_err("bad path piece");
    let pp = path
        .iter()
        .map(|(kind, v)| {
            let p = |i: usize| [v[i], v[i + 1], v[i + 2]];
            match (kind.as_str(), v.len()) {
                ("line", 6) => Ok(PathPiece::Line { a: p(0), b: p(3) }),
                ("arc", 10) => Ok(PathPiece::Arc { centre: p(0), axis: p(3), start: p(6), angle: v[9] }),
                ("helix", 11) => Ok(PathPiece::Helix { centre: p(0), axis: p(3), start: p(6), angle: v[9], rise: v[10] }),
                _ => Err(bad()),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let laws = SweepLaws {
        orientation: match orientation {
            "parallel" => SweepOrientation::Parallel,
            "direction" => SweepOrientation::Direction(direction.unwrap_or([0.0, 0.0, 1.0])),
            _ => SweepOrientation::Perpendicular,
        },
        twist,
        end_scale,
        rails: each(&rails)?,
    };
    let p = one(&profile)?;
    let r = call!(py, kernel, |k| k.sweep_laws(&p, normal, &pp, &laws))?;
    OpResult::wrap(py, r)
}

/// screw_sweep(kernel, profile, origin, axis, pitch, turns, tol) -> OpResult
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn screw_sweep(py: Python<'_>, kernel: &Kernel, profile: Pieces, origin: [f64; 3], axis: [f64; 3], pitch: f64, turns: f64, tol: f64) -> PyResult<OpResult> {
    let p = one(&profile)?;
    let r = call!(py, kernel, |k| k.screw_sweep(&p, origin, axis, pitch, turns, tol))?;
    OpResult::wrap(py, r)
}

/// thread_section(kernel, designation, internal, face_r) -> ([(radius, axial)], pitch)
#[pyfunction]
fn thread_section(py: Python<'_>, kernel: &Kernel, designation: String, internal: bool, face_r: f64) -> PyResult<(Vec<(f64, f64)>, f64)> {
    let (s, pitch) = call!(py, kernel, |k| k.thread_section(&designation, internal, face_r))?;
    Ok((s.chunks(2).map(|c| (c[0], c[1])).collect(), pitch))
}

/// thread_groove(kernel, section [(radius, axial)], origin, axis, radial, pitch, turns) -> OpResult
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn thread_groove(
    py: Python<'_>,
    kernel: &Kernel,
    section: Vec<(f64, f64)>,
    origin: [f64; 3],
    axis: [f64; 3],
    radial: [f64; 3],
    pitch: f64,
    turns: f64,
) -> PyResult<OpResult> {
    let s: Vec<f64> = section.iter().flat_map(|(r, z)| [*r, *z]).collect();
    let r = call!(py, kernel, |k| k.thread_groove(&s, origin, axis, radial, pitch, turns))?;
    OpResult::wrap(py, r)
}

/// loft(kernel, [pieces per section], degree, cap=True) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, sections, degree=3, cap=true))]
fn loft(py: Python<'_>, kernel: &Kernel, sections: Vec<Pieces>, degree: u32, cap: bool) -> PyResult<OpResult> {
    let secs = sections.iter().map(one).collect::<PyResult<Vec<_>>>()?;
    let r = call!(py, kernel, |k| k.loft(&secs, degree, cap))?;
    OpResult::wrap(py, r)
}

/// loft_rails(kernel, [(origin, normal, pieces)], rails (one piece each), cap=True) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, sections, rails, cap=true))]
fn loft_rails(py: Python<'_>, kernel: &Kernel, sections: Vec<([f64; 3], [f64; 3], Pieces)>, rails: Pieces, cap: bool) -> PyResult<OpResult> {
    let secs = sections
        .iter()
        .map(|(o, n, c)| Ok(RailSection { origin: *o, normal: *n, curves: one(c)? }))
        .collect::<PyResult<Vec<_>>>()?;
    let rl = each(&rails)?;
    let r = call!(py, kernel, |k| k.loft_rails(&secs, &rl, cap))?;
    OpResult::wrap(py, r)
}

// ------------------------------------------------------------------ surfaces

/// ruled_surface(kernel, piece_a, piece_b) -> Shape
#[pyfunction]
fn ruled_surface(py: Python<'_>, kernel: &Kernel, a: (String, Vec<f64>), b: (String, Vec<f64>)) -> PyResult<OpResult> {
    let (pa, pb) = (one(&vec![a])?, one(&vec![b])?);
    call!(py, kernel, |k| k.ruled_surface(&pa, &pb)).and_then(|r| OpResult::wrap(py, r))
}

/// fill_surface(kernel, [piece per boundary curve]) -> Shape
#[pyfunction]
fn fill_surface(py: Python<'_>, kernel: &Kernel, boundary: Pieces) -> PyResult<OpResult> {
    let b = each(&boundary)?;
    call!(py, kernel, |k| k.fill_surface(&b)).and_then(|r| OpResult::wrap(py, r))
}

/// network_surface(kernel, [u pieces], [v pieces]) -> Shape
#[pyfunction]
fn network_surface(py: Python<'_>, kernel: &Kernel, us: Pieces, vs: Pieces) -> PyResult<OpResult> {
    let (u, v) = (each(&us)?, each(&vs)?);
    call!(py, kernel, |k| k.network_surface(&u, &v)).and_then(|r| OpResult::wrap(py, r))
}

/// grid_surface(kernel, points (rows*cols, 3), rows, cols, interpolate) -> Shape
#[pyfunction]
fn grid_surface(py: Python<'_>, kernel: &Kernel, points: &Bound<'_, PyAny>, rows: u32, cols: u32, interpolate: bool) -> PyResult<OpResult> {
    let p = flat(py, points)?;
    call!(py, kernel, |k| k.grid_surface(&p, rows, cols, interpolate)).and_then(|r| OpResult::wrap(py, r))
}

/// rational_grid_surface(kernel, points, weights, rows, cols, u_degree, v_degree) -> Shape
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rational_grid_surface(
    py: Python<'_>,
    kernel: &Kernel,
    points: &Bound<'_, PyAny>,
    weights: Vec<f64>,
    rows: u32,
    cols: u32,
    u_degree: u32,
    v_degree: u32,
) -> PyResult<OpResult> {
    let p = flat(py, points)?;
    call!(py, kernel, |k| k.rational_grid_surface(&p, &weights, rows, cols, u_degree, v_degree)).and_then(|r| OpResult::wrap(py, r))
}

// ------------------------------------------------------------------ splits and sections

/// section(kernel, shape, origin, x_dir, y_dir) -> Shape (planar faces)
#[pyfunction]
fn section(py: Python<'_>, kernel: &Kernel, shape: &Shape, origin: [f64; 3], x_dir: [f64; 3], y_dir: [f64; 3]) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.section(&s, origin, x_dir, y_dir)).and_then(|r| OpResult::wrap(py, r))
}

/// split_plane(kernel, shape, origin, u, v, extent) -> (behind, in front) or None
#[pyfunction]
fn split_plane(py: Python<'_>, kernel: &Kernel, shape: &Shape, origin: [f64; 3], u: [f64; 3], v: [f64; 3], extent: f64) -> PyResult<Option<(OpResult, OpResult)>> {
    let s = shape.s.clone();
    match call!(py, kernel, |k| k.split_plane(&s, origin, u, v, extent))? {
        Some((a, b)) => Ok(Some((OpResult::wrap(py, a)?, OpResult::wrap(py, b)?))),
        None => Ok(None),
    }
}

/// split_face(kernel, shape, face, pieces) -> Shape (the face imprinted by the curves on it)
#[pyfunction]
fn split_face(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, pieces: Pieces) -> PyResult<OpResult> {
    let (s, c) = (shape.s.clone(), each(&pieces)?);
    call!(py, kernel, |k| k.split_face(&s, face, &c)).and_then(|r| OpResult::wrap(py, r))
}

// ------------------------------------------------------------------ STEP

/// read_step_assembly(kernel, text) -> ([(name, item, shape, [placement 4x4, ...])], [failure, ...])
#[pyfunction]
#[allow(clippy::type_complexity)]
fn read_step_assembly(py: Python<'_>, kernel: &Kernel, text: String) -> PyResult<(Vec<(String, u64, Shape, Vec<Vec<[f64; 4]>>)>, Vec<String>)> {
    let r = call!(py, kernel, |k| k.read_step_assembly(&text))?;
    let bodies = r
        .bodies
        .into_iter()
        .map(|b| {
            let inst = b.instances.iter().map(|p| (0..4).map(|i| [p.m[4 * i], p.m[4 * i + 1], p.m[4 * i + 2], p.m[4 * i + 3]]).collect()).collect();
            (b.name, b.item, Shape { n: Default::default(), s: b.shape }, inst)
        })
        .collect();
    Ok((bodies, r.failures))
}

/// write_step_header(kernel, [(name, shape)], file_name, originating_system="mfcad") -> str
#[pyfunction]
#[pyo3(signature = (kernel, bodies, file_name, originating_system="mfcad"))]
fn write_step_header(py: Python<'_>, kernel: &Kernel, bodies: Vec<(String, PyRef<'_, Shape>)>, file_name: String, originating_system: &str) -> PyResult<String> {
    let b: Vec<(String, mfcad_kernel::Shape)> = bodies.into_iter().map(|(n, s)| (n, s.s.clone())).collect();
    let h = StepHeader { file_name, originating_system: originating_system.to_string() };
    call!(py, kernel, |k| k.write_step_header(&b, &h))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interpolate_points, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_points, m)?)?;
    m.add_function(wrap_pyfunction!(spline_through, m)?)?;
    m.add_function(wrap_pyfunction!(offset_curve, m)?)?;
    m.add_function(wrap_pyfunction!(project_curves, m)?)?;
    m.add_function(wrap_pyfunction!(curve_crossings, m)?)?;
    m.add_function(wrap_pyfunction!(extrude_profile, m)?)?;
    m.add_function(wrap_pyfunction!(revolve_profile, m)?)?;
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_laws, m)?)?;
    m.add_function(wrap_pyfunction!(screw_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(thread_section, m)?)?;
    m.add_function(wrap_pyfunction!(thread_groove, m)?)?;
    m.add_function(wrap_pyfunction!(loft, m)?)?;
    m.add_function(wrap_pyfunction!(loft_rails, m)?)?;
    m.add_function(wrap_pyfunction!(ruled_surface, m)?)?;
    m.add_function(wrap_pyfunction!(fill_surface, m)?)?;
    m.add_function(wrap_pyfunction!(network_surface, m)?)?;
    m.add_function(wrap_pyfunction!(grid_surface, m)?)?;
    m.add_function(wrap_pyfunction!(rational_grid_surface, m)?)?;
    m.add_function(wrap_pyfunction!(section, m)?)?;
    m.add_function(wrap_pyfunction!(split_plane, m)?)?;
    m.add_function(wrap_pyfunction!(split_face, m)?)?;
    m.add_function(wrap_pyfunction!(read_step_assembly, m)?)?;
    m.add_function(wrap_pyfunction!(write_step_header, m)?)?;
    Ok(())
}
