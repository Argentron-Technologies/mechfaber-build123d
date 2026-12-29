//! Step 6b-rest trait methods for Python, as module functions taking the `Kernel` first (as
//! step4.rs): the 2D tangency solvers, silhouettes, STEP assembly writing and the sweep / extrude
//! leftovers. Curves cross as step4.rs's pieces `[(kind, [numbers...]), ...]`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use mfcad_kernel::{ArcPick, CircleSpec, GccArg, Join, LineSpec, Qualifier, SectionFrame, UntilStop};

use crate::step4::{empty, one, push, to_py, Pieces};
use crate::{Kernel, OpResult, Py2, Shape};

macro_rules! call {
    ($py:expr, $k:expr, |$kk:ident| $body:expr) => {{
        let $kk = $k.k.clone();
        let id = $k.k.id();
        $py.allow_threads(move || $body).py($py, id)
    }};
}

// ------------------------------------------------------------------ 2D tangency

fn qualifier(q: &str) -> PyResult<Qualifier> {
    Ok(match q {
        "unqualified" => Qualifier::Unqualified,
        "enclosing" => Qualifier::Enclosing,
        "enclosed" => Qualifier::Enclosed,
        "outside" => Qualifier::Outside,
        _ => return Err(PyValueError::new_err(format!("qualifier {q:?}: unqualified, enclosing, enclosed or outside"))),
    })
}

/// ("point", (x, y)) or ("curve", pieces, qualifier)
fn gcc_arg(a: &Bound<'_, PyAny>) -> PyResult<GccArg> {
    let kind: String = a.get_item(0)?.extract()?;
    match kind.as_str() {
        "point" => Ok(GccArg::Point(a.get_item(1)?.extract()?)),
        "curve" => {
            let pieces: Pieces = a.get_item(1)?.extract()?;
            let q: String = a.get_item(2)?.extract()?;
            Ok(GccArg::Curve { curve: one(&pieces)?, qualifier: qualifier(&q)? })
        }
        _ => Err(PyValueError::new_err(format!("tangency argument {kind:?}: point or curve"))),
    }
}

/// tangent_arcs(kernel, args, spec, ends=(0, 1), pick="short") -> [(cx, cy, r, start, end, forward)]
///
/// args: [("point", (x, y)) | ("curve", pieces, qualifier)]; spec: ("radius", r) | ("centre_on", pieces) |
/// ("free",) | ("centre", (x, y)) | ("centre_on_radius", pieces, r); pick: short, long or both.
#[pyfunction]
#[pyo3(signature = (kernel, args, spec, ends=(0, 1), pick="short"))]
fn tangent_arcs(
    py: Python<'_>,
    kernel: &Kernel,
    args: Vec<Bound<'_, PyAny>>,
    spec: Bound<'_, PyAny>,
    ends: (usize, usize),
    pick: &str,
) -> PyResult<Vec<(f64, f64, f64, f64, f64, bool)>> {
    let a = args.iter().map(gcc_arg).collect::<PyResult<Vec<_>>>()?;
    let kind: String = spec.get_item(0)?.extract()?;
    let s = match kind.as_str() {
        "radius" => CircleSpec::Radius(spec.get_item(1)?.extract()?),
        "centre_on" => CircleSpec::CentreOn(one(&spec.get_item(1)?.extract::<Pieces>()?)?),
        "free" => CircleSpec::Free,
        "centre" => CircleSpec::Centre(spec.get_item(1)?.extract()?),
        "centre_on_radius" => CircleSpec::CentreOnRadius(one(&spec.get_item(1)?.extract::<Pieces>()?)?, spec.get_item(2)?.extract()?),
        _ => return Err(PyValueError::new_err(format!("circle constraint {kind:?}"))),
    };
    let p = match pick {
        "short" => ArcPick::Short,
        "long" => ArcPick::Long,
        "both" => ArcPick::Both,
        _ => return Err(PyValueError::new_err(format!("pick {pick:?}: short, long or both"))),
    };
    let arcs = call!(py, kernel, |k| k.tangent_arcs(&a, &s, [ends.0, ends.1], p))?;
    Ok(arcs.into_iter().map(|c| (c.centre[0], c.centre[1], c.radius, c.start, c.end, c.forward)).collect())
}

/// tangent_lines(kernel, arg, spec) -> [(x1, y1, x2, y2)]
///
/// spec: ("tangent", arg) | ("angle", (ox, oy), (dx, dy), angle)
#[pyfunction]
fn tangent_lines(py: Python<'_>, kernel: &Kernel, arg: Bound<'_, PyAny>, spec: Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let a = gcc_arg(&arg)?;
    let kind: String = spec.get_item(0)?.extract()?;
    let s = match kind.as_str() {
        "tangent" => LineSpec::Tangent(gcc_arg(&spec.get_item(1)?)?),
        "angle" => LineSpec::Angle { origin: spec.get_item(1)?.extract()?, direction: spec.get_item(2)?.extract()?, angle: spec.get_item(3)?.extract()? },
        _ => return Err(PyValueError::new_err(format!("line constraint {kind:?}"))),
    };
    let lines = call!(py, kernel, |k| k.tangent_lines(&a, &s))?;
    Ok(lines.into_iter().map(|l| (l[0], l[1], l[2], l[3])).collect())
}

// ------------------------------------------------------------------ sweeps, lofts, extrusions

fn shapes(v: &[PyRef<'_, Shape>]) -> Vec<mfcad_kernel::Shape> {
    v.iter().map(|s| s.s.clone()).collect()
}

/// loft_sections(kernel, sections, ruled=False, cap=True, start=None, end=None) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, sections, ruled=false, cap=true, start=None, end=None))]
fn loft_sections(py: Python<'_>, kernel: &Kernel, sections: Vec<Pieces>, ruled: bool, cap: bool, start: Option<[f64; 3]>, end: Option<[f64; 3]>) -> PyResult<OpResult> {
    let secs = sections.iter().map(one).collect::<PyResult<Vec<_>>>()?;
    call!(py, kernel, |k| k.loft_sections(&secs, ruled, cap, start, end)).and_then(|r| OpResult::wrap(py, r))
}

/// sweep_sections(kernel, profiles, path, cap=True, binormal=None, spine=None) -> OpResult
/// (a rotation-minimizing frame unless a binormal vector or an auxiliary spine curve is given)
#[pyfunction]
#[pyo3(signature = (kernel, profiles, path, cap=true, binormal=None, spine=None))]
fn sweep_sections(py: Python<'_>, kernel: &Kernel, profiles: Vec<Pieces>, path: Pieces, cap: bool, binormal: Option<[f64; 3]>, spine: Option<Pieces>) -> PyResult<OpResult> {
    let ps = profiles.iter().map(one).collect::<PyResult<Vec<_>>>()?;
    let p = one(&path)?;
    let frame = match (binormal, spine) {
        (Some(v), _) => SectionFrame::Binormal(v),
        (None, Some(s)) => SectionFrame::Spine(one(&s)?),
        _ => SectionFrame::Rmf,
    };
    call!(py, kernel, |k| k.sweep_sections(&ps, &p, cap, &frame)).and_then(|r| OpResult::wrap(py, r))
}

/// extrude_face(kernel, shape, face, direction, distance, draft=0.0, inner_draft=0.0) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, direction, distance, draft=0.0, inner_draft=0.0))]
#[allow(clippy::too_many_arguments)]
fn extrude_face(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, direction: [f64; 3], distance: f64, draft: f64, inner_draft: f64) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.extrude_face(&s, face, direction, distance, draft, inner_draft)).and_then(|r| OpResult::wrap(py, r))
}

/// extrude_until(kernel, shape, face, direction, targets, stop="next", taper=0.0) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, direction, targets, stop="next", taper=0.0))]
#[allow(clippy::too_many_arguments)]
fn extrude_until(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, direction: [f64; 3], targets: Vec<PyRef<'_, Shape>>, stop: &str, taper: f64) -> PyResult<OpResult> {
    let st = match stop {
        "next" => UntilStop::Next,
        "last" => UntilStop::Last,
        _ => return Err(PyValueError::new_err(format!("stop {stop:?}: next or last"))),
    };
    let (s, ts) = (shape.s.clone(), shapes(&targets));
    call!(py, kernel, |k| k.extrude_until(&s, face, direction, &ts, st, taper)).and_then(|r| OpResult::wrap(py, r))
}

/// fill_through(kernel, boundary, points) -> OpResult (boundary: a list of curves, one closed or 4)
#[pyfunction]
fn fill_through(py: Python<'_>, kernel: &Kernel, boundary: Vec<Pieces>, points: Vec<[f64; 3]>) -> PyResult<OpResult> {
    let mut b = empty();
    for c in &boundary {
        push(&mut b, c)?;
    }
    let pts: Vec<f64> = points.iter().flat_map(|p| *p).collect();
    call!(py, kernel, |k| k.fill_through(&b, &pts)).and_then(|r| OpResult::wrap(py, r))
}

// ------------------------------------------------------------------ step 5 offsets for Python

fn join_of(j: &str) -> PyResult<Join> {
    match j {
        "arc" => Ok(Join::Arc),
        "intersection" => Ok(Join::Intersection),
        _ => Err(PyValueError::new_err(format!("join {j:?}: arc or intersection"))),
    }
}

/// shell(kernel, shape, open_faces, thickness, join="arc") -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, open, thickness, join="arc"))]
fn shell(py: Python<'_>, kernel: &Kernel, shape: &Shape, open: Vec<u32>, thickness: f64, join: &str) -> PyResult<OpResult> {
    let (s, j) = (shape.s.clone(), join_of(join)?);
    call!(py, kernel, |k| k.shell(&s, &open, thickness, j)).and_then(|r| OpResult::wrap(py, r))
}

/// shell_outward(kernel, shape, open_faces, thickness, join="arc") -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, open, thickness, join="arc"))]
fn shell_outward(py: Python<'_>, kernel: &Kernel, shape: &Shape, open: Vec<u32>, thickness: f64, join: &str) -> PyResult<OpResult> {
    let (s, j) = (shape.s.clone(), join_of(join)?);
    call!(py, kernel, |k| k.shell_outward(&s, &open, thickness, j)).and_then(|r| OpResult::wrap(py, r))
}

/// offset_solid(kernel, shape, distance, join="arc") -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, distance, join="arc"))]
fn offset_solid(py: Python<'_>, kernel: &Kernel, shape: &Shape, distance: f64, join: &str) -> PyResult<OpResult> {
    let (s, j) = (shape.s.clone(), join_of(join)?);
    call!(py, kernel, |k| k.offset_solid(&s, distance, j)).and_then(|r| OpResult::wrap(py, r))
}

/// thicken(kernel, shape, thickness, symmetric=False) -> OpResult
#[pyfunction]
#[pyo3(signature = (kernel, shape, thickness, symmetric=false))]
fn thicken(py: Python<'_>, kernel: &Kernel, shape: &Shape, thickness: f64, symmetric: bool) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.thicken(&s, thickness, symmetric)).and_then(|r| OpResult::wrap(py, r))
}

/// draft(kernel, shape, faces, origin, normal, pull, angle) -> OpResult
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn draft(py: Python<'_>, kernel: &Kernel, shape: &Shape, faces: Vec<u32>, origin: [f64; 3], normal: [f64; 3], pull: [f64; 3], angle: f64) -> PyResult<OpResult> {
    let s = shape.s.clone();
    call!(py, kernel, |k| k.draft(&s, &faces, origin, normal, pull, angle)).and_then(|r| OpResult::wrap(py, r))
}

// ------------------------------------------------------------------ STEP product trees

type Rows = Vec<[f64; 4]>;

fn placement_rows(m: &Rows) -> PyResult<mfcad_kernel::Placement> {
    if m.len() < 3 {
        return Err(PyValueError::new_err("a placement is 3 or 4 rows of 4"));
    }
    let mut v = [0.0; 16];
    for i in 0..3 {
        v[4 * i..4 * i + 4].copy_from_slice(&m[i]);
    }
    v[15] = 1.0;
    Ok(mfcad_kernel::Placement::from_rows(v))
}

fn rows_of(p: &mfcad_kernel::Placement) -> Rows {
    (0..4).map(|i| [p.m[4 * i], p.m[4 * i + 1], p.m[4 * i + 2], p.m[4 * i + 3]]).collect()
}

type NodeIn<'py> = (String, Option<Rows>, Option<[f64; 4]>, Vec<PyRef<'py, Shape>>, Vec<Pieces>, Vec<[f64; 3]>, Vec<usize>);

/// write_step_tree(kernel, nodes, root, root_place=None, unit="MM", file_name="", time_stamp="") -> str
///
/// nodes: [(name, location rows or None, rgba or None, [shape], [pieces per curve], [(x, y, z)], [child index])];
/// root_place: (assembly name, rows) to write the root as one placed instance.
#[pyfunction]
#[pyo3(signature = (kernel, nodes, root, root_place=None, unit="MM", file_name="", time_stamp=""))]
#[allow(clippy::too_many_arguments)]
fn write_step_tree(
    py: Python<'_>,
    kernel: &Kernel,
    nodes: Vec<NodeIn<'_>>,
    root: usize,
    root_place: Option<(String, Rows)>,
    unit: &str,
    file_name: &str,
    time_stamp: &str,
) -> PyResult<String> {
    let mut out = Vec::with_capacity(nodes.len());
    for (name, loc, colour, bodies, curves, points, children) in nodes {
        let mut c = empty();
        for pc in &curves {
            push(&mut c, pc)?;
        }
        out.push(mfcad_kernel::StepNodeOut {
            name,
            location: match loc {
                Some(r) => placement_rows(&r)?,
                None => mfcad_kernel::Placement::IDENTITY,
            },
            colour,
            bodies: shapes(&bodies),
            curves: c,
            points: points.iter().flat_map(|p| *p).collect(),
            children,
        });
    }
    let rp = match root_place {
        Some((n, r)) => Some((n, placement_rows(&r)?)),
        None => None,
    };
    let (unit, file_name, time_stamp) = (unit.to_string(), file_name.to_string(), time_stamp.to_string());
    call!(py, kernel, |k| k.write_step_tree(&out, root, rp.as_ref().map(|(n, p)| (n.as_str(), p)), &unit, &file_name, &time_stamp))
}

type ProductOut = (u64, String, Vec<(Shape, Option<[f64; 4]>, u64)>, Vec<(Py<pyo3::types::PyList>, Option<[f64; 4]>)>, Vec<(u64, Rows)>);

/// read_step_tree(kernel, text) -> ([(pd, name, [(shape, rgba, rep)], [(pieces, rgba)], [(child pd, rows)])],
/// roots, [(shape, rgba)], failures)
#[pyfunction]
#[allow(clippy::type_complexity)]
fn read_step_tree(py: Python<'_>, kernel: &Kernel, text: String) -> PyResult<(Vec<ProductOut>, Vec<u64>, Vec<(Shape, Option<[f64; 4]>)>, Vec<String>)> {
    let t = call!(py, kernel, |k| k.read_step_tree(&text))?;
    let mut products = Vec::new();
    for (pd, p) in t.products {
        let bodies = p.bodies.into_iter().map(|(s, c, r)| (Shape { n: Default::default(), s }, c, r)).collect();
        let mut curves = Vec::new();
        for (ep, c) in &p.curves {
            let l = to_py(py, ep)?;
            let first = l.bind(py).get_item(0)?.downcast_into::<pyo3::types::PyList>()?.unbind();
            curves.push((first, *c));
        }
        let children = p.children.iter().map(|(c, m)| (*c, rows_of(m))).collect();
        products.push((pd, p.name, bodies, curves, children));
    }
    let loose = t.loose.into_iter().map(|(s, c)| (Shape { n: Default::default(), s }, c)).collect();
    Ok((products, t.roots, loose, t.failures))
}

// ------------------------------------------------------------------ silhouettes

fn view_of(direction: Option<[f64; 3]>, eye: Option<[f64; 3]>) -> PyResult<mfcad_kernel::SilhouetteView> {
    match (direction, eye) {
        (Some(d), None) => Ok(mfcad_kernel::SilhouetteView::Parallel(d)),
        (None, Some(e)) => Ok(mfcad_kernel::SilhouetteView::Perspective(e)),
        _ => Err(PyValueError::new_err("one of direction or eye must be given")),
    }
}

/// contour_curves(kernel, shape, face, direction=None, eye=None) -> [pieces per contour piece]
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, direction=None, eye=None))]
fn contour_curves(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, direction: Option<[f64; 3]>, eye: Option<[f64; 3]>) -> PyResult<Py<pyo3::types::PyList>> {
    let (s, v) = (shape.s.clone(), view_of(direction, eye)?);
    let r = call!(py, kernel, |k| k.contour_curves(&s, face, &v))?;
    to_py(py, &r)
}

/// face_turns_through(kernel, shape, face, direction=None, eye=None) -> bool
#[pyfunction]
#[pyo3(signature = (kernel, shape, face, direction=None, eye=None))]
fn face_turns_through(py: Python<'_>, kernel: &Kernel, shape: &Shape, face: u32, direction: Option<[f64; 3]>, eye: Option<[f64; 3]>) -> PyResult<bool> {
    let (s, v) = (shape.s.clone(), view_of(direction, eye)?);
    call!(py, kernel, |k| k.face_turns_through(&s, face, &v))
}

/// curve_shadows(kernel, curves, origin, x_dir, normal, direction, drop_slits=False) -> [pieces per curve]
#[pyfunction]
#[pyo3(signature = (kernel, curves, origin, x_dir, normal, direction, drop_slits=false))]
#[allow(clippy::too_many_arguments)]
fn curve_shadows(
    py: Python<'_>,
    kernel: &Kernel,
    curves: Vec<Pieces>,
    origin: [f64; 3],
    x_dir: [f64; 3],
    normal: [f64; 3],
    direction: [f64; 3],
    drop_slits: bool,
) -> PyResult<Py<pyo3::types::PyList>> {
    let mut c = empty();
    for pc in &curves {
        push(&mut c, pc)?;
    }
    let r = call!(py, kernel, |k| k.curve_shadows(&c, origin, x_dir, normal, direction, drop_slits))?;
    to_py(py, &r)
}

/// sew_regions(kernel, shapes, tolerance) -> [(OpResult, [input index])] (one sheet per connected region)
#[pyfunction]
fn sew_regions(py: Python<'_>, kernel: &Kernel, shapes_: Vec<PyRef<'_, Shape>>, tolerance: f64) -> PyResult<Vec<(OpResult, Vec<u32>)>> {
    let ss = shapes(&shapes_);
    let r = call!(py, kernel, |k| k.sew_regions(&ss, tolerance))?;
    r.into_iter().map(|(x, ix)| Ok((OpResult::wrap(py, x)?, ix))).collect()
}

/// grid_through(kernel, points, rows, cols) -> OpResult
#[pyfunction]
fn grid_through(py: Python<'_>, kernel: &Kernel, points: Vec<[f64; 3]>, rows: u32, cols: u32) -> PyResult<OpResult> {
    let p: Vec<f64> = points.iter().flat_map(|q| *q).collect();
    call!(py, kernel, |k| k.grid_through(&p, rows, cols)).and_then(|r| OpResult::wrap(py, r))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grid_through, m)?)?;
    m.add_function(wrap_pyfunction!(sew_regions, m)?)?;
    m.add_function(wrap_pyfunction!(contour_curves, m)?)?;
    m.add_function(wrap_pyfunction!(face_turns_through, m)?)?;
    m.add_function(wrap_pyfunction!(curve_shadows, m)?)?;
    m.add_function(wrap_pyfunction!(write_step_tree, m)?)?;
    m.add_function(wrap_pyfunction!(read_step_tree, m)?)?;
    m.add_function(wrap_pyfunction!(tangent_arcs, m)?)?;
    m.add_function(wrap_pyfunction!(tangent_lines, m)?)?;
    m.add_function(wrap_pyfunction!(loft_sections, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_sections, m)?)?;
    m.add_function(wrap_pyfunction!(extrude_face, m)?)?;
    m.add_function(wrap_pyfunction!(extrude_until, m)?)?;
    m.add_function(wrap_pyfunction!(fill_through, m)?)?;
    m.add_function(wrap_pyfunction!(shell, m)?)?;
    m.add_function(wrap_pyfunction!(shell_outward, m)?)?;
    m.add_function(wrap_pyfunction!(offset_solid, m)?)?;
    m.add_function(wrap_pyfunction!(thicken, m)?)?;
    m.add_function(wrap_pyfunction!(draft, m)?)?;
    Ok(())
}
