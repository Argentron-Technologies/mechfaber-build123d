//! Step 6b-curves trait methods for Python (curves with their native parameter and the queries
//! build123d's Edge and Wire ask of them), as module functions taking the `Kernel` first:
//! `_native.curve_nearest(kernel, spans, points, eps)`. Kept apart from lib.rs so the additions
//! of parallel steps merge cleanly.
//!
//! A curve comes back as `(Curve, info)`: `info` a dict of its definition ("type": line, circle,
//! ellipse, hyperbola, parabola, bspline, bezier, offset or helix; the frame "o", "x", "y", "z";
//! "r", "a", "b", "f", "d"; a B-spline's "p", "poles", "weights" (or None), "knots", "mults";
//! an offset's "basis" (a curve), "d", "v"; a helix's "r", "a" (cone angle), "dx", "dy", "t1")
//! and "kind" (build123d's geom_type name), "first", "last", "periodic", "period",
//! "continuity". A span crosses as `(curve, u0, u1, fwd)`; spans come back as
//! `((Curve, info), u0, u1, fwd, start, end)` (the end points as the span runs).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use mfcad_kernel::curves6b::*;
use mfcad_kernel::{ICadKernel, Placement};

use crate::{arr_k, flat, Curve, Kernel, Py2};

type SpanIn<'py> = (PyRef<'py, Curve>, f64, f64, bool);

fn span_in(s: &SpanIn<'_>) -> CurveSpan {
    CurveSpan { curve: s.0.c.clone(), u0: s.1, u1: s.2, fwd: s.3 }
}

fn spans_in(v: &[SpanIn<'_>]) -> Vec<CurveSpan> {
    v.iter().map(span_in).collect()
}

fn tup3(v: &[f64]) -> Vec<(f64, f64, f64)> {
    v.chunks_exact(3).map(|q| (q[0], q[1], q[2])).collect()
}

fn info_dict<'py>(py: Python<'py>, k: &dyn ICadKernel, i: CurveInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match &i.def {
        CurveDef::Line { o, d: dir } => {
            d.set_item("type", "line")?;
            d.set_item("o", (o[0], o[1], o[2]))?;
            d.set_item("d", (dir[0], dir[1], dir[2]))?;
        }
        CurveDef::Circle { o, z, x, r } => {
            d.set_item("type", "circle")?;
            d.set_item("o", (o[0], o[1], o[2]))?;
            d.set_item("z", (z[0], z[1], z[2]))?;
            d.set_item("x", (x[0], x[1], x[2]))?;
            d.set_item("r", *r)?;
        }
        CurveDef::Ellipse { o, z, x, a, b } | CurveDef::Hyperbola { o, z, x, a, b } => {
            d.set_item("type", if matches!(i.def, CurveDef::Ellipse { .. }) { "ellipse" } else { "hyperbola" })?;
            d.set_item("o", (o[0], o[1], o[2]))?;
            d.set_item("z", (z[0], z[1], z[2]))?;
            d.set_item("x", (x[0], x[1], x[2]))?;
            d.set_item("a", *a)?;
            d.set_item("b", *b)?;
        }
        CurveDef::Parabola { o, z, x, f } => {
            d.set_item("type", "parabola")?;
            d.set_item("o", (o[0], o[1], o[2]))?;
            d.set_item("z", (z[0], z[1], z[2]))?;
            d.set_item("x", (x[0], x[1], x[2]))?;
            d.set_item("f", *f)?;
        }
        CurveDef::BSpline { degree, poles, weights, knots, mults, periodic: _, bezier } => {
            d.set_item("type", if *bezier { "bezier" } else { "bspline" })?;
            d.set_item("p", *degree)?;
            d.set_item("poles", tup3(poles))?;
            d.set_item("weights", if weights.is_empty() { None } else { Some(weights.clone()) })?;
            d.set_item("knots", knots.clone())?;
            d.set_item("mults", mults.clone())?;
        }
        CurveDef::Offset { basis, d: dist, v } => {
            d.set_item("type", "offset")?;
            let bi = k.curve_info(basis).py(py, k.id())?;
            d.set_item("basis", (Curve { c: basis.clone() }, info_dict(py, k, bi)?))?;
            d.set_item("d", *dist)?;
            d.set_item("v", (v[0], v[1], v[2]))?;
        }
        CurveDef::Helix { o, x, y, z, r, angle, dx, dy, t1 } => {
            d.set_item("type", "helix")?;
            d.set_item("o", (o[0], o[1], o[2]))?;
            d.set_item("x", (x[0], x[1], x[2]))?;
            d.set_item("y", (y[0], y[1], y[2]))?;
            d.set_item("z", (z[0], z[1], z[2]))?;
            d.set_item("r", *r)?;
            d.set_item("a", *angle)?;
            d.set_item("dx", *dx)?;
            d.set_item("dy", *dy)?;
            d.set_item("t1", *t1)?;
        }
    }
    if !d.contains("y")? && i.y != [0.0; 3] {
        d.set_item("y", (i.y[0], i.y[1], i.y[2]))?;
    }
    d.set_item("first", i.first)?;
    d.set_item("last", i.last)?;
    d.set_item("periodic", i.periodic)?;
    d.set_item("period", i.period)?;
    d.set_item("continuity", i.continuity)?;
    Ok(d)
}

fn curve_out<'py>(py: Python<'py>, k: &dyn ICadKernel, c: mfcad_kernel::Curve) -> PyResult<Bound<'py, PyTuple>> {
    let i = k.curve_info(&c).py(py, k.id())?;
    PyTuple::new(py, [Curve { c }.into_pyobject(py)?.into_any(), info_dict(py, k, i)?.into_any()])
}

/// ((curve, info), u0, u1, fwd, start, end): the span and its end points as it runs.
fn span_out<'py>(py: Python<'py>, k: &dyn ICadKernel, s: CurveSpan) -> PyResult<Bound<'py, PyTuple>> {
    let (a, b) = if s.fwd { (s.u0, s.u1) } else { (s.u1, s.u0) };
    let e = k.curve_derivs(&s.curve, &[a, b], 0).py(py, k.id())?;
    PyTuple::new(py, [curve_out(py, k, s.curve)?.into_any(), s.u0.into_pyobject(py)?.into_any(), s.u1.into_pyobject(py)?.into_any(),
        pyo3::types::PyBool::new(py, s.fwd).to_owned().into_any(), (e[0], e[1], e[2]).into_pyobject(py)?.into_any(),
        (e[3], e[4], e[5]).into_pyobject(py)?.into_any()])
}

fn v3(d: &Bound<'_, PyDict>, key: &str) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("curve definition: no {key:?}")))?.extract()?;
    Ok([v[0], v[1], *v.get(2).unwrap_or(&0.0)])
}

fn num(d: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("curve definition: no {key:?}")))?.extract()
}

fn def_in(py: Python<'_>, d: &Bound<'_, PyDict>) -> PyResult<CurveDef> {
    let t: String = d.get_item("type")?.ok_or_else(|| PyValueError::new_err("curve definition: no \"type\""))?.extract()?;
    Ok(match t.as_str() {
        "line" => CurveDef::Line { o: v3(d, "o")?, d: v3(d, "d")? },
        "circle" => CurveDef::Circle { o: v3(d, "o")?, z: v3(d, "z")?, x: v3(d, "x")?, r: num(d, "r")? },
        "ellipse" => CurveDef::Ellipse { o: v3(d, "o")?, z: v3(d, "z")?, x: v3(d, "x")?, a: num(d, "a")?, b: num(d, "b")? },
        "hyperbola" => CurveDef::Hyperbola { o: v3(d, "o")?, z: v3(d, "z")?, x: v3(d, "x")?, a: num(d, "a")?, b: num(d, "b")? },
        "parabola" => CurveDef::Parabola { o: v3(d, "o")?, z: v3(d, "z")?, x: v3(d, "x")?, f: num(d, "f")? },
        "bspline" | "bezier" => {
            let poles = flat(py, &d.get_item("poles")?.ok_or_else(|| PyValueError::new_err("B-spline: no poles"))?)?;
            let weights = match d.get_item("weights")? {
                Some(w) if !w.is_none() => flat(py, &w)?,
                _ => Vec::new(),
            };
            let bezier = t == "bezier";
            let (knots, mults, degree, periodic) = if bezier {
                (vec![], vec![], 0, false)
            } else {
                (
                    d.get_item("knots")?.map(|x| x.extract()).transpose()?.unwrap_or_default(),
                    d.get_item("mults")?.map(|x| x.extract()).transpose()?.unwrap_or_default(),
                    d.get_item("p")?.map(|x| x.extract()).transpose()?.unwrap_or(3u32),
                    d.get_item("periodic")?.map(|x| x.extract()).transpose()?.unwrap_or(false),
                )
            };
            CurveDef::BSpline { degree, poles, weights, knots, mults, periodic, bezier }
        }
        "offset" => {
            let b = d.get_item("basis")?.ok_or_else(|| PyValueError::new_err("offset: no basis"))?;
            let basis: PyRef<'_, Curve> = b.extract()?;
            CurveDef::Offset { basis: basis.c.clone(), d: num(d, "d")?, v: v3(d, "v")? }
        }
        "helix" => CurveDef::Helix {
            o: v3(d, "o")?, x: v3(d, "x")?, y: v3(d, "y")?, z: v3(d, "z")?,
            r: num(d, "r")?, angle: num(d, "a")?, dx: num(d, "dx")?, dy: num(d, "dy")?, t1: num(d, "t1")?,
        },
        _ => return Err(PyValueError::new_err(format!("curve type {t:?}"))),
    })
}

fn def_out<'py>(py: Python<'py>, d: CurveDef) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    match d {
        CurveDef::Line { o: p, d: v } => {
            o.set_item("type", "line")?;
            o.set_item("o", (p[0], p[1], p[2]))?;
            o.set_item("d", (v[0], v[1], v[2]))?;
        }
        CurveDef::Circle { o: c, z, x, r } => {
            o.set_item("type", "circle")?;
            o.set_item("o", (c[0], c[1], c[2]))?;
            o.set_item("z", (z[0], z[1], z[2]))?;
            o.set_item("x", (x[0], x[1], x[2]))?;
            o.set_item("r", r)?;
        }
        _ => return Err(PyValueError::new_err("curve_fit gives lines and circles only")),
    }
    Ok(o)
}

#[pyfunction]
fn curve_make<'py>(py: Python<'py>, kernel: &Kernel, def: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyTuple>> {
    let d = def_in(py, def)?;
    let c = kernel.k.curve_make(&d).py(py, kernel.k.id())?;
    curve_out(py, kernel.k.as_ref(), c)
}

/// curve_make_many(kernel, [definition]) -> [(Curve, info)]: curve_make for many curves in one crossing (step 6c-core)
#[pyfunction]
fn curve_make_many<'py>(py: Python<'py>, kernel: &Kernel, defs: Vec<Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for d in defs {
        let d = def_in(py, &d)?;
        let c = kernel.k.curve_make(&d).py(py, kernel.k.id())?;
        out.append(curve_out(py, kernel.k.as_ref(), c)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn curve_info<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve) -> PyResult<Bound<'py, PyDict>> {
    let i = kernel.k.curve_info(&curve.c).py(py, kernel.k.id())?;
    info_dict(py, kernel.k.as_ref(), i)
}

/// params (n,) -> array (n, order + 1, 3): the point and derivatives.
#[pyfunction]
fn curve_derivs<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, params: &Bound<'py, PyAny>, order: u32) -> PyResult<Bound<'py, PyAny>> {
    let (k, c, t) = (kernel.k.clone(), curve.c.clone(), flat(py, params)?);
    let n = t.len();
    let v = py.allow_threads(|| k.curve_derivs(&c, &t, order)).py(py, kernel.k.id())?;
    arr_k(py, v, 3)?.call_method1("reshape", (n, order as usize + 1, 3))
}

#[pyfunction]
fn curve_reverse<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, params: Vec<f64>) -> PyResult<(Bound<'py, PyTuple>, Vec<f64>)> {
    let (c, p) = kernel.k.curve_reverse(&curve.c, &params).py(py, kernel.k.id())?;
    Ok((curve_out(py, kernel.k.as_ref(), c)?, p))
}

/// m: 16 numbers (4x4 row-major, column vectors) or a 3x4 / 4x4 nested list.
#[pyfunction]
fn curve_transform<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, m: &Bound<'py, PyAny>, u0: f64, u1: f64)
    -> PyResult<(Bound<'py, PyTuple>, f64, f64)> {
    let mut v = flat(py, m)?;
    if v.len() == 12 {
        v.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
    }
    if v.len() != 16 {
        return Err(PyValueError::new_err("curve_transform: a 3x4 or 4x4 matrix"));
    }
    let mut a = [0.0; 16];
    a.copy_from_slice(&v);
    let (c, r) = kernel.k.curve_transform(&curve.c, &Placement::from_rows(a), [u0, u1]).py(py, kernel.k.id())?;
    Ok((curve_out(py, kernel.k.as_ref(), c)?, r[0], r[1]))
}

/// how: "bspline", "segment", "unperiodic", "elevate" (arg = degree), "approximate" (arg = tolerance).
#[pyfunction]
#[pyo3(signature = (kernel, curve, u0, u1, how, arg=0.0))]
fn curve_convert<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, u0: f64, u1: f64, how: &str, arg: f64) -> PyResult<Bound<'py, PyTuple>> {
    let h = match how {
        "bspline" => CurveConversion::BSpline,
        "segment" => CurveConversion::Segment,
        "unperiodic" => CurveConversion::Unperiodic,
        "elevate" => CurveConversion::Elevate(arg as u32),
        "approximate" => CurveConversion::Approximate(arg),
        _ => return Err(PyValueError::new_err(format!("curve_convert: {how:?}"))),
    };
    let (k, c) = (kernel.k.clone(), curve.c.clone());
    let r = py.allow_threads(|| k.curve_convert(&c, u0, u1, h)).py(py, kernel.k.id())?;
    curve_out(py, kernel.k.as_ref(), r)
}

#[pyfunction]
fn curve_join<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>) -> PyResult<Bound<'py, PyTuple>> {
    let c = kernel.k.curve_join(&spans_in(&spans)).py(py, kernel.k.id())?;
    curve_out(py, kernel.k.as_ref(), c)
}

/// [[(kind, [numbers...]), ...] per span]
#[pyfunction]
fn curve_pieces<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>) -> PyResult<Bound<'py, PyList>> {
    let p = kernel.k.curve_pieces(&spans_in(&spans)).py(py, kernel.k.id())?;
    crate::step3b_piece_lists(py, &p)
}

#[pyfunction]
#[pyo3(signature = (kernel, edges, fwd, body_order=false))]
fn curve_spans_from_pieces<'py>(py: Python<'py>, kernel: &Kernel, edges: Vec<Vec<(String, Vec<f64>)>>, fwd: Vec<bool>, body_order: bool) -> PyResult<Bound<'py, PyList>> {
    let p = crate::step3b_pieces(&edges)?;
    let s = kernel.k.curve_spans_from_pieces(&p, &fwd, body_order).py(py, kernel.k.id())?;
    let out = PyList::empty(py);
    for x in s {
        out.append(span_out(py, kernel.k.as_ref(), x)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn curve_lengths(py: Python<'_>, kernel: &Kernel, curve: &Curve, from: f64, to: Vec<f64>) -> PyResult<Vec<f64>> {
    kernel.k.curve_lengths(&curve.c, from, &to).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_params_at_lengths(py: Python<'_>, kernel: &Kernel, curve: &Curve, u0: f64, u1: f64, lengths: Vec<f64>) -> PyResult<Vec<f64>> {
    kernel.k.curve_params_at_lengths(&curve.c, u0, u1, &lengths).py(py, kernel.k.id())
}

#[pyfunction]
fn span_lengths<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>) -> PyResult<Vec<f64>> {
    kernel.k.span_lengths(&spans_in(&spans)).py(py, kernel.k.id())
}

/// -> [(u, (x, y, z))] at arc-length fractions of the span (build123d's position_at)
#[pyfunction]
fn span_points_at_fractions<'py>(py: Python<'py>, kernel: &Kernel, span: SpanIn<'py>, fractions: Vec<f64>) -> PyResult<Vec<(f64, (f64, f64, f64))>> {
    let s = span_in(&span);
    let u = kernel.k.span_params_at_fractions(&s, &fractions).py(py, kernel.k.id())?;
    let p = kernel.k.curve_derivs(&s.curve, &u, 0).py(py, kernel.k.id())?;
    Ok(u.into_iter().zip(tup3(&p)).collect())
}

#[pyfunction]
fn span_params_at_fractions<'py>(py: Python<'py>, kernel: &Kernel, span: SpanIn<'py>, fractions: Vec<f64>) -> PyResult<Vec<f64>> {
    kernel.k.span_params_at_fractions(&span_in(&span), &fractions).py(py, kernel.k.id())
}

/// points (n, 3) -> [(span, u, distance)]
#[pyfunction]
#[pyo3(signature = (kernel, spans, points, eps=0.0))]
fn curve_nearest<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, points: &Bound<'py, PyAny>, eps: f64) -> PyResult<Vec<(u32, f64, f64)>> {
    let (s, p, k) = (spans_in(&spans), flat(py, points)?, kernel.k.clone());
    let r = py.allow_threads(|| k.curve_nearest(&s, &p, eps)).py(py, kernel.k.id())?;
    Ok(r.into_iter().map(|n| (n.span, n.u, n.distance)).collect())
}

#[pyfunction]
fn curve_project_from<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, lo: f64, hi: f64, points: &Bound<'py, PyAny>, starts: Vec<f64>) -> PyResult<Vec<f64>> {
    let p = flat(py, points)?;
    kernel.k.curve_project_from(&curve.c, lo, hi, &p, &starts).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_param_of<'py>(py: Python<'py>, kernel: &Kernel, curve: &Curve, points: &Bound<'py, PyAny>) -> PyResult<Vec<f64>> {
    let p = flat(py, points)?;
    kernel.k.curve_param_of(&curve.c, &p).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_deflection<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, deflection: f64, quasi: bool) -> PyResult<Vec<(u32, f64)>> {
    let (s, k) = (spans_in(&spans), kernel.k.clone());
    py.allow_threads(|| k.curve_deflection(&s, deflection, quasi)).py(py, kernel.k.id())
}

/// -> array (n, 3, 3): point, unit tangent, normal per parameter. kind: "frenet" or "corrected".
#[pyfunction]
fn curve_frames<'py>(py: Python<'py>, kernel: &Kernel, span: SpanIn<'py>, params: Vec<f64>, kind: &str) -> PyResult<Bound<'py, PyAny>> {
    let fk = match kind {
        "frenet" => FrameKind::Frenet,
        "corrected" => FrameKind::Corrected,
        _ => return Err(PyValueError::new_err("curve_frames: \"frenet\" or \"corrected\"")),
    };
    let n = params.len();
    let v = kernel.k.curve_frames(&span_in(&span), &params, fk).py(py, kernel.k.id())?;
    arr_k(py, v, 3)?.call_method1("reshape", (n, 3, 3))
}

#[pyfunction]
fn wire_frame<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, param: f64) -> PyResult<[[f64; 3]; 3]> {
    kernel.k.wire_frame(&spans_in(&spans), param).py(py, kernel.k.id())
}

#[pyfunction]
#[pyo3(signature = (kernel, a, b, tolerance, same=false))]
fn curve_intersections<'py>(py: Python<'py>, kernel: &Kernel, a: SpanIn<'py>, b: SpanIn<'py>, tolerance: f64, same: bool)
    -> PyResult<Vec<(f64, f64, (f64, f64, f64))>> {
    let (x, y, k) = (span_in(&a), span_in(&b), kernel.k.clone());
    let r = py.allow_threads(|| k.curve_intersections(&x, &y, tolerance, same)).py(py, kernel.k.id())?;
    Ok(r.into_iter().map(|m| (m.u, m.v, (m.point[0], m.point[1], m.point[2]))).collect())
}

#[pyfunction]
fn line_circle_params(py: Python<'_>, kernel: &Kernel, o: [f64; 3], d: [f64; 3], centre: [f64; 3], radius: f64) -> PyResult<Vec<f64>> {
    kernel.k.line_circle_params(o, d, centre, radius).py(py, kernel.k.id())
}

/// -> [(span or -1, point)]
#[pyfunction]
fn curve_plane_section<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, origin: [f64; 3], normal: [f64; 3], tolerance: f64)
    -> PyResult<Vec<(i32, (f64, f64, f64))>> {
    let r = kernel.k.curve_plane_section(&spans_in(&spans), origin, normal, tolerance).py(py, kernel.k.id())?;
    Ok(r.into_iter().map(|s| (s.span, (s.point[0], s.point[1], s.point[2]))).collect())
}

/// -> ([(span of a, lo, hi)], [points])
#[pyfunction]
fn curve_common<'py>(py: Python<'py>, kernel: &Kernel, a: Vec<SpanIn<'py>>, b: Vec<SpanIn<'py>>, tolerance: f64)
    -> PyResult<(Vec<(u32, f64, f64)>, Vec<(f64, f64, f64)>)> {
    let (x, y, k) = (spans_in(&a), spans_in(&b), kernel.k.clone());
    let r = py.allow_threads(|| k.curve_common(&x, &y, tolerance)).py(py, kernel.k.id())?;
    Ok((r.overlaps, tup3(&r.points)))
}

#[pyfunction]
fn curve_distance<'py>(py: Python<'py>, kernel: &Kernel, a: Vec<SpanIn<'py>>, b: Vec<SpanIn<'py>>) -> PyResult<(f64, [f64; 3], [f64; 3])> {
    let (x, y, k) = (spans_in(&a), spans_in(&b), kernel.k.clone());
    py.allow_threads(|| k.curve_distance(&x, &y)).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_centroid<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>) -> PyResult<Option<[f64; 3]>> {
    kernel.k.curve_centroid(&spans_in(&spans)).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_analytic<'py>(py: Python<'py>, kernel: &Kernel, span: SpanIn<'py>, tolerance: f64) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let (s, k) = (span_in(&span), kernel.k.clone());
    let r = py.allow_threads(|| k.curve_analytic(&s, tolerance)).py(py, kernel.k.id())?;
    r.map(|x| span_out(py, kernel.k.as_ref(), x)).transpose()
}

#[pyfunction]
#[pyo3(signature = (kernel, inner, outer, tolerance, deflection=None))]
fn curve_is_subset<'py>(py: Python<'py>, kernel: &Kernel, inner: SpanIn<'py>, outer: SpanIn<'py>, tolerance: f64, deflection: Option<f64>) -> PyResult<bool> {
    let (a, b, k) = (span_in(&inner), span_in(&outer), kernel.k.clone());
    py.allow_threads(|| k.curve_is_subset(&a, &b, tolerance, deflection)).py(py, kernel.k.id())
}

#[pyfunction]
#[pyo3(signature = (kernel, a, b, tolerance, deflection=None))]
fn curve_merge<'py>(py: Python<'py>, kernel: &Kernel, a: SpanIn<'py>, b: SpanIn<'py>, tolerance: f64, deflection: Option<f64>)
    -> PyResult<(u8, Option<Bound<'py, PyTuple>>)> {
    let (x, y, k) = (span_in(&a), span_in(&b), kernel.k.clone());
    let (code, s) = py.allow_threads(|| k.curve_merge(&x, &y, tolerance, deflection)).py(py, kernel.k.id())?;
    Ok((code, s.map(|x| span_out(py, kernel.k.as_ref(), x)).transpose()?))
}

#[pyfunction]
fn curve_drop_subsets<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, refs: Option<Vec<SpanIn<'py>>>, tolerance: f64) -> PyResult<Vec<u32>> {
    let (s, r, k) = (spans_in(&spans), refs.map(|r| spans_in(&r)), kernel.k.clone());
    py.allow_threads(|| k.curve_drop_subsets(&s, r.as_deref(), tolerance)).py(py, kernel.k.id())
}

#[pyfunction]
fn curve_merge_all<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, tolerance: f64) -> PyResult<Bound<'py, PyList>> {
    let (s, k) = (spans_in(&spans), kernel.k.clone());
    let r = py.allow_threads(|| k.curve_merge_all(&s, tolerance)).py(py, kernel.k.id())?;
    let out = PyList::empty(py);
    for x in r {
        out.append(span_out(py, kernel.k.as_ref(), x)?)?;
    }
    Ok(out)
}

/// mode 0 group, 1 connect, 2 sequence then connect -> ([[(span, flipped)]], branched)
#[pyfunction]
fn curve_chains<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, tolerance: f64, mode: u8) -> PyResult<(Vec<Vec<(u32, bool)>>, bool)> {
    kernel.k.curve_chains(&spans_in(&spans), tolerance, mode).py(py, kernel.k.id())
}

/// -> [(x, y, z)] the distinct end points in order
#[pyfunction]
fn curve_vertices<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, tolerance: f64) -> PyResult<Vec<(f64, f64, f64)>> {
    Ok(tup3(&kernel.k.curve_vertices(&spans_in(&spans), tolerance).py(py, kernel.k.id())?))
}

#[pyfunction]
fn curve_normal<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>) -> PyResult<[f64; 3]> {
    kernel.k.curve_normal(&spans_in(&spans)).py(py, kernel.k.id())
}

#[pyfunction]
fn convex_hull_2d<'py>(py: Python<'py>, kernel: &Kernel, points: &Bound<'py, PyAny>) -> PyResult<Vec<[u32; 2]>> {
    let p = flat(py, points)?;
    kernel.k.convex_hull_2d(&p).py(py, kernel.k.id())
}

/// kind "line" or "circle" -> definition dict or None
#[pyfunction]
fn curve_fit<'py>(py: Python<'py>, kernel: &Kernel, points: &Bound<'py, PyAny>, tolerance: f64, kind: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    let fk = match kind {
        "line" => FitKind::Line,
        "circle" => FitKind::Circle,
        "tangent_arc" => FitKind::TangentArc,
        "three_point_arc" => FitKind::ThreePointArc,
        _ => return Err(PyValueError::new_err("curve_fit: line, circle, tangent_arc or three_point_arc")),
    };
    let p = flat(py, points)?;
    let r = kernel.k.curve_fit(&p, tolerance, fk).py(py, kernel.k.id())?;
    r.map(|d| def_out(py, d)).transpose()
}

/// clip_curve of spans -> ([(span, lo, hi)], points (n, 3)); targets as
/// `Kernel.clip_curve`'s.
#[pyfunction]
#[pyo3(signature = (kernel, spans, targets, keep="inside", meetings=false, touch_solid=false, tolerance=1e-6))]
#[allow(clippy::too_many_arguments)]
fn curve_clip<'py>(py: Python<'py>, kernel: &Kernel, spans: Vec<SpanIn<'py>>, targets: &Bound<'py, PyList>, keep: &str, meetings: bool, touch_solid: bool,
    tolerance: f64) -> PyResult<(Vec<(u32, f64, f64)>, Vec<(f64, f64, f64)>)> {
    let mut ts = Vec::new();
    for t in targets.iter() {
        ts.push(crate::step3b_target(py, &t)?);
    }
    let keep = match keep {
        "inside" => mfcad_kernel::ClipKeep::Inside,
        "outside" => mfcad_kernel::ClipKeep::Outside,
        _ => return Err(PyValueError::new_err("keep: \"inside\" or \"outside\"")),
    };
    let o = mfcad_kernel::ClipOptions { keep, meetings, touch_solid, tolerance };
    let (s, k) = (spans_in(&spans), kernel.k.clone());
    let r = py.allow_threads(|| k.curve_clip(&s, &ts, &o)).py(py, kernel.k.id())?;
    Ok((r.ranges, tup3(&r.points)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(curve_make, m)?)?;
    m.add_function(wrap_pyfunction!(curve_make_many, m)?)?;
    m.add_function(wrap_pyfunction!(curve_info, m)?)?;
    m.add_function(wrap_pyfunction!(curve_derivs, m)?)?;
    m.add_function(wrap_pyfunction!(curve_reverse, m)?)?;
    m.add_function(wrap_pyfunction!(curve_transform, m)?)?;
    m.add_function(wrap_pyfunction!(curve_convert, m)?)?;
    m.add_function(wrap_pyfunction!(curve_join, m)?)?;
    m.add_function(wrap_pyfunction!(curve_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(curve_spans_from_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(curve_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(curve_params_at_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(span_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(span_params_at_fractions, m)?)?;
    m.add_function(wrap_pyfunction!(span_points_at_fractions, m)?)?;
    m.add_function(wrap_pyfunction!(curve_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(curve_project_from, m)?)?;
    m.add_function(wrap_pyfunction!(curve_param_of, m)?)?;
    m.add_function(wrap_pyfunction!(curve_deflection, m)?)?;
    m.add_function(wrap_pyfunction!(curve_frames, m)?)?;
    m.add_function(wrap_pyfunction!(wire_frame, m)?)?;
    m.add_function(wrap_pyfunction!(curve_intersections, m)?)?;
    m.add_function(wrap_pyfunction!(line_circle_params, m)?)?;
    m.add_function(wrap_pyfunction!(curve_plane_section, m)?)?;
    m.add_function(wrap_pyfunction!(curve_common, m)?)?;
    m.add_function(wrap_pyfunction!(curve_distance, m)?)?;
    m.add_function(wrap_pyfunction!(curve_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(curve_analytic, m)?)?;
    m.add_function(wrap_pyfunction!(curve_is_subset, m)?)?;
    m.add_function(wrap_pyfunction!(curve_merge, m)?)?;
    m.add_function(wrap_pyfunction!(curve_drop_subsets, m)?)?;
    m.add_function(wrap_pyfunction!(curve_merge_all, m)?)?;
    m.add_function(wrap_pyfunction!(curve_chains, m)?)?;
    m.add_function(wrap_pyfunction!(curve_vertices, m)?)?;
    m.add_function(wrap_pyfunction!(curve_normal, m)?)?;
    m.add_function(wrap_pyfunction!(convex_hull_2d, m)?)?;
    m.add_function(wrap_pyfunction!(curve_fit, m)?)?;
    m.add_function(wrap_pyfunction!(curve_clip, m)?)?;
    Ok(())
}
