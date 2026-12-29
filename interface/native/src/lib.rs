//! ICadKernel for Python: what every kernel adapter's module holds, whichever kernel it registers. Python code
//! reaches the module of the adapter in use as `mechfaber_cad_kernel._native`.
//!
//! - `available()`, `select(id)` -> `Kernel` (the registry's shared instance).
//! - `Shape`, `SubShape`, `Curve`, `Surface`, `OpResult`: handles over the trait's handles; no
//!   data crosses until asked. `Shape.moved` / `located` never call the kernel.
//! - Bulk results (columns, adjacency, eval, mesh) are numpy arrays that take over the Rust
//!   `Vec`s (no copy, no Python lists); "3n" columns come as shape (n, 3).
//! - Errors are `mechfaber_cad_kernel.errors.KernelError(code, message, kernel_code=,
//!   kernel_id=, remedy=)` with the neutral code.
//! - Kernel calls release the GIL; handles may be used from any thread.

use std::sync::Arc;

// step 4: the remaining geometry (module functions taking the Kernel first)
mod step4;
mod step6b_faces;
mod step6c_geom;
mod step6d_api;
mod step6r;
// step 6c-core
mod step6c_core;
// step 6b-curves: curves with their native parameter (module functions taking the Kernel first)
mod step6b_curves;
mod uv;
// parity group fork
mod fork;
mod misc;

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use mfcad_kernel::{
    BoolOp, CheckLevel, Csr, ICadKernel, KResult, KernelError, Lineage, OpResult as KOpResult, Placement, Shape as KShape,
    SubKind, SubShape as KSubShape, TessOptions,
};

// ============================================================================ helpers

fn raise(py: Python<'_>, e: KernelError, kernel_id: &str) -> PyErr {
    let built = (|| -> PyResult<PyErr> {
        let errors = py.import("mechfaber_cad_kernel.errors")?;
        let cls = errors.getattr("KernelError")?;
        let kw = PyDict::new(py);
        kw.set_item("kernel_code", &e.kernel_code)?;
        kw.set_item("kernel_id", kernel_id)?;
        kw.set_item("remedy", e.remedy.clone())?;
        let inst = cls.call((e.code.as_str(), &e.message), Some(&kw))?;
        Ok(PyErr::from_value(inst))
    })();
    built.unwrap_or_else(|_| PyRuntimeError::new_err(format!("{} ({})", e.message, e.code.as_str())))
}

trait Py2<T> {
    fn py(self, py: Python<'_>, kernel_id: &str) -> PyResult<T>;
}

impl<T> Py2<T> for KResult<T> {
    fn py(self, py: Python<'_>, kernel_id: &str) -> PyResult<T> {
        self.map_err(|e| raise(py, e, kernel_id))
    }
}

/// Any array-like (list, tuple, numpy array of any shape) as a flat f64 vector.
fn flat(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let np = py.import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (obj, "float64"))?.call_method1("reshape", (-1,))?;
    let a: PyReadonlyArray1<f64> = a.extract()?;
    Ok(a.as_slice()?.to_vec())
}

fn placement_of(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<Placement> {
    match obj {
        None => Ok(Placement::IDENTITY),
        Some(o) if o.is_none() => Ok(Placement::IDENTITY),
        Some(o) => {
            let v = flat(py, o)?;
            let m: [f64; 16] = v
                .try_into()
                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a placement is 16 numbers (4x4, row-major)"))?;
            Ok(Placement { m })
        }
    }
}

fn v3(py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let v = flat(py, o)?;
    v.try_into().map_err(|_| pyo3::exceptions::PyValueError::new_err("a point or vector is 3 numbers"))
}

fn arr<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyAny> {
    v.into_pyarray(py).into_any()
}

fn arr3<'py>(py: Python<'py>, v: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
    let n = v.len() / 3;
    Ok(v.into_pyarray(py).reshape([n, 3])?.into_any())
}

fn arr_k<'py>(py: Python<'py>, v: Vec<f64>, k: usize) -> PyResult<Bound<'py, PyAny>> {
    let n = v.len() / k;
    Ok(v.into_pyarray(py).reshape([n, k])?.into_any())
}

fn kernel_for(py: Python<'_>, id: &str) -> PyResult<Arc<dyn ICadKernel>> {
    mfcad_kernel::registry::shared(id).py(py, id)
}

fn csr<'py>(py: Python<'py>, c: Csr) -> PyResult<Bound<'py, PyAny>> {
    let d = PyDict::new(py);
    d.set_item("offsets", arr(py, c.offsets))?;
    d.set_item("items", arr(py, c.items))?;
    if !c.orient.is_empty() {
        d.set_item("orient", arr(py, c.orient))?;
    }
    Ok(d.into_any())
}

fn sub_kind(s: &str) -> PyResult<SubKind> {
    SubKind::parse(s).ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("unknown sub-shape kind {s:?}")))
}

fn lineage_dict<'py>(py: Python<'py>, l: &Lineage) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tracked", l.tracked)?;
    let refs = |v: &[(mfcad_kernel::SubRef, Vec<u32>)]| -> Vec<((u32, &'static str, u32), Vec<u32>)> {
        v.iter().map(|(r, x)| ((r.operand, r.kind.name(), r.index), x.clone())).collect()
    };
    d.set_item("modified", refs(&l.modified))?;
    let gen: Vec<((u32, &'static str, u32), &'static str, Vec<u32>)> =
        l.generated.iter().map(|(r, k, x)| ((r.operand, r.kind.name(), r.index), k.name(), x.clone())).collect();
    d.set_item("generated", gen)?;
    d.set_item("deleted", l.deleted.iter().map(|r| (r.operand, r.kind.name(), r.index)).collect::<Vec<_>>())?;
    d.set_item("fresh", l.fresh.iter().map(|(k, i)| (k.name(), *i)).collect::<Vec<_>>())?;
    Ok(d)
}

// ============================================================================ classes

#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
#[derive(Clone)]
pub struct Kernel {
    k: Arc<dyn ICadKernel>,
}

/// A number of its own for each value made (a clone too), never given out again: an object's `id()`
/// passes to another object once it is gone.
struct Serial(u64);

impl Default for Serial {
    fn default() -> Serial {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Serial(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

impl Clone for Serial {
    fn clone(&self) -> Serial {
        Serial::default()
    }
}

#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
#[derive(Clone)]
pub struct Shape {
    n: Serial,
    s: KShape,
}

#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
#[derive(Clone)]
pub struct SubShape {
    s: KSubShape,
}

#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
#[derive(Clone)]
pub struct Curve {
    c: mfcad_kernel::Curve,
}

#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
#[derive(Clone)]
pub struct Surface {
    s: mfcad_kernel::Surface,
}

/// An operation's result: `shape`, and `lineage` (a dict, computed by the kernel when first read:
/// tracked, modified [((operand, kind, index), [result index])], generated [((operand, kind, index),
/// result kind, [result index])], deleted [(operand, kind, index)], fresh [(kind, index)]).
#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
pub struct OpResult {
    #[pyo3(get)]
    shape: Py<Shape>,
    r: KOpResult,
}

impl OpResult {
    fn wrap(py: Python<'_>, r: KOpResult) -> PyResult<OpResult> {
        Ok(OpResult { shape: Py::new(py, Shape { n: Default::default(), s: r.shape.clone() })?, r })
    }
}

#[pymethods]
impl OpResult {
    #[getter]
    fn lineage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.r.clone();
        let l: Lineage = py.allow_threads(|| r.lineage().clone());
        lineage_dict(py, &l)
    }
    /// Whether the lineage has been computed yet.
    #[getter]
    fn lineage_ready(&self) -> bool {
        self.r.lineage_ready()
    }
    /// This result followed by `next` (an operation on this result's shape as operand 0): next's
    /// shape with the lineage from this operation's operands to it.
    fn then(&self, py: Python<'_>, next: &OpResult) -> PyResult<OpResult> {
        OpResult::wrap(py, self.r.then(&next.r))
    }
}

fn result_or_shape<'py>(py: Python<'py>, r: KOpResult, lineage: bool) -> PyResult<Bound<'py, PyAny>> {
    if lineage {
        Ok(Bound::new(py, OpResult::wrap(py, r)?)?.into_any())
    } else {
        Ok(Bound::new(py, Shape { n: Default::default(), s: r.shape })?.into_any())
    }
}

fn op_name(op: &str) -> PyResult<BoolOp> {
    match op {
        "fuse" | "union" => Ok(BoolOp::Fuse),
        "cut" | "difference" => Ok(BoolOp::Cut),
        "common" | "intersect" => Ok(BoolOp::Common),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("boolean op {op:?}: fuse, cut or common"))),
    }
}

fn shapes(v: &[PyRef<'_, Shape>]) -> Vec<KShape> {
    v.iter().map(|s| s.s.clone()).collect()
}

fn wires(v: Vec<Vec<PyRef<'_, Curve>>>) -> Vec<Vec<mfcad_kernel::Curve>> {
    v.into_iter().map(|w| w.into_iter().map(|c| c.c.clone()).collect()).collect()
}

#[pymethods]
impl Kernel {
    #[getter]
    fn id(&self) -> &'static str {
        self.k.id()
    }
    #[getter]
    fn version(&self) -> String {
        self.k.version()
    }
    #[getter]
    fn capabilities(&self) -> Vec<&'static str> {
        self.k.capabilities().names()
    }
    #[getter]
    fn resolution(&self) -> f64 {
        self.k.resolution()
    }
    fn __repr__(&self) -> String {
        format!("<mechfaber_cad_kernel._native.Kernel {}: {}>", self.k.id(), self.k.version())
    }

    #[pyo3(signature = (size, placement=None))]
    fn r#box(&self, py: Python<'_>, size: &Bound<'_, PyAny>, placement: Option<&Bound<'_, PyAny>>) -> PyResult<Shape> {
        let (s, p) = (v3(py, size)?, placement_of(py, placement)?);
        let k = self.k.clone();
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.make_box(s, &p)).py(py, self.k.id())?.shape })
    }
    #[pyo3(signature = (radius, height, placement=None))]
    fn cylinder(&self, py: Python<'_>, radius: f64, height: f64, placement: Option<&Bound<'_, PyAny>>) -> PyResult<Shape> {
        let p = placement_of(py, placement)?;
        Ok(Shape { n: Default::default(), s: self.k.make_cylinder(radius, height, &p).py(py, self.k.id())?.shape })
    }
    #[pyo3(signature = (r1, r2, height, placement=None))]
    fn cone(&self, py: Python<'_>, r1: f64, r2: f64, height: f64, placement: Option<&Bound<'_, PyAny>>) -> PyResult<Shape> {
        let p = placement_of(py, placement)?;
        Ok(Shape { n: Default::default(), s: self.k.make_cone(r1, r2, height, &p).py(py, self.k.id())?.shape })
    }
    #[pyo3(signature = (radius, placement=None))]
    fn sphere(&self, py: Python<'_>, radius: f64, placement: Option<&Bound<'_, PyAny>>) -> PyResult<Shape> {
        let p = placement_of(py, placement)?;
        Ok(Shape { n: Default::default(), s: self.k.make_sphere(radius, &p).py(py, self.k.id())?.shape })
    }
    #[pyo3(signature = (major, minor, placement=None))]
    fn torus(&self, py: Python<'_>, major: f64, minor: f64, placement: Option<&Bound<'_, PyAny>>) -> PyResult<Shape> {
        let p = placement_of(py, placement)?;
        Ok(Shape { n: Default::default(), s: self.k.make_torus(major, minor, &p).py(py, self.k.id())?.shape })
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (dx, dy, dz, xmin, zmin, xmax, zmax, placement=None))]
    fn wedge(
        &self,
        py: Python<'_>,
        dx: f64,
        dy: f64,
        dz: f64,
        xmin: f64,
        zmin: f64,
        xmax: f64,
        zmax: f64,
        placement: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Shape> {
        let p = placement_of(py, placement)?;
        Ok(Shape { n: Default::default(), s: self.k.make_wedge(dx, dy, dz, xmin, zmin, xmax, zmax, &p).py(py, self.k.id())?.shape })
    }
    fn transform(&self, py: Python<'_>, shape: &Shape, m: &Bound<'_, PyAny>) -> PyResult<Shape> {
        let p = placement_of(py, Some(m))?;
        let (k, s) = (self.k.clone(), shape.s.clone());
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.transform(&s, &p)).py(py, self.k.id())?.shape })
    }
    fn bake(&self, py: Python<'_>, shape: &Shape) -> PyResult<Shape> {
        let (k, s) = (self.k.clone(), shape.s.clone());
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.bake(&s)).py(py, self.k.id())?.shape })
    }
    /// boolean("fuse" | "cut" | "common", target, [tools...]) -> OpResult
    fn boolean(&self, py: Python<'_>, op: &str, target: &Shape, tools: Vec<PyRef<'_, Shape>>) -> PyResult<OpResult> {
        let (op, k, t, ts) = (op_name(op)?, self.k.clone(), target.s.clone(), shapes(&tools));
        let r = py.allow_threads(|| k.boolean(op, &t, &ts)).py(py, self.k.id())?;
        OpResult::wrap(py, r)
    }
    fn fillet(&self, py: Python<'_>, shape: &Shape, edges: Vec<u32>, radius: f64) -> PyResult<OpResult> {
        let (k, s) = (self.k.clone(), shape.s.clone());
        let r = py.allow_threads(|| k.fillet(&s, &edges, radius)).py(py, self.k.id())?;
        OpResult::wrap(py, r)
    }
    fn chamfer(&self, py: Python<'_>, shape: &Shape, edges: Vec<u32>, distance: f64) -> PyResult<OpResult> {
        let (k, s) = (self.k.clone(), shape.s.clone());
        let r = py.allow_threads(|| k.chamfer(&s, &edges, distance)).py(py, self.k.id())?;
        OpResult::wrap(py, r)
    }
    fn line(&self, py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Curve> {
        Ok(Curve { c: self.k.line(v3(py, a)?, v3(py, b)?).py(py, self.k.id())? })
    }
    fn arc(&self, py: Python<'_>, centre: &Bound<'_, PyAny>, axis: &Bound<'_, PyAny>, start: &Bound<'_, PyAny>, angle: f64) -> PyResult<Curve> {
        Ok(Curve { c: self.k.arc(v3(py, centre)?, v3(py, axis)?, v3(py, start)?, angle).py(py, self.k.id())? })
    }
    fn circle(&self, py: Python<'_>, centre: &Bound<'_, PyAny>, axis: &Bound<'_, PyAny>, x_dir: &Bound<'_, PyAny>, radius: f64) -> PyResult<Curve> {
        Ok(Curve { c: self.k.circle(v3(py, centre)?, v3(py, axis)?, v3(py, x_dir)?, radius).py(py, self.k.id())? })
    }
    #[pyo3(signature = (degree, poles, knots, weights=None))]
    fn bspline(&self, py: Python<'_>, degree: u32, poles: &Bound<'_, PyAny>, knots: &Bound<'_, PyAny>, weights: Option<&Bound<'_, PyAny>>) -> PyResult<Curve> {
        let w = match weights {
            Some(w) if !w.is_none() => flat(py, w)?,
            _ => Vec::new(),
        };
        Ok(Curve { c: self.k.bspline(degree, &flat(py, poles)?, &w, &flat(py, knots)?).py(py, self.k.id())? })
    }
    /// extrude([[curve, ...] (outer), [curve, ...] (hole), ...], direction) -> OpResult
    fn extrude(&self, py: Python<'_>, wires_: Vec<Vec<PyRef<'_, Curve>>>, direction: &Bound<'_, PyAny>) -> PyResult<OpResult> {
        let (w, d, k) = (wires(wires_), v3(py, direction)?, self.k.clone());
        let r = py.allow_threads(|| k.extrude(&w, d)).py(py, self.k.id())?;
        OpResult::wrap(py, r)
    }
    fn revolve(&self, py: Python<'_>, wires_: Vec<Vec<PyRef<'_, Curve>>>, axis_origin: &Bound<'_, PyAny>, axis_dir: &Bound<'_, PyAny>, angle: f64) -> PyResult<OpResult> {
        let (w, o, d, k) = (wires(wires_), v3(py, axis_origin)?, v3(py, axis_dir)?, self.k.clone());
        let r = py.allow_threads(|| k.revolve(&w, o, d, angle)).py(py, self.k.id())?;
        OpResult::wrap(py, r)
    }
    /// planar_face([(kind, [numbers...]), ...]) -> Shape: a sheet of planar face(s) bounded by the closed
    /// loops the pieces make ("line" / "arc" / "nurbs", Shape.edge_pieces' layouts).
    fn planar_face(&self, py: Python<'_>, pieces: Vec<(String, Vec<f64>)>) -> PyResult<Shape> {
        use mfcad_kernel::columns::piece_kind;
        let mut p = mfcad_kernel::EdgePieces { edge_offsets: vec![0], data_offsets: vec![0], ..Default::default() };
        for (kind, d) in &pieces {
            p.kind.push(match kind.as_str() {
                "line" => piece_kind::LINE,
                "arc" => piece_kind::ARC,
                "nurbs" => piece_kind::NURBS,
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("piece kind {kind:?}: line, arc or nurbs"))),
            });
            p.data.extend_from_slice(d);
            p.data_offsets.push(p.data.len() as u32);
        }
        p.edge_offsets.push(p.kind.len() as u32);
        let k = self.k.clone();
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.planar_face(&p)).py(py, self.k.id())?.shape })
    }
    /// remove_faces(shape, [face, ...]) -> Shape (lineage=True: OpResult)
    #[pyo3(signature = (shape, faces, lineage=false))]
    fn remove_faces<'py>(&self, py: Python<'py>, shape: &Shape, faces: Vec<u32>, lineage: bool) -> PyResult<Bound<'py, PyAny>> {
        let (k, s) = (self.k.clone(), shape.s.clone());
        let r = py.allow_threads(|| k.remove_faces(&s, &faces)).py(py, self.k.id())?;
        result_or_shape(py, r, lineage)
    }
    /// sew([shape, ...], tolerance) -> (Shape, closed) (lineage=True: (OpResult, closed))
    #[pyo3(signature = (shapes_, tolerance, lineage=false))]
    fn sew<'py>(&self, py: Python<'py>, shapes_: Vec<PyRef<'_, Shape>>, tolerance: f64, lineage: bool) -> PyResult<Bound<'py, PyAny>> {
        let (k, ss) = (self.k.clone(), shapes(&shapes_));
        let (r, closed) = py.allow_threads(|| k.sew(&ss, tolerance)).py(py, self.k.id())?;
        Ok((result_or_shape(py, r, lineage)?, closed).into_pyobject(py)?.into_any())
    }
    /// heal=True: bytes the kernel must repair to read are read repaired (indices may then differ from
    /// the writer's) instead of refused.
    #[pyo3(signature = (data, heal=false))]
    fn native_decode(&self, py: Python<'_>, data: &[u8], heal: bool) -> PyResult<Shape> {
        let (k, d) = (self.k.clone(), data.to_vec());
        let s = if heal { py.allow_threads(|| k.native_decode_healed(&d)) } else { py.allow_threads(|| k.native_decode(&d)) };
        Ok(Shape { n: Default::default(), s: s.py(py, self.k.id())? })
    }
    /// write_step([(name, shape), ...]) -> str
    fn write_step(&self, py: Python<'_>, bodies: Vec<(String, PyRef<'_, Shape>)>) -> PyResult<String> {
        let b: Vec<(String, KShape)> = bodies.into_iter().map(|(n, s)| (n, s.s.clone())).collect();
        let k = self.k.clone();
        py.allow_threads(|| k.write_step(&b)).py(py, self.k.id())
    }
    /// read_step(text) -> ([(name, shape), ...], [failure, ...])
    fn read_step(&self, py: Python<'_>, text: &str) -> PyResult<(Vec<(String, Shape)>, Vec<String>)> {
        let (k, t) = (self.k.clone(), text.to_string());
        let r = py.allow_threads(|| k.read_step(&t)).py(py, self.k.id())?;
        Ok((r.bodies.into_iter().map(|(n, s)| (n, Shape { n: Default::default(), s })).collect(), r.failures))
    }

    // ================================================================== step 3b: mesh import,
    // intersections, hidden lines (helpers: step3b_* below the class)

    /// read_stl(data: bytes) -> (positions (n, 3), triangles (t, 3)): an STL file's triangles,
    /// corners as written.
    fn read_stl<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (k, d) = (self.k.clone(), data.to_vec());
        let m = py.allow_threads(|| k.read_stl(&d)).py(py, self.k.id())?;
        let tris = m.triangles.into_pyarray(py).reshape([m.positions.len() / 9, 3])?.into_any();
        Ok((arr3(py, m.positions)?, tris))
    }
    /// mesh_to_shape(positions, triangles, tolerance) -> (Shape, solid, faces, triangles kept)
    fn mesh_to_shape(&self, py: Python<'_>, positions: &Bound<'_, PyAny>, triangles: &Bound<'_, PyAny>, tolerance: f64)
        -> PyResult<(Shape, bool, u32, u32)> {
        let pos = flat(py, positions)?;
        let tris: Vec<u32> = flat(py, triangles)?.into_iter().map(|v| v as u32).collect();
        let (k, m) = (self.k.clone(), mfcad_kernel::TriMesh { positions: pos, triangles: tris });
        let r = py.allow_threads(|| k.mesh_to_shape(&m, tolerance)).py(py, self.k.id())?;
        Ok((Shape { n: Default::default(), s: r.shape }, r.solid, r.faces, r.triangles))
    }
    /// clip_curve(pieces, targets, keep="inside", meetings=False, touch_solid=False, tolerance=1e-6)
    /// -> ([pieces of each kept sub-curve], points (n, 3)). `pieces`: one curve as
    /// [(kind, [numbers...]), ...]; `targets`: [("solid", shape) | ("faces", shape, [face...]) |
    /// ("curves", [[pieces], ...]) | ("point", (x, y, z)), ...].
    #[pyo3(signature = (pieces, targets, keep="inside", meetings=false, touch_solid=false, tolerance=1e-6))]
    fn clip_curve<'py>(&self, py: Python<'py>, pieces: Vec<(String, Vec<f64>)>, targets: &Bound<'py, PyList>, keep: &str, meetings: bool,
        touch_solid: bool, tolerance: f64) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyAny>)> {
        let curve = step3b_pieces(&[pieces])?;
        let mut ts = Vec::new();
        for t in targets.iter() {
            ts.push(step3b_target(py, &t)?);
        }
        let keep = match keep {
            "inside" => mfcad_kernel::ClipKeep::Inside,
            "outside" => mfcad_kernel::ClipKeep::Outside,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("keep: \"inside\" or \"outside\"")),
        };
        let o = mfcad_kernel::ClipOptions { keep, meetings, touch_solid, tolerance };
        let k = self.k.clone();
        let h = py.allow_threads(|| k.clip_curve(&curve, &ts, &o)).py(py, self.k.id())?;
        Ok((step3b_piece_lists(py, &h.pieces)?, arr3(py, h.points)?))
    }
    /// face_intersections(a, fa, b, fb, touched=False, tolerance=1e-6) -> ([pieces of each curve],
    /// points (n, 3)): where two faces' surfaces cross, clipped to both faces.
    #[pyo3(signature = (a, fa, b, fb, touched=false, tolerance=1e-6))]
    fn face_intersections<'py>(&self, py: Python<'py>, a: &Shape, fa: u32, b: &Shape, fb: u32, touched: bool, tolerance: f64)
        -> PyResult<(Bound<'py, PyList>, Bound<'py, PyAny>)> {
        let (k, sa, sb) = (self.k.clone(), a.s.clone(), b.s.clone());
        let h = py.allow_threads(|| k.face_intersections(&sa, fa, &sb, fb, touched, tolerance)).py(py, self.k.id())?;
        Ok((step3b_piece_lists(py, &h.pieces)?, arr3(py, h.points)?))
    }
    /// same_surface(a, fa, b, fb, tolerance=1e-6) -> bool: whether the two faces lie on one surface.
    #[pyo3(signature = (a, fa, b, fb, tolerance=1e-6))]
    fn same_surface(&self, py: Python<'_>, a: &Shape, fa: u32, b: &Shape, fb: u32, tolerance: f64) -> PyResult<bool> {
        let (k, sa, sb) = (self.k.clone(), a.s.clone(), b.s.clone());
        py.allow_threads(|| k.same_surface(&sa, fa, &sb, fb, tolerance)).py(py, self.k.id())
    }
    /// distances(target, points) -> array (n,): distance from each point to the target (as
    /// clip_curve's targets; a solid: to its boundary).
    fn distances<'py>(&self, py: Python<'py>, target: &Bound<'py, PyAny>, points: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (t, p, k) = (step3b_target(py, target)?, flat(py, points)?, self.k.clone());
        let d = py.allow_threads(|| k.distances(&t, &p)).py(py, self.k.id())?;
        Ok(arr(py, d))
    }
    /// hidden_lines(shapes, view, up, origin=(0, 0, 0), exact=True, min_length=1e-9) -> {"curves":
    /// [(kind, [numbers...]) per curve, on the screen plane z = 0], "visible", "covered", "kind"
    /// (0 edge, 1 silhouette), "tangent", "shape", "edge" (arrays per curve), "unsupported": [str]}
    #[pyo3(signature = (shapes_, view, up, origin=None, exact=true, min_length=1e-9))]
    fn hidden_lines<'py>(&self, py: Python<'py>, shapes_: Vec<PyRef<'_, Shape>>, view: &Bound<'_, PyAny>, up: &Bound<'_, PyAny>,
        origin: Option<&Bound<'_, PyAny>>, exact: bool, min_length: f64) -> PyResult<Bound<'py, PyDict>> {
        let o = mfcad_kernel::DrawOptions { origin: match origin { Some(o) if !o.is_none() => v3(py, o)?, _ => [0.0; 3] }, exact, min_length };
        let (k, ss, v, u) = (self.k.clone(), shapes(&shapes_), v3(py, view)?, v3(py, up)?);
        let dr = py.allow_threads(|| k.hidden_lines(&ss, v, u, &o)).py(py, self.k.id())?;
        let d = PyDict::new(py);
        let curves = PyList::empty(py);
        for row in step3b_piece_lists(py, &dr.curves)?.iter() {
            curves.append(row.get_item(0)?)?;
        }
        d.set_item("curves", curves)?;
        d.set_item("visible", arr(py, dr.visible))?;
        d.set_item("covered", arr(py, dr.covered))?;
        d.set_item("kind", arr(py, dr.kind))?;
        d.set_item("tangent", arr(py, dr.tangent))?;
        d.set_item("shape", arr(py, dr.shape))?;
        d.set_item("edge", arr(py, dr.edge))?;
        d.set_item("unsupported", dr.unsupported)?;
        Ok(d)
    }
}

// ------------------------------------------------------------------ step 3b helpers

fn step3b_pieces(chains: &[Vec<(String, Vec<f64>)>]) -> PyResult<mfcad_kernel::EdgePieces> {
    use mfcad_kernel::columns::piece_kind;
    let mut p = mfcad_kernel::EdgePieces { edge_offsets: vec![0], data_offsets: vec![0], ..Default::default() };
    for chain in chains {
        for (kind, d) in chain {
            p.kind.push(match kind.as_str() {
                "line" => piece_kind::LINE,
                "arc" => piece_kind::ARC,
                "nurbs" => piece_kind::NURBS,
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("piece kind {kind:?}: line, arc or nurbs"))),
            });
            p.data.extend_from_slice(d);
            p.data_offsets.push(p.data.len() as u32);
        }
        p.edge_offsets.push(p.kind.len() as u32);
    }
    Ok(p)
}

fn step3b_piece_lists<'py>(py: Python<'py>, p: &mfcad_kernel::EdgePieces) -> PyResult<Bound<'py, PyList>> {
    use mfcad_kernel::columns::piece_kind;
    let out = PyList::empty(py);
    for i in 0..p.edges() {
        let row = PyList::empty(py);
        for (kind, d) in p.pieces(i) {
            let name = match kind {
                piece_kind::LINE => "line",
                piece_kind::ARC => "arc",
                piece_kind::NURBS => "nurbs",
                _ => "other",
            };
            row.append((name, PyList::new(py, d)?))?;
        }
        out.append(row)?;
    }
    Ok(out)
}

fn step3b_target(py: Python<'_>, t: &Bound<'_, PyAny>) -> PyResult<mfcad_kernel::ClipTarget> {
    use mfcad_kernel::ClipTarget;
    let tag: String = t.get_item(0)?.extract()?;
    Ok(match tag.as_str() {
        "solid" => ClipTarget::Solid(t.get_item(1)?.extract::<PyRef<'_, Shape>>()?.s.clone()),
        "faces" => {
            let faces: Vec<u32> = if t.len()? > 2 { t.get_item(2)?.extract()? } else { Vec::new() };
            ClipTarget::Faces(t.get_item(1)?.extract::<PyRef<'_, Shape>>()?.s.clone(), faces)
        }
        "curves" => ClipTarget::Curves(step3b_pieces(&t.get_item(1)?.extract::<Vec<Vec<(String, Vec<f64>)>>>()?)?),
        "point" => ClipTarget::Point(v3(py, &t.get_item(1)?)?),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("clip target {tag:?}: solid, faces, curves or point"))),
    })
}

impl Shape {
    fn k(&self, py: Python<'_>) -> PyResult<Arc<dyn ICadKernel>> {
        kernel_for(py, self.s.kernel_id())
    }
    fn id(&self) -> &'static str {
        self.s.kernel_id()
    }
}

#[pymethods]
impl Shape {
    #[getter]
    fn kernel_id(&self) -> &'static str {
        self.s.kernel_id()
    }
    /// The placement, 4x4 row-major (column-vector convention).
    #[getter]
    fn placement<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        arr_k(py, self.s.placement().m.to_vec(), 4)
    }
    fn moved(&self, py: Python<'_>, m: &Bound<'_, PyAny>) -> PyResult<Shape> {
        Ok(Shape { n: Default::default(), s: self.s.moved(&placement_of(py, Some(m))?) })
    }
    fn located(&self, py: Python<'_>, m: &Bound<'_, PyAny>) -> PyResult<Shape> {
        Ok(Shape { n: Default::default(), s: self.s.located(&placement_of(py, Some(m))?) })
    }
    fn is_partner(&self, other: &Shape) -> bool {
        self.s.is_partner(&other.s)
    }
    fn is_same(&self, other: &Shape) -> bool {
        self.s.is_same(&other.s)
    }
    fn is_equal(&self, other: &Shape) -> bool {
        self.s.is_equal(&other.s)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.downcast::<Shape>().map(|o| self.s.is_same(&o.get().s)).unwrap_or(false)
    }
    fn __hash__(&self) -> u64 {
        self.s.hash_code()
    }
    /// This handle's own number, never another's, also after it is gone.
    #[getter]
    fn serial(&self) -> u64 {
        self.n.0
    }
    #[getter]
    fn body_key(&self) -> usize {
        self.s.body_key()
    }
    fn __repr__(&self) -> String {
        format!("<Shape {} body {:#x}>", self.s.kernel_id(), self.s.body_key())
    }
    fn sub(&self, kind: &str, index: u32) -> PyResult<SubShape> {
        Ok(SubShape { s: KSubShape::new(&self.s, sub_kind(kind)?, index) })
    }

    // queries
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = self.k(py)?.counts(&self.s).py(py, self.id())?;
        let d = PyDict::new(py);
        for (k, v) in [("solids", c.solids), ("shells", c.shells), ("faces", c.faces), ("wires", c.wires), ("edges", c.edges), ("vertices", c.vertices)] {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
    /// {"volume", "area", "centroid" (3,), "inertia" (3, 3)}
    fn mass_properties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let m = py.allow_threads(|| k.mass_properties(&s)).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("volume", m.volume)?;
        d.set_item("area", m.area)?;
        d.set_item("centroid", arr(py, m.centroid.to_vec()))?;
        d.set_item("inertia", arr_k(py, m.inertia.to_vec(), 3)?)?;
        Ok(d)
    }
    #[getter]
    fn volume(&self, py: Python<'_>) -> PyResult<f64> {
        let (k, s) = (self.k(py)?, self.s.clone());
        Ok(py.allow_threads(|| k.mass_properties(&s)).py(py, self.id())?.volume)
    }
    /// ((xmin, ymin, zmin), (xmax, ymax, zmax))
    fn bbox(&self, py: Python<'_>) -> PyResult<([f64; 3], [f64; 3])> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let b = py.allow_threads(|| k.bbox(&s)).py(py, self.id())?;
        Ok((b.min, b.max))
    }
    /// Points (n, 3) -> uint8 array: 0 outside, 1 inside, 2 on the boundary.
    fn classify<'py>(&self, py: Python<'py>, points: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (k, s, p) = (self.k(py)?, self.s.clone(), flat(py, points)?);
        let r = py.allow_threads(|| k.classify_points(&s, &p)).py(py, self.id())?;
        Ok(arr(py, r.into_iter().map(|c| c as u8).collect::<Vec<u8>>()))
    }
    /// None when valid, else the reason. level "full": one closed manifold solid, valid, its volume
    /// proved positive; "fast": the same without the volume proof (a fraction of the cost).
    #[pyo3(signature = (level="full"))]
    fn check(&self, py: Python<'_>, level: &str) -> PyResult<Option<String>> {
        let level = match level {
            "full" => CheckLevel::Full,
            "fast" => CheckLevel::Fast,
            _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("check level {level:?}: fast or full"))),
        };
        let (k, s) = (self.k(py)?, self.s.clone());
        let v = py.allow_threads(|| k.check(&s, level)).py(py, self.id())?;
        Ok(if v.valid { None } else { Some(v.reason.unwrap_or_default()) })
    }
    fn face_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let c = py.allow_threads(|| k.face_columns(&s)).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("count", c.count)?;
        d.set_item("surface_kind", arr(py, c.surface_kind))?;
        d.set_item("area", arr(py, c.area))?;
        d.set_item("centroid", arr3(py, c.centroid)?)?;
        d.set_item("normal", arr3(py, c.normal)?)?;
        d.set_item("uv_center_point", arr3(py, c.uv_center_point)?)?;
        d.set_item("uv_bounds", arr_k(py, c.uv_bounds, 4)?)?;
        d.set_item("orientation", arr(py, c.orientation))?;
        d.set_item("is_planar", arr(py, c.is_planar))?;
        d.set_item("frame_origin", arr3(py, c.frame_origin)?)?;
        d.set_item("frame_axis", arr3(py, c.frame_axis)?)?;
        d.set_item("frame_x", arr3(py, c.frame_x)?)?;
        d.set_item("radius", arr(py, c.radius))?;
        d.set_item("radius2", arr(py, c.radius2))?;
        d.set_item("half_angle", arr(py, c.half_angle))?;
        Ok(d)
    }
    fn edge_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let c = py.allow_threads(|| k.edge_columns(&s)).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("count", c.count)?;
        d.set_item("curve_kind", arr(py, c.curve_kind))?;
        d.set_item("length", arr(py, c.length))?;
        d.set_item("start", arr3(py, c.start)?)?;
        d.set_item("end", arr3(py, c.end)?)?;
        d.set_item("mid", arr3(py, c.mid)?)?;
        d.set_item("tangent_start", arr3(py, c.tangent_start)?)?;
        d.set_item("tangent_end", arr3(py, c.tangent_end)?)?;
        d.set_item("param_range", arr_k(py, c.param_range, 2)?)?;
        d.set_item("is_seam", arr(py, c.is_seam))?;
        d.set_item("is_degenerate", arr(py, c.is_degenerate))?;
        d.set_item("is_closed", arr(py, c.is_closed))?;
        d.set_item("center", arr3(py, c.center)?)?;
        d.set_item("axis", arr3(py, c.axis)?)?;
        d.set_item("radius", arr(py, c.radius))?;
        d.set_item("radius2", arr(py, c.radius2))?;
        Ok(d)
    }
    fn vertex_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = self.k(py)?.vertex_columns(&self.s).py(py, self.id())?;
        arr3(py, c.points)
    }
    /// {name: {"offsets", "items"[, "orient"]}} for face_edges, face_wires, wire_edges, edge_faces,
    /// edge_vertices, shell_faces, solid_shells.
    fn adjacency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.k(py)?.adjacency(&self.s).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("face_edges", csr(py, a.face_edges)?)?;
        d.set_item("face_wires", csr(py, a.face_wires)?)?;
        d.set_item("wire_edges", csr(py, a.wire_edges)?)?;
        d.set_item("edge_faces", csr(py, a.edge_faces)?)?;
        d.set_item("edge_vertices", csr(py, a.edge_vertices)?)?;
        d.set_item("shell_faces", csr(py, a.shell_faces)?)?;
        d.set_item("solid_shells", csr(py, a.solid_shells)?)?;
        Ok(d)
    }
    /// Every edge's exact curve as pieces: [[(kind, [numbers...]), ...] per edge], kind "line"
    /// (start, end), "arc" (centre, axis, reference, radius, start, end) or "nurbs" (degree, n,
    /// n x (x, y, z, w), knots) — mfcad_kernel's EdgePieces layouts, placement applied.
    fn edge_pieces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        use mfcad_kernel::columns::piece_kind;
        let (k, s) = (self.k(py)?, self.s.clone());
        let p = py.allow_threads(|| k.edge_pieces(&s)).py(py, self.id())?;
        let out = PyList::empty(py);
        for i in 0..p.edges() {
            let row = PyList::empty(py);
            for (kind, d) in p.pieces(i) {
                let name = match kind {
                    piece_kind::LINE => "line",
                    piece_kind::ARC => "arc",
                    piece_kind::NURBS => "nurbs",
                    _ => "other",
                };
                row.append((name, PyList::new(py, d)?))?;
            }
            out.append(row)?;
        }
        Ok(out)
    }
    /// The outward normal of face `face` at the middle of its edge `edge`.
    fn face_normal_at_edge(&self, py: Python<'_>, face: u32, edge: u32) -> PyResult<[f64; 3]> {
        let (k, s) = (self.k(py)?, self.s.clone());
        py.allow_threads(|| k.face_normal_at_edge(&s, face, edge)).py(py, self.id())
    }
    /// Everything a topology reader needs in one call: {"faces": face_columns(), "edges":
    /// edge_columns(), "vertices": vertex_columns(), "adjacency": adjacency()}.
    fn topology<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("faces", self.face_columns(py)?)?;
        d.set_item("edges", self.edge_columns(py)?)?;
        d.set_item("vertices", self.vertex_columns(py)?)?;
        d.set_item("adjacency", self.adjacency(py)?)?;
        // step 6c-core: what B-spline faces and edges exactly are, in the same crossing
        let (k, s) = (self.k(py)?, self.s.clone());
        let r = py.allow_threads(|| k.spline_recognition(&s)).py(py, self.id())?;
        d.set_item("recognition", step6c_core::recognition_dict(py, r)?)?;
        Ok(d)
    }
    /// Every face's surface definition: {"kind", "data_offsets", "data", "param_kind",
    /// "param_offsets", "param_data", "domain" (n, 4)} (mfcad_kernel's FaceSurfaces layouts).
    fn face_surfaces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let f = py.allow_threads(|| k.face_surfaces(&s)).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("kind", arr(py, f.kind))?;
        d.set_item("data_offsets", arr(py, f.data_offsets))?;
        d.set_item("data", arr(py, f.data))?;
        d.set_item("param_kind", arr(py, f.param_kind))?;
        d.set_item("param_offsets", arr(py, f.param_offsets))?;
        d.set_item("param_data", arr(py, f.param_data))?;
        d.set_item("domain", arr_k(py, f.domain, 4)?)?;
        Ok(d)
    }
    /// {"positions" (n,3), "normals" (n,3), "triangles" (t,3), "tri_face" (t,), "edge_offsets",
    /// "edge_points" (m,3), "edge_ids"}
    #[pyo3(signature = (chord=0.1, angle=0.0))]
    fn tessellate<'py>(&self, py: Python<'py>, chord: f64, angle: f64) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let m = py.allow_threads(|| k.tessellate(&s, &TessOptions { chord, angle })).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("positions", arr3(py, m.positions)?)?;
        d.set_item("normals", arr3(py, m.normals)?)?;
        let t = m.triangles.len() / 3;
        d.set_item("triangles", m.triangles.into_pyarray(py).reshape([t, 3])?)?;
        d.set_item("tri_face", arr(py, m.tri_face))?;
        d.set_item("edge_offsets", arr(py, m.edge_offsets))?;
        d.set_item("edge_points", arr3(py, m.edge_points)?)?;
        d.set_item("edge_ids", arr(py, m.edge_ids))?;
        Ok(d)
    }
    /// A mesh for analysis (FEM), not display: {"positions" (n,3), "triangles" (t,3), "tri_face" (t,),
    /// "shortfalls"}, faces sharing their edges' vertices. `size`: longest side asked (mm); `min_angle`:
    /// smallest angle aimed for (degrees); None: the kernel's own. "shortfalls" names every face and edge the
    /// kernel left short of that: {"entity", "index", "smallest_angle", "deviation", "reason"}.
    #[pyo3(signature = (chord, size=None, min_angle=None))]
    fn mesh_analysis<'py>(&self, py: Python<'py>, chord: f64, size: Option<f64>, min_angle: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let m = py.allow_threads(|| k.mesh_analysis(&s, &mfcad_kernel::AnalysisMeshOptions { chord, size, min_angle })).py(py, self.id())?;
        let d = PyDict::new(py);
        d.set_item("positions", arr3(py, m.positions)?)?;
        let t = m.triangles.len() / 3;
        d.set_item("triangles", m.triangles.into_pyarray(py).reshape([t, 3])?)?;
        d.set_item("tri_face", arr(py, m.tri_face))?;
        let mut short = Vec::new();
        for f in m.shortfalls {
            let e = PyDict::new(py);
            e.set_item("entity", if f.is_edge { "edge" } else { "face" })?;
            e.set_item("index", f.index)?;
            e.set_item("smallest_angle", f.smallest_angle)?;
            e.set_item("deviation", f.deviation)?;
            e.set_item("reason", f.reason)?;
            short.push(e);
        }
        d.set_item("shortfalls", short)?;
        Ok(d)
    }
    fn native_encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let (k, s) = (self.k(py)?, self.s.clone());
        let b = py.allow_threads(|| k.native_encode(&s)).py(py, self.id())?;
        Ok(PyBytes::new(py, &b))
    }
    // operations returning shapes (lineage: use Kernel's methods)
    fn fillet(&self, py: Python<'_>, edges: Vec<u32>, radius: f64) -> PyResult<Shape> {
        let (k, s) = (self.k(py)?, self.s.clone());
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.fillet(&s, &edges, radius)).py(py, self.id())?.shape })
    }
    fn chamfer(&self, py: Python<'_>, edges: Vec<u32>, distance: f64) -> PyResult<Shape> {
        let (k, s) = (self.k(py)?, self.s.clone());
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.chamfer(&s, &edges, distance)).py(py, self.id())?.shape })
    }
    #[pyo3(signature = (*tools))]
    fn fuse(&self, py: Python<'_>, tools: &Bound<'_, PyTuple>) -> PyResult<Shape> {
        self.bool_(py, BoolOp::Fuse, tools)
    }
    #[pyo3(signature = (*tools))]
    fn cut(&self, py: Python<'_>, tools: &Bound<'_, PyTuple>) -> PyResult<Shape> {
        self.bool_(py, BoolOp::Cut, tools)
    }
    #[pyo3(signature = (*tools))]
    fn common(&self, py: Python<'_>, tools: &Bound<'_, PyTuple>) -> PyResult<Shape> {
        self.bool_(py, BoolOp::Common, tools)
    }
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>, &'static str))> {
        let py = slf.py();
        let s = slf.get();
        let data = s.native_encode(py)?;
        let f = py.import("mechfaber_cad_kernel._native")?.getattr("_shape_from_native")?;
        Ok((f, (data, s.s.kernel_id())))
    }
}

impl Shape {
    fn bool_(&self, py: Python<'_>, op: BoolOp, tools: &Bound<'_, PyTuple>) -> PyResult<Shape> {
        let ts: Vec<KShape> = tools.iter().map(|t| Ok(t.downcast::<Shape>()?.get().s.clone())).collect::<PyResult<_>>()?;
        let (k, s) = (self.k(py)?, self.s.clone());
        Ok(Shape { n: Default::default(), s: py.allow_threads(|| k.boolean(op, &s, &ts)).py(py, self.id())?.shape })
    }
}

#[pymethods]
impl SubShape {
    #[getter]
    fn shape(&self) -> Shape {
        Shape { n: Default::default(), s: self.s.shape.clone() }
    }
    #[getter]
    fn kind(&self) -> &'static str {
        self.s.kind.name()
    }
    #[getter]
    fn index(&self) -> u32 {
        self.s.index
    }
    fn is_same(&self, other: &SubShape) -> bool {
        self.s.is_same(&other.s)
    }
    fn is_partner(&self, other: &SubShape) -> bool {
        self.s.is_partner(&other.s)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.downcast::<SubShape>().map(|o| self.s.is_same(&o.get().s)).unwrap_or(false)
    }
    fn __hash__(&self) -> u64 {
        self.s.shape.hash_code() ^ ((self.s.kind as u64) << 56) ^ u64::from(self.s.index).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
    fn __repr__(&self) -> String {
        format!("<SubShape {} {} of body {:#x}>", self.s.kind.name(), self.s.index, self.s.shape.body_key())
    }
    fn curve(&self, py: Python<'_>) -> PyResult<Curve> {
        let id = self.s.shape.kernel_id();
        Ok(Curve { c: kernel_for(py, id)?.edge_curve(&self.s).py(py, id)? })
    }
    fn surface(&self, py: Python<'_>) -> PyResult<Surface> {
        let id = self.s.shape.kernel_id();
        Ok(Surface { s: kernel_for(py, id)?.face_surface(&self.s).py(py, id)? })
    }
}

#[pymethods]
impl Curve {
    #[getter]
    fn range(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        let id = self.c.kernel_id();
        let r = kernel_for(py, id)?.curve_range(&self.c).py(py, id)?;
        Ok((r[0], r[1]))
    }
    fn moved(&self, py: Python<'_>, m: &Bound<'_, PyAny>) -> PyResult<Curve> {
        Ok(Curve { c: self.c.moved(&placement_of(py, Some(m))?) })
    }
    /// params (n,) -> (points (n,3), first derivatives (n,3))
    fn eval<'py>(&self, py: Python<'py>, params: &Bound<'_, PyAny>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let id = self.c.kernel_id();
        let (k, c, t) = (kernel_for(py, id)?, self.c.clone(), flat(py, params)?);
        let s = py.allow_threads(|| k.eval_curve(&c, &t)).py(py, id)?;
        Ok((arr3(py, s.points)?, arr3(py, s.d1)?))
    }
}

#[pymethods]
impl Surface {
    /// uv (n,2) -> (points (n,3), unit normals (n,3))
    fn eval<'py>(&self, py: Python<'py>, uv: &Bound<'_, PyAny>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let id = self.s.kernel_id();
        let (k, s, q) = (kernel_for(py, id)?, self.s.clone(), flat(py, uv)?);
        let r = py.allow_threads(|| k.eval_surface(&s, &q)).py(py, id)?;
        Ok((arr3(py, r.points)?, arr3(py, r.normals)?))
    }
}

// ============================================================================ module

// ============================================================================ flat development (step 3a)

/// [[(kind, [numbers...]), ...] per edge] -> EdgePieces ("line" / "arc" / "nurbs" layouts).
fn edges_in(edges: Vec<Vec<(String, Vec<f64>)>>) -> PyResult<mfcad_kernel::EdgePieces> {
    use mfcad_kernel::columns::piece_kind;
    let mut p = mfcad_kernel::EdgePieces { edge_offsets: vec![0], data_offsets: vec![0], ..Default::default() };
    for e in &edges {
        for (kind, d) in e {
            p.kind.push(match kind.as_str() {
                "line" => piece_kind::LINE,
                "arc" => piece_kind::ARC,
                "nurbs" => piece_kind::NURBS,
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("piece kind {kind:?}: line, arc or nurbs"))),
            });
            p.data.extend_from_slice(d);
            p.data_offsets.push(p.data.len() as u32);
        }
        p.edge_offsets.push(p.kind.len() as u32);
    }
    Ok(p)
}

fn edges_out<'py>(py: Python<'py>, p: &mfcad_kernel::EdgePieces) -> PyResult<Bound<'py, PyList>> {
    use mfcad_kernel::columns::piece_kind;
    let out = PyList::empty(py);
    for i in 0..p.edges() {
        let row = PyList::empty(py);
        for (kind, d) in p.pieces(i) {
            let name = match kind {
                piece_kind::LINE => "line",
                piece_kind::ARC => "arc",
                piece_kind::NURBS => "nurbs",
                _ => "other",
            };
            row.append((name, PyList::new(py, d)?))?;
        }
        out.append(row)?;
    }
    Ok(out)
}

fn surface_in(surface: (u8, Vec<f64>, bool)) -> mfcad_kernel::SurfaceDef {
    mfcad_kernel::SurfaceDef { kind: surface.0, data: surface.1, sense: surface.2 }
}

/// A flat coordinate system laid onto a surface (ICadKernel's FlatFrame). Surfaces are given as
/// (kind, numbers, sense): `face_surfaces`' kind codes and layouts, sense True when the outward normal
/// is S_u x S_v. Edges are [[(kind, [numbers...]), ...] per edge] in `Shape.edge_pieces`' layouts.
#[pyclass(module = "mechfaber_cad_kernel._native", frozen)]
pub struct FlatFrame {
    k: Arc<dyn ICadKernel>,
    f: mfcad_kernel::FlatFrame,
}

#[pymethods]
impl FlatFrame {
    /// The frame the surface's geometry calls for, its flat origin at the surface point nearest
    /// `origin`, flat x along `x_dir` (ICadKernel.flat_frame).
    #[staticmethod]
    #[pyo3(signature = (kernel, surface, origin, x_dir, tolerance, exponential=false))]
    fn at(py: Python<'_>, kernel: &Kernel, surface: (u8, Vec<f64>, bool), origin: &Bound<'_, PyAny>, x_dir: &Bound<'_, PyAny>,
          tolerance: f64, exponential: bool) -> PyResult<FlatFrame> {
        let (s, o, x, k) = (surface_in(surface), v3(py, origin)?, v3(py, x_dir)?, kernel.k.clone());
        let f = py.allow_threads(|| k.flat_frame(&s, o, x, exponential, tolerance)).py(py, k.id())?;
        Ok(FlatFrame { k, f })
    }
    /// An affine map: u = m[0] x + m[1] y + m[2], v = m[3] x + m[4] y + m[5].
    #[staticmethod]
    fn affine(kernel: &Kernel, surface: (u8, Vec<f64>, bool), m: [f64; 6], tolerance: f64) -> FlatFrame {
        let f = mfcad_kernel::FlatFrame { surface: surface_in(surface), map: mfcad_kernel::FlatMap::Affine(m), tolerance };
        FlatFrame { k: kernel.k.clone(), f }
    }
    /// The caller's map: `function(x, y) -> (u, v)` (called with the GIL; its errors are InvalidInput).
    #[staticmethod]
    fn custom(kernel: &Kernel, surface: (u8, Vec<f64>, bool), function: Py<PyAny>, tolerance: f64) -> FlatFrame {
        let call = move |x: f64, y: f64| -> KResult<[f64; 2]> {
            Python::with_gil(|py| -> PyResult<[f64; 2]> {
                let (u, v): (f64, f64) = function.call1(py, (x, y))?.extract(py)?;
                Ok([u, v])
            })
            .map_err(|e| KernelError::invalid("flat map", e))
        };
        let map = mfcad_kernel::FlatMap::Custom(Arc::new(call));
        FlatFrame { k: kernel.k.clone(), f: mfcad_kernel::FlatFrame { surface: surface_in(surface), map, tolerance } }
    }
    /// "affine", "cone", "sphere", "geodesic" or "custom".
    #[getter]
    fn kind(&self) -> &'static str {
        match self.f.map {
            mfcad_kernel::FlatMap::Affine(_) => "affine",
            mfcad_kernel::FlatMap::Cone { .. } => "cone",
            mfcad_kernel::FlatMap::Sphere { .. } => "sphere",
            mfcad_kernel::FlatMap::Geodesic { .. } => "geodesic",
            mfcad_kernel::FlatMap::Custom(_) => "custom",
        }
    }
    /// The affine map's six numbers, or None.
    #[getter]
    fn matrix(&self) -> Option<[f64; 6]> {
        match self.f.map {
            mfcad_kernel::FlatMap::Affine(m) => Some(m),
            _ => None,
        }
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.f.tolerance
    }
    /// Flat points (n, 2) -> (u, v) (n, 2).
    fn to_uv<'py>(&self, py: Python<'py>, xy: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let xy = flat(py, xy)?;
        let r = py.allow_threads(|| self.k.flat_to_uv(&self.f, &xy)).py(py, self.k.id())?;
        arr_k(py, r, 2)
    }
    /// (u, v) (n, 2) -> flat points (n, 2): an affine or a cone's map run backwards.
    fn to_flat<'py>(&self, py: Python<'py>, uv: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let uv = flat(py, uv)?;
        let r = py.allow_threads(|| self.k.uv_to_flat(&self.f, &uv)).py(py, self.k.id())?;
        arr_k(py, r, 2)
    }
    /// Flat edges written onto the surface -> (edges, source flat edge of each) (ICadKernel.write_flat_edges).
    #[pyo3(signature = (edges, split_at_seams=false))]
    fn write<'py>(&self, py: Python<'py>, edges: Vec<Vec<(String, Vec<f64>)>>, split_at_seams: bool)
        -> PyResult<(Bound<'py, PyList>, Vec<u32>)> {
        let e = edges_in(edges)?;
        let r = py.allow_threads(|| self.k.write_flat_edges(&self.f, &e, split_at_seams)).py(py, self.k.id())?;
        Ok((edges_out(py, &r.pieces)?, r.source))
    }
    /// Edges on the surface laid out flat (ICadKernel.develop_edges); `loops`: edge offsets (n + 1).
    #[pyo3(signature = (edges, loops, u_ref=0.0, samples=32))]
    fn develop<'py>(&self, py: Python<'py>, edges: Vec<Vec<(String, Vec<f64>)>>, loops: Vec<u32>, u_ref: f64, samples: u32)
        -> PyResult<Bound<'py, PyList>> {
        let e = edges_in(edges)?;
        let r = py.allow_threads(|| self.k.develop_edges(&self.f, &e, &loops, u_ref, samples)).py(py, self.k.id())?;
        edges_out(py, &r)
    }
    /// Points (n, 3) -> (u, v) (n, 2) of the nearest surface points (ICadKernel.surface_uv).
    #[staticmethod]
    #[pyo3(signature = (kernel, surface, points, near=None, chain=false))]
    fn surface_uv<'py>(py: Python<'py>, kernel: &Kernel, surface: (u8, Vec<f64>, bool), points: &Bound<'_, PyAny>,
                       near: Option<(f64, f64)>, chain: bool) -> PyResult<Bound<'py, PyAny>> {
        let (s, p, k) = (surface_in(surface), flat(py, points)?, kernel.k.clone());
        let r = py.allow_threads(|| k.surface_uv(&s, &p, near.map(|n| [n.0, n.1]), chain)).py(py, k.id())?;
        arr_k(py, r, 2)
    }
    /// The regions a disc of radius `distance` sweeps along flat edges, one piece list each
    /// (ICadKernel.flat_offset_bands; `Kernel.planar_face` input).
    #[staticmethod]
    fn offset_bands<'py>(py: Python<'py>, kernel: &Kernel, edges: Vec<Vec<(String, Vec<f64>)>>, distance: f64)
        -> PyResult<Bound<'py, PyList>> {
        let (e, k) = (edges_in(edges)?, kernel.k.clone());
        let r = py.allow_threads(|| k.flat_offset_bands(&e, distance)).py(py, k.id())?;
        edges_out(py, &r)
    }
}

/// The registered kernel ids.
#[pyfunction]
fn available() -> Vec<&'static str> {
    mfcad_kernel::registry::available()
}

/// The kernel registered under `id` (shared instance).
#[pyfunction]
fn select(py: Python<'_>, id: &str) -> PyResult<Kernel> {
    Ok(Kernel { k: kernel_for(py, id)? })
}

#[pyfunction]
fn _shape_from_native(py: Python<'_>, data: &[u8], kernel_id: &str) -> PyResult<Shape> {
    Ok(Shape { n: Default::default(), s: kernel_for(py, kernel_id)?.native_decode(data).py(py, kernel_id)? })
}

/// The version of the interface, as in mechfaber_cad_kernel/__init__.py: an adapter built for another major one is refused.
pub const INTERFACE_VERSION: &str = "2.0";

/// Fills an adapter's module. Call it from the adapter's `#[pymodule]`, after registering its kernel.
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("INTERFACE_VERSION", INTERFACE_VERSION)?;
    m.add_class::<Kernel>()?;
    m.add_class::<Shape>()?;
    m.add_class::<SubShape>()?;
    m.add_class::<Curve>()?;
    m.add_class::<Surface>()?;
    m.add_class::<OpResult>()?;
    m.add_class::<FlatFrame>()?;
    m.add_function(wrap_pyfunction!(available, m)?)?;
    m.add_function(wrap_pyfunction!(select, m)?)?;
    m.add_function(wrap_pyfunction!(_shape_from_native, m)?)?;
    step4::register(m)?;
    step6b_faces::register(m)?;
    step6c_core::register(m)?;
    step6r::register(m)?;
    step6b_curves::register(m)?;
    step6c_geom::register(m)?;
    uv::register(m)?;
    step6d_api::register(m)?;
    fork::register(m)?;
    misc::register(m)?;
    m.add("SUB_KINDS", PyList::new(m.py(), ["solid", "shell", "face", "wire", "edge", "vertex"])?)?;
    Ok(())
}
