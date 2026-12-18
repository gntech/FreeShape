//! Python bindings for springrep: solids built, combined, blended, measured, meshed and exchanged.
//!
//! The Python API follows the Rust one closely. A `Brep` is immutable from Python: every operation
//! returns a new one, and faces, edges and vertices are named by their index in the arena (as
//! `face_ids()` etc. list them). Points and vectors are taken as any sequence of three numbers and
//! returned as tuples. Long operations release the GIL.

use std::collections::BTreeSet;

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use ::springrep::geom::Curve;
use ::springrep::geom::NurbsCurve;
use ::springrep::geom::Surface;
use ::springrep::math::{Frame as SFrame, Transform as STransform, Vec2, Vec3};
use ::springrep::mesh::{MeshOptions, display};
use ::springrep::profile::region::{Geom, Loop as RLoop, Op, Region as SRegion, Seg};
use ::springrep::profile::{NamedSegment, Profile as SProfile, ProfileLoop, Segment};
use ::springrep::topo::{Brep as SBrep, EdgeId, FaceId, FaceName, SolidId, VertexId};
use ::springrep::distance::{self, Selection};
use ::springrep::{blend, boolean, check, codec, measure, primitive, step, sweep};

create_exception!(springrep_py, SpringrepError, PyValueError, "A springrep operation failed.");

fn err(e: ::springrep::Error) -> PyErr {
    SpringrepError::new_err(e.to_string())
}

fn v3(o: &Bound<'_, PyAny>) -> PyResult<Vec3> {
    let v: Vec<f64> = o.extract()?;
    if v.len() != 3 {
        return Err(PyValueError::new_err("expected three numbers"));
    }
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn v2(o: &Bound<'_, PyAny>) -> PyResult<Vec2> {
    let v: Vec<f64> = o.extract()?;
    if v.len() != 2 {
        return Err(PyValueError::new_err("expected two numbers"));
    }
    Ok(Vec2::new(v[0], v[1]))
}

fn t3(v: Vec3) -> (f64, f64, f64) {
    (v.x, v.y, v.z)
}

fn t2(v: Vec2) -> (f64, f64) {
    (v.x, v.y)
}

// ------------------------------------------------------------------------------------------------ Frame

/// A right-handed frame: an origin and three unit axes.
#[pyclass(frozen, module = "springrep_py")]
#[derive(Clone)]
struct Frame {
    f: SFrame,
}

#[pymethods]
impl Frame {
    /// The frame at `origin` with `z` as its normal and `x` taken from `x_hint` square to it.
    #[new]
    fn new(origin: &Bound<'_, PyAny>, z: &Bound<'_, PyAny>, x_hint: &Bound<'_, PyAny>) -> PyResult<Frame> {
        Ok(Frame { f: SFrame::new(v3(origin)?, v3(z)?, v3(x_hint)?).map_err(err)? })
    }

    #[staticmethod]
    fn world() -> Frame {
        Frame { f: SFrame::WORLD }
    }

    #[getter]
    fn origin(&self) -> (f64, f64, f64) {
        t3(self.f.origin)
    }
    #[getter]
    fn x(&self) -> (f64, f64, f64) {
        t3(self.f.x)
    }
    #[getter]
    fn y(&self) -> (f64, f64, f64) {
        t3(self.f.y)
    }
    #[getter]
    fn z(&self) -> (f64, f64, f64) {
        t3(self.f.z)
    }

    fn __repr__(&self) -> String {
        format!("Frame(origin={:?}, z={:?}, x={:?})", t3(self.f.origin), t3(self.f.z), t3(self.f.x))
    }
}

// ------------------------------------------------------------------------------------------------ Transform

/// A rigid motion.
#[pyclass(frozen, module = "springrep_py")]
#[derive(Clone)]
struct Transform {
    t: STransform,
}

#[pymethods]
impl Transform {
    #[staticmethod]
    fn translation(d: &Bound<'_, PyAny>) -> PyResult<Transform> {
        Ok(Transform { t: STransform::translation(v3(d)?) })
    }

    /// A turn by `angle` radians about the axis through `origin` along `axis` (right-hand rule).
    #[staticmethod]
    fn rotation(origin: &Bound<'_, PyAny>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Transform> {
        Ok(Transform { t: STransform::rotation(v3(origin)?, v3(axis)?, angle) })
    }

    /// `self` followed by `next`.
    fn then(&self, next: &Transform) -> Transform {
        Transform { t: self.t.then(&next.t) }
    }

    fn inverse(&self) -> Transform {
        Transform { t: self.t.inverse() }
    }

    fn point(&self, p: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
        Ok(t3(self.t.point(v3(p)?)))
    }

    fn vector(&self, v: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
        Ok(t3(self.t.vector(v3(v)?)))
    }
}

// ------------------------------------------------------------------------------------------------ profiles

/// A segment given from Python: ("line", a, b[, name]), ("arc", centre, radius, start, sweep[, name])
/// (radians, counter-clockwise when sweep > 0), ("circle", centre, radius[, name]) or
/// ("nurbs", degree, knots, control points, weights or None[, name]), run along its parameter.
fn segment(o: &Bound<'_, PyAny>, i: usize) -> PyResult<NamedSegment> {
    let t = o.cast::<PyTuple>()?;
    let kind: String = t.get_item(0)?.extract()?;
    let name_at = |k: usize| -> PyResult<String> {
        if t.len() > k { t.get_item(k)?.extract() } else { Ok(format!("s{i}")) }
    };
    match kind.as_str() {
        "line" => Ok(NamedSegment::line(v2(&t.get_item(1)?)?, v2(&t.get_item(2)?)?, &name_at(3)?)),
        "arc" => Ok(NamedSegment::arc(
            v2(&t.get_item(1)?)?,
            t.get_item(2)?.extract()?,
            t.get_item(3)?.extract()?,
            t.get_item(4)?.extract()?,
            &name_at(5)?,
        )),
        "circle" => {
            let c = v2(&t.get_item(1)?)?;
            let r: f64 = t.get_item(2)?.extract()?;
            Ok(NamedSegment::new(Segment::Circle { center: c, radius: r, ccw: true }, name_at(3)?))
        }
        "nurbs" => {
            let degree: usize = t.get_item(1)?.extract()?;
            let knots: Vec<f64> = t.get_item(2)?.extract()?;
            let mut ctrl = Vec::new();
            for p in t.get_item(3)?.try_iter()? {
                let q = v2(&p?)?;
                ctrl.push(Vec3::new(q.x, q.y, 0.0));
            }
            let weights: Option<Vec<f64>> = t.get_item(4)?.extract()?;
            let curve = NurbsCurve::new(degree, knots, ctrl, weights).map_err(err)?;
            Ok(NamedSegment::new(Segment::Nurbs { curve, reversed: false }, name_at(5)?))
        }
        _ => Err(PyValueError::new_err(format!("unknown segment kind {kind:?}"))),
    }
}

fn seg_tuple<'py>(py: Python<'py>, g: &Geom, names: &BTreeSet<String>) -> PyResult<Bound<'py, PyTuple>> {
    let names: Vec<String> = names.iter().cloned().collect();
    match g {
        Geom::Line { a, b } => ("line", t2(*a), t2(*b), names).into_pyobject(py),
        Geom::Arc { c, r, a0, sweep } => ("arc", t2(*c), *r, *a0, *sweep, names).into_pyobject(py),
    }
}

/// A planar profile in sketch coordinates: an outline and holes, each a closed loop of segments.
#[pyclass(frozen, module = "springrep_py")]
#[derive(Clone)]
struct Profile {
    p: SProfile,
}

#[pymethods]
impl Profile {
    /// loops: the outline first, then any holes; each a list of segment tuples running end to end.
    #[new]
    fn new(loops: &Bound<'_, PyList>) -> PyResult<Profile> {
        let mut ls = Vec::new();
        let mut n = 0;
        for l in loops.iter() {
            let mut segs = Vec::new();
            for s in l.cast::<PyList>()?.iter() {
                segs.push(segment(&s, n)?);
                n += 1;
            }
            ls.push(segs);
        }
        let mut it = ls.into_iter();
        let outer = it.next().ok_or_else(|| PyValueError::new_err("a profile needs an outline"))?;
        let p = SProfile::outline(outer).with_holes(it.map(|segs| ProfileLoop { segments: segs }));
        Ok(Profile { p })
    }

    #[staticmethod]
    fn rect(center: &Bound<'_, PyAny>, width: f64, height: f64) -> PyResult<Profile> {
        Ok(Profile { p: SProfile::rect(v2(center)?, width, height) })
    }

    #[staticmethod]
    fn circle(center: &Bound<'_, PyAny>, diameter: f64) -> PyResult<Profile> {
        Ok(Profile { p: SProfile::circle(v2(center)?, diameter) })
    }
}

/// A planar region of lines and arcs, which regions combine with: union, difference, intersection.
#[pyclass(frozen, module = "springrep_py")]
#[derive(Clone)]
struct Region {
    r: SRegion,
}

fn region_geom(s: &NamedSegment) -> PyResult<Seg> {
    let names: BTreeSet<String> = [s.label()].into_iter().collect();
    let geom = match &s.segment {
        Segment::Line { a, b } => Geom::Line { a: *a, b: *b },
        Segment::Arc { center, radius, start, sweep } => Geom::Arc { c: *center, r: *radius, a0: *start, sweep: *sweep },
        Segment::Circle { center, radius, ccw } => Geom::Arc {
            c: *center,
            r: *radius,
            a0: 0.0,
            sweep: if *ccw { std::f64::consts::TAU } else { -std::f64::consts::TAU },
        },
        _ => return Err(PyValueError::new_err("a region takes lines, arcs and circles")),
    };
    Ok(Seg { geom, names })
}

#[pymethods]
impl Region {
    /// loops: lists of segment tuples, each closed; outlines counter-clockwise, holes clockwise (or
    /// any way round with `oriented=False`, which turns each loop to fit its nesting).
    #[new]
    #[pyo3(signature = (loops, oriented = false))]
    fn new(loops: &Bound<'_, PyList>, oriented: bool) -> PyResult<Region> {
        let mut out = SRegion::default();
        let mut n = 0;
        for l in loops.iter() {
            let mut segs = Vec::new();
            for s in l.cast::<PyList>()?.iter() {
                segs.push(region_geom(&segment(&s, n)?)?);
                n += 1;
            }
            out.loops.push(RLoop { segs });
        }
        if !oriented {
            // each loop counter-clockwise on its own, then combined: holes come from the nesting
            let mut acc = SRegion::default();
            for l in out.loops {
                let one = SRegion { loops: vec![l] }.outline_ccw();
                acc = if acc.loops.is_empty() { one } else { acc.combine(&one, Op::Add).map_err(err)? };
            }
            out = acc;
        }
        Ok(Region { r: out })
    }

    /// op: "add", "cut" or "intersect".
    fn combine(&self, py: Python<'_>, other: &Region, op: &str) -> PyResult<Region> {
        let op = match op {
            "add" => Op::Add,
            "cut" => Op::Cut,
            "intersect" => Op::Intersect,
            _ => return Err(PyValueError::new_err("op is add, cut or intersect")),
        };
        let (a, b) = (self.r.clone(), other.r.clone());
        let r = py.detach(move || a.combine(&b, op)).map_err(err)?;
        Ok(Region { r })
    }

    fn is_empty(&self) -> bool {
        self.r.loops.is_empty()
    }

    /// The region grown by d all round (shrunk when negative); corners it grows round become arcs.
    fn offset(&self, d: f64) -> PyResult<Region> {
        Ok(Region { r: self.r.offset(d).map_err(err)? })
    }

    fn contains(&self, p: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.r.contains(v2(p)?))
    }

    /// The connected pieces, each an outline with the holes inside it.
    fn pieces(&self) -> Vec<Region> {
        self.r
            .faces()
            .into_iter()
            .map(|(outer, holes)| Region { r: SRegion { loops: std::iter::once(outer).chain(holes).collect() } })
            .collect()
    }

    /// The loops as lists of ("line", a, b, names) and ("arc", centre, radius, start, sweep, names).
    fn loops<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<Bound<'py, PyTuple>>>> {
        self.r
            .loops
            .iter()
            .map(|l| l.segs.iter().map(|s| seg_tuple(py, &s.geom, &s.names)).collect())
            .collect()
    }

    /// The profiles a sweep takes, one per piece.
    fn profiles(&self) -> PyResult<Vec<Profile>> {
        Ok(self.r.profiles().map_err(err)?.into_iter().map(|p| Profile { p }).collect())
    }
}

// ------------------------------------------------------------------------------------------------ Brep

/// Solids: exact geometry under topology. Immutable; operations return new ones.
#[pyclass(frozen, module = "springrep_py")]
struct Brep {
    b: SBrep,
}

fn brep(b: SBrep) -> Brep {
    Brep { b }
}

fn frame_dict<'py>(d: &Bound<'py, PyDict>, f: &SFrame) -> PyResult<()> {
    d.set_item("origin", t3(f.origin))?;
    d.set_item("x", t3(f.x))?;
    d.set_item("y", t3(f.y))?;
    d.set_item("z", t3(f.z))?;
    Ok(())
}

impl Brep {
    fn face(&self, f: usize) -> PyResult<FaceId> {
        self.b.face_ids().nth(f).ok_or_else(|| PyValueError::new_err("no such face"))
    }
    fn edge(&self, e: usize) -> PyResult<EdgeId> {
        self.b.edge_ids().nth(e).ok_or_else(|| PyValueError::new_err("no such edge"))
    }
    fn vertex(&self, v: usize) -> PyResult<VertexId> {
        self.b.vertex_ids().nth(v).ok_or_else(|| PyValueError::new_err("no such vertex"))
    }

    /// A selection of the arena: "solid" (insides counted in), "boundary" (every face), or "faces", "edges",
    /// "vertices" by index.
    fn selection(&self, kind: &str, ids: &[usize]) -> PyResult<Selection> {
        Ok(match kind {
            "solid" => Selection::body(&self.b),
            "boundary" => Selection::faces(self.b.face_ids()),
            "faces" => Selection::faces(ids.iter().map(|&f| self.face(f)).collect::<PyResult<Vec<_>>>()?),
            "edges" => Selection::edges(ids.iter().map(|&e| self.edge(e)).collect::<PyResult<Vec<_>>>()?),
            "vertices" => match ids {
                [v] => Selection::vertex(self.vertex(*v)?),
                _ => return Err(PyValueError::new_err("select one vertex")),
            },
            _ => return Err(PyValueError::new_err(format!("unknown selection: {kind}"))),
        })
    }
}

fn curve_dict<'py>(py: Python<'py>, curve: Option<&Curve>, range: (f64, f64)) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match curve {
        None => d.set_item("kind", "degenerate")?,
        Some(Curve::Line(l)) => {
            d.set_item("kind", "line")?;
            d.set_item("origin", t3(l.origin))?;
            d.set_item("dir", t3(l.dir))?;
        }
        Some(Curve::Circle(c)) => {
            d.set_item("kind", "circle")?;
            frame_dict(&d, &c.frame)?;
            d.set_item("radius", c.radius)?;
        }
        Some(Curve::Ellipse(c)) => {
            d.set_item("kind", "ellipse")?;
            frame_dict(&d, &c.frame)?;
            d.set_item("major", c.major)?;
            d.set_item("minor", c.minor)?;
        }
        Some(Curve::BSpline(_)) => d.set_item("kind", "bspline")?,
        Some(Curve::Nurbs(_)) => d.set_item("kind", "nurbs")?,
        Some(Curve::Intersection(_)) => d.set_item("kind", "intersection")?,
        #[allow(unreachable_patterns)]
        Some(_) => d.set_item("kind", "other")?,
    }
    d.set_item("range", range)?;
    Ok(d)
}

#[pymethods]
impl Brep {
    fn face_ids(&self) -> Vec<usize> {
        self.b.face_ids().map(|f| f.index()).collect()
    }
    fn edge_ids(&self) -> Vec<usize> {
        self.b.edge_ids().map(|e| e.index()).collect()
    }
    fn vertex_ids(&self) -> Vec<usize> {
        self.b.vertex_ids().map(|v| v.index()).collect()
    }
    fn solid_ids(&self) -> Vec<usize> {
        self.b.solid_ids().map(|s| s.index()).collect()
    }
    fn solid_faces(&self, s: usize) -> PyResult<Vec<usize>> {
        let id: SolidId = self.b.solid_ids().nth(s).ok_or_else(|| PyValueError::new_err("no such solid"))?;
        Ok(self.b.solid_faces(id).into_iter().map(|f| f.index()).collect())
    }
    fn face_count(&self) -> usize {
        self.b.face_count()
    }

    /// Solid `s` on its own, in an arena of its own.
    fn solid(&self, s: usize) -> PyResult<Brep> {
        let id: SolidId = self.b.solid_ids().nth(s).ok_or_else(|| PyValueError::new_err("no such solid"))?;
        Ok(brep(::springrep::boolean::solids_of(&self.b, &[id])))
    }

    // -------------------------------------------------------------------------------------- faces
    /// The face's surface: {"kind", ...} with the frame and sizes of an analytic one.
    fn face_surface<'py>(&self, py: Python<'py>, f: usize) -> PyResult<Bound<'py, PyDict>> {
        let face = self.b.face(self.face(f)?);
        let d = PyDict::new(py);
        match &face.surface {
            Surface::Plane(p) => {
                d.set_item("kind", "plane")?;
                frame_dict(&d, &p.frame)?;
            }
            Surface::Cylinder(c) => {
                d.set_item("kind", "cylinder")?;
                frame_dict(&d, &c.frame)?;
                d.set_item("radius", c.radius)?;
            }
            Surface::Cone(c) => {
                d.set_item("kind", "cone")?;
                frame_dict(&d, &c.frame)?;
                d.set_item("radius", c.radius)?;
                d.set_item("half_angle", c.half_angle)?;
            }
            Surface::Sphere(s) => {
                d.set_item("kind", "sphere")?;
                frame_dict(&d, &s.frame)?;
                d.set_item("radius", s.radius)?;
            }
            Surface::Torus(t) => {
                d.set_item("kind", "torus")?;
                frame_dict(&d, &t.frame)?;
                d.set_item("major", t.major)?;
                d.set_item("minor", t.minor)?;
            }
            Surface::Extrusion(_) => d.set_item("kind", "extrusion")?,
            Surface::Revolution(_) => d.set_item("kind", "revolution")?,
            Surface::Ruled(_) => d.set_item("kind", "ruled")?,
            Surface::Nurbs(_) => d.set_item("kind", "nurbs")?,
            #[allow(unreachable_patterns)]
            _ => d.set_item("kind", "other")?,
        }
        Ok(d)
    }

    /// Whether the face's outward normal is against its surface's natural normal.
    fn face_reversed(&self, f: usize) -> PyResult<bool> {
        Ok(self.b.face(self.face(f)?).reversed)
    }

    /// The names the face carries, "feature.face", from the operations that made it.
    fn face_names(&self, f: usize) -> PyResult<Vec<String>> {
        Ok(self.b.face(self.face(f)?).names.iter().map(|n| n.to_string()).collect())
    }

    /// This body with `mark` put in front of the feature of every face name that lacks it, and taken off
    /// every name that has it: a mark that two applications take away again.
    fn names_marked(&self, mark: &str) -> Brep {
        let mut b = self.b.clone();
        b.rename_faces(|n| {
            let feature = match n.feature.strip_prefix(mark) {
                Some(rest) => rest.to_string(),
                None => format!("{mark}{}", n.feature),
            };
            [FaceName { feature, face: n.face.clone() }]
        });
        brep(b)
    }

    /// The faces that carry `name` ("feature.face").
    fn faces_named(&self, name: &str) -> Vec<usize> {
        ::springrep::pick::faces_named(&self.b, name).into_iter().map(|f| f.index()).collect()
    }

    /// The face's loops (outer first), each a list of (edge, reversed).
    fn face_loops(&self, f: usize) -> PyResult<Vec<Vec<(usize, bool)>>> {
        let face = self.b.face(self.face(f)?);
        Ok(face
            .loops
            .iter()
            .map(|l| {
                self.b
                    .lp(*l)
                    .coedges
                    .iter()
                    .map(|c| {
                        let co = self.b.coedge(*c);
                        (co.edge.index(), co.reversed)
                    })
                    .collect()
            })
            .collect())
    }

    fn face_area(&self, f: usize) -> PyResult<f64> {
        Ok(measure::face_area(&self.b, self.face(f)?))
    }

    /// (lowest corner, highest corner) of the face's tight box.
    fn face_bbox(&self, f: usize) -> PyResult<((f64, f64, f64), (f64, f64, f64))> {
        let b = measure::face_bbox(&self.b, self.face(f)?);
        Ok((t3(b.min), t3(b.max)))
    }

    fn face_centroid(&self, f: usize) -> PyResult<(f64, f64, f64)> {
        Ok(t3(measure::face_centroid(&self.b, self.face(f)?)))
    }

    /// The outward unit normal at the surface point nearest p.
    fn face_normal_near(&self, f: usize, p: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
        let face = self.b.face(self.face(f)?);
        let uv = face.surface.project(v3(p)?);
        let n = face.surface.normal(uv.x, uv.y);
        Ok(t3(if face.reversed { n * -1.0 } else { n }))
    }

    // -------------------------------------------------------------------------------------- edges
    /// The edge's curve: {"kind", ...}, or {"kind": "degenerate"} for a pole.
    fn edge_curve<'py>(&self, py: Python<'py>, e: usize) -> PyResult<Bound<'py, PyDict>> {
        let edge = self.b.edge(self.edge(e)?);
        curve_dict(py, edge.curve.as_ref(), edge.range)
    }

    /// Where the plane through `origin` square to `normal` cuts the faces (solid or sheet): [(closed, [(curve
    /// dict, points)])], each curve's pieces in order along it, points every chord within `linear`.
    #[pyo3(signature = (origin, normal, linear = 0.01))]
    #[allow(clippy::type_complexity)]
    fn slice<'py>(
        &self,
        py: Python<'py>,
        origin: &Bound<'py, PyAny>,
        normal: &Bound<'py, PyAny>,
        linear: f64,
    ) -> PyResult<Vec<(bool, Vec<(Bound<'py, PyDict>, Vec<(f64, f64, f64)>)>)>> {
        let (o, n) = (v3(origin)?, v3(normal)?);
        let curves = py.detach(|| measure::slice(&self.b, o, n)).map_err(err)?;
        let opts = MeshOptions::new(linear, 0.2);
        let mut out = Vec::new();
        for c in curves {
            let mut pieces = Vec::new();
            for e in &c.edges {
                let (t0, t1) = e.range;
                let ts = ::springrep::mesh::edge_params(&e.curve, t0, t1, &opts);
                let mut pts: Vec<(f64, f64, f64)> = ts.into_iter().map(|t| t3(e.curve.eval(t))).collect();
                if e.reversed {
                    pts.reverse();
                }
                let d = curve_dict(py, Some(&e.curve), e.range)?;
                d.set_item("reversed", e.reversed)?;
                pieces.push((d, pts));
            }
            out.push((c.closed, pieces));
        }
        Ok(out)
    }

    /// The hidden-line drawing seen along `direction`: (visible polylines, hidden polylines), each chord within
    /// `tolerance` of its curve.
    #[allow(clippy::type_complexity)]
    fn hidden_lines(
        &self,
        py: Python<'_>,
        direction: &Bound<'_, PyAny>,
        tolerance: f64,
    ) -> PyResult<(Vec<Vec<(f64, f64, f64)>>, Vec<Vec<(f64, f64, f64)>>)> {
        let d = v3(direction)?;
        let dr = py.detach(|| ::springrep::draw::hidden_lines(&self.b, d, tolerance)).map_err(err)?;
        let conv = |v: Vec<Vec<Vec3>>| v.into_iter().map(|l| l.into_iter().map(t3).collect()).collect();
        Ok((conv(dr.visible), conv(dr.hidden)))
    }

    /// (start vertex, end vertex).
    fn edge_vertices(&self, e: usize) -> PyResult<(usize, usize)> {
        let edge = self.b.edge(self.edge(e)?);
        Ok((edge.start.index(), edge.end.index()))
    }

    /// The faces the edge bounds (a seam's face twice).
    fn edge_faces(&self, e: usize) -> PyResult<Vec<usize>> {
        let id = self.edge(e)?;
        Ok(self.b.edge_uses(id).iter().map(|c| self.b.coedge_face(*c).index()).collect())
    }

    fn edge_length(&self, e: usize) -> PyResult<f64> {
        Ok(measure::edge_length(&self.b, self.edge(e)?))
    }

    /// The point at parameter t.
    fn edge_eval(&self, e: usize, t: f64) -> PyResult<(f64, f64, f64)> {
        let edge = self.b.edge(self.edge(e)?);
        match &edge.curve {
            Some(c) => Ok(t3(c.eval(t))),
            None => Ok(t3(self.b.vertex(edge.start).point)),
        }
    }

    /// Points along the edge, start to end, within `linear` of it and turning at most `angular`
    /// radians from one to the next.
    #[pyo3(signature = (e, linear, angular = 0.5))]
    fn edge_points(&self, e: usize, linear: f64, angular: f64) -> PyResult<Vec<(f64, f64, f64)>> {
        let edge = self.b.edge(self.edge(e)?);
        match &edge.curve {
            None => Ok(vec![t3(self.b.vertex(edge.start).point)]),
            Some(c) => {
                let ts = ::springrep::mesh::edge_params(c, edge.range.0, edge.range.1, &MeshOptions::new(linear, angular));
                Ok(ts.into_iter().map(|t| t3(c.eval(t))).collect())
            }
        }
    }

    fn vertex_point(&self, v: usize) -> PyResult<(f64, f64, f64)> {
        let id: VertexId = self.b.vertex_ids().nth(v).ok_or_else(|| PyValueError::new_err("no such vertex"))?;
        Ok(t3(self.b.vertex(id).point))
    }

    // -------------------------------------------------------------------------------------- measuring
    fn volume(&self, py: Python<'_>) -> f64 {
        py.detach(|| measure::volume(&self.b))
    }

    fn area(&self, py: Python<'_>) -> f64 {
        py.detach(|| measure::area(&self.b))
    }

    /// (volume, centre of mass, inertia tensor about it).
    fn mass_properties(&self, py: Python<'_>) -> (f64, (f64, f64, f64), [[f64; 3]; 3]) {
        let m = py.detach(|| measure::mass_properties(&self.b));
        (m.volume, t3(m.centre), m.inertia)
    }

    /// (lowest corner, highest corner): the tight box.
    fn bbox(&self, py: Python<'_>) -> ((f64, f64, f64), (f64, f64, f64)) {
        let b = py.detach(|| measure::bbox(&self.b));
        (t3(b.min), t3(b.max))
    }

    /// The checker's issues: none for a valid solid, or for a valid sheet (an arena of open shells, no solids).
    fn check(&self, py: Python<'_>) -> Vec<String> {
        let sheet = self.b.solid_ids().next().is_none() && self.b.face_ids().next().is_some();
        py.detach(|| if sheet { check::check_sheet(&self.b) } else { check::check(&self.b) })
            .into_iter()
            .map(|i| i.message)
            .collect()
    }

    /// The shells' faces, one list per shell: for a sheet, its pieces joined edge to edge.
    fn shell_faces(&self) -> Vec<Vec<usize>> {
        self.b
            .shell_ids()
            .map(|s| self.b.shell(s).faces.iter().map(|f| f.index()).collect())
            .collect()
    }

    /// Where the line through `origin` along `direction` crosses the faces: (t, face), t the signed distance
    /// along the unit direction (behind the origin too), nearest first.
    fn ray_hits(&self, py: Python<'_>, origin: &Bound<'_, PyAny>, direction: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, usize)>> {
        let (o, d) = (v3(origin)?, v3(direction)?);
        let d = d.unit().ok_or_else(|| PyValueError::new_err("the ray has no direction"))?;
        let hits = py
            .detach(|| -> ::springrep::Result<Vec<(f64, usize)>> {
                let r = ::springrep::rays::Rays::new(&self.b)?;
                Ok(r.cast(o, d, (-1e12, 1e12))?.into_iter().map(|h| (h.t, h.face.index())).collect())
            })
            .map_err(err)?;
        let mut hits = hits;
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(hits)
    }

    /// (distance, nearest point) from p to a selection of the arena (see `closest` for kinds).
    #[pyo3(signature = (p, kind="solid", ids=Vec::new()))]
    fn nearest(&self, py: Python<'_>, p: &Bound<'_, PyAny>, kind: &str, ids: Vec<usize>) -> PyResult<(f64, (f64, f64, f64))> {
        let p = v3(p)?;
        let sel = self.selection(kind, &ids)?;
        let c = py
            .detach(|| -> ::springrep::Result<distance::Closest> {
                if kind == "solid" {
                    distance::Nearest::solid(&self.b)?.to(p)
                } else {
                    distance::Nearest::of(&self.b, &sel)?.to(p)
                }
            })
            .map_err(err)?;
        Ok((c.distance, t3(c.on_b)))
    }

    /// (distance, point of this, point of other) at the closest approach of a selection of this arena and one of
    /// other's. Kinds: "solid" (insides counted in: solids that share material are at 0), "boundary", "faces",
    /// "edges", "vertices" (with ids).
    #[pyo3(signature = (other, kind="solid", ids=Vec::new(), other_kind="solid", other_ids=Vec::new()))]
    fn closest(&self, py: Python<'_>, other: &Brep, kind: &str, ids: Vec<usize>, other_kind: &str,
               other_ids: Vec<usize>) -> PyResult<(f64, (f64, f64, f64), (f64, f64, f64))> {
        let (sa, sb) = (self.selection(kind, &ids)?, other.selection(other_kind, &other_ids)?);
        let c = py
            .detach(|| distance::closest(&self.b, &sa, &other.b, &sb))
            .map_err(err)?;
        Ok((c.distance, t3(c.on_a), t3(c.on_b)))
    }

    /// The solid with each face tilted by `angle` radians about the line where it meets the neutral plane
    /// (`frame`'s xy plane), until its outward normal has a component sin(angle) along `pull`.
    fn draft(&self, py: Python<'_>, faces: Vec<usize>, frame: &Frame, pull: &Bound<'_, PyAny>, angle: f64) -> PyResult<Brep> {
        let hinged = faces.iter().map(|&f| Ok((self.face(f)?, frame.f))).collect::<PyResult<Vec<_>>>()?;
        let pull = v3(pull)?;
        let b = py.detach(|| ::springrep::edit::draft_faces(&self.b, &hinged, pull, angle)).map_err(err)?;
        Ok(brep(b))
    }

    /// The point of the face's surface (not bounded by its edges) nearest p.
    fn face_project(&self, f: usize, p: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
        let face = self.b.face(self.face(f)?);
        let uv = face.surface.project(v3(p)?);
        Ok(t3(face.surface.eval(uv.x, uv.y)))
    }

    /// Where a point is: "inside", "on" (the boundary, within the tolerance) or "outside".
    fn side(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<&'static str> {
        let p = v3(p)?;
        let s = py
            .detach(|| -> ::springrep::Result<::springrep::rays::Side> {
                Ok(::springrep::rays::Rays::new(&self.b)?.side(p))
            })
            .map_err(err)?;
        Ok(match s {
            ::springrep::rays::Side::Inside => "inside",
            ::springrep::rays::Side::On => "on",
            ::springrep::rays::Side::Outside => "outside",
        })
    }

    // -------------------------------------------------------------------------------------- moving
    fn transformed(&self, t: &Transform) -> Brep {
        let mut b = self.b.clone();
        b.transform(&t.t);
        brep(b)
    }

    /// The image under the affine map p ↦ m·p + t (a mirror, a scale, a shear).
    fn affine(&self, py: Python<'_>, m: [[f64; 3]; 3], t: &Bound<'_, PyAny>) -> PyResult<Brep> {
        let a = ::springrep::edit::Affine { m, t: v3(t)? };
        Ok(brep(py.detach(|| ::springrep::edit::affine(&self.b, &a)).map_err(err)?))
    }

    /// This and `other` in one arena, side by side and not combined.
    fn joined(&self, other: &Brep) -> Brep {
        let mut b = self.b.clone();
        b.append(&other.b);
        brep(b)
    }

    // -------------------------------------------------------------------------------------- drawing
    /// What a viewer draws: per face (face index, positions f32 bytes, normals f32 bytes, triangles
    /// u32 bytes), the faces within `linear` of the surface.
    #[pyo3(signature = (linear, edge_linear = None))]
    fn display<'py>(
        &self,
        py: Python<'py>,
        linear: f64,
        edge_linear: Option<f64>,
    ) -> PyResult<Vec<(usize, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>> {
        let d = py
            .detach(|| display::display_within(&self.b, linear, edge_linear.unwrap_or(linear)))
            .map_err(err)?;
        let mut out = Vec::with_capacity(d.faces.len());
        for (face, id) in d.faces.iter().zip(d.ids.iter()) {
            let pos: Vec<u8> = face.positions.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
            let nor: Vec<u8> = face.normals.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
            let tri: Vec<u8> = face.triangles.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
            out.push((id.index(), PyBytes::new(py, &pos), PyBytes::new(py, &nor), PyBytes::new(py, &tri)));
        }
        Ok(out)
    }

    /// Every face meshed within `linear` (solids' and sheets' alike, which display does only for solids):
    /// (positions f64 bytes, triangles u32 bytes, [(face index, first triangle, end triangle)]).
    fn tessellate<'py>(
        &self,
        py: Python<'py>,
        linear: f64,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Vec<(usize, usize, usize)>)> {
        let m = py
            .detach(|| ::springrep::mesh::tessellate(&self.b, &MeshOptions::new(linear, display::ANGLE)))
            .map_err(err)?;
        let pos: Vec<u8> = m.positions.iter().flat_map(|p| [p.x, p.y, p.z]).flat_map(|x| x.to_le_bytes()).collect();
        let tri: Vec<u8> = m.triangles.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let faces = m.faces.iter().map(|(f, r)| (f.index(), r.start, r.end)).collect();
        Ok((PyBytes::new(py, &pos), PyBytes::new(py, &tri), faces))
    }

    // -------------------------------------------------------------------------------------- exchange
    /// STEP AP214 text.
    fn to_step(&self, py: Python<'_>, name: &str) -> PyResult<String> {
        py.detach(|| step::write(&self.b, name)).map_err(err)
    }

    /// springrep's own binary encoding (from_bytes reads it back).
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &codec::to_bytes(std::slice::from_ref(&self.b)))
    }

    fn __repr__(&self) -> String {
        format!(
            "Brep({} solids, {} faces, {} edges)",
            self.b.solid_ids().count(),
            self.b.face_count(),
            self.b.edge_ids().count()
        )
    }
}

// ------------------------------------------------------------------------------------------------ functions

#[pyfunction]
fn block(py: Python<'_>, frame: &Frame, size: &Bound<'_, PyAny>, feature: &str) -> PyResult<Brep> {
    let s = v3(size)?;
    Ok(brep(py.detach(|| primitive::block(&frame.f, s, feature)).map_err(err)?))
}

#[pyfunction]
fn cylinder(py: Python<'_>, frame: &Frame, radius: f64, height: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| primitive::cylinder(&frame.f, radius, height, feature)).map_err(err)?))
}

#[pyfunction]
fn sphere(py: Python<'_>, frame: &Frame, radius: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| primitive::sphere(&frame.f, radius, feature)).map_err(err)?))
}

#[pyfunction]
fn cone(py: Python<'_>, frame: &Frame, bottom: f64, top: f64, height: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| primitive::cone(&frame.f, bottom, top, height, feature)).map_err(err)?))
}

#[pyfunction]
fn torus(py: Python<'_>, frame: &Frame, major: f64, minor: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| primitive::torus(&frame.f, major, minor, feature)).map_err(err)?))
}

/// The profile, placed in `frame`, swept along the frame's z by `distance`.
#[pyfunction]
fn extrude(py: Python<'_>, profile: &Profile, frame: &Frame, distance: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| sweep::extrude(&profile.p, &frame.f, distance, feature)).map_err(err)?))
}

/// The profile, placed in `frame`, carried along a path from the frame's origin, starting along its z and staying
/// square to the path. legs: ("line", length), ("arc", radius, angle, axis) — a bend turning toward axis × heading
/// —, ("turn", angle, axis) — a sharp corner filled by turning the profile's outside about it — or
/// ("miter", angle, axis) — a sharp corner between two straight legs, cut on the plane that bisects it.
#[pyfunction]
fn sweep_along(py: Python<'_>, profile: &Profile, frame: &Frame, legs: &Bound<'_, PyList>, feature: &str) -> PyResult<Brep> {
    let mut out = Vec::new();
    for leg in legs.iter() {
        let t = leg.cast::<PyTuple>()?;
        let kind: String = t.get_item(0)?.extract()?;
        out.push(match kind.as_str() {
            "line" => sweep::Leg::Line { length: t.get_item(1)?.extract()? },
            "arc" => sweep::Leg::Arc {
                radius: t.get_item(1)?.extract()?,
                angle: t.get_item(2)?.extract()?,
                axis: v3(&t.get_item(3)?)?,
            },
            "turn" => sweep::Leg::Turn { angle: t.get_item(1)?.extract()?, axis: v3(&t.get_item(2)?)? },
            "miter" => sweep::Leg::Miter { angle: t.get_item(1)?.extract()?, axis: v3(&t.get_item(2)?)? },
            _ => return Err(PyValueError::new_err("a leg is line, arc, turn or miter")),
        });
    }
    Ok(brep(py.detach(|| sweep::along(&profile.p, &frame.f, &out, feature)).map_err(err)?))
}

/// A solid lofted through sections [(profile, frame)] in order: ruled (straight between them) or smooth. Holes
/// are lofted with the hole at their place in the next section. With `apex`, on to that point beyond the last.
#[pyfunction]
#[pyo3(signature = (sections, ruled, feature, apex=None))]
fn loft(py: Python<'_>, sections: Vec<(PyRef<'_, Profile>, PyRef<'_, Frame>)>, ruled: bool, feature: &str,
        apex: Option<&Bound<'_, PyAny>>) -> PyResult<Brep> {
    let secs: Vec<::springrep::loft::Section> =
        sections.iter().map(|(p, f)| ::springrep::loft::Section::new(p.p.clone(), f.f)).collect();
    let apex = apex.map(v3).transpose()?;
    let b = py
        .detach(|| match apex {
            Some(a) => ::springrep::loft::loft_to_point(&secs, a, ruled, feature),
            None => ::springrep::loft::loft(&secs, ruled, feature),
        })
        .map_err(err)?;
    Ok(brep(b))
}

/// The profile, placed in `frame`, turned by `angle` radians about the axis through `origin` along `axis`.
#[pyfunction]
fn revolve(
    py: Python<'_>,
    profile: &Profile,
    frame: &Frame,
    origin: &Bound<'_, PyAny>,
    axis: &Bound<'_, PyAny>,
    angle: f64,
    feature: &str,
) -> PyResult<Brep> {
    let (o, a) = (v3(origin)?, v3(axis)?);
    Ok(brep(py.detach(|| sweep::revolve(&profile.p, &frame.f, o, a, angle, feature)).map_err(err)?))
}

#[pyfunction]
fn union(py: Python<'_>, a: &Brep, b: &Brep) -> PyResult<Brep> {
    Ok(brep(py.detach(|| boolean::union(&a.b, &b.b)).map_err(err)?))
}

#[pyfunction]
fn difference(py: Python<'_>, a: &Brep, b: &Brep) -> PyResult<Brep> {
    Ok(brep(py.detach(|| boolean::difference(&a.b, &b.b)).map_err(err)?))
}

#[pyfunction]
fn intersection(py: Python<'_>, a: &Brep, b: &Brep) -> PyResult<Brep> {
    Ok(brep(py.detach(|| boolean::intersection(&a.b, &b.b)).map_err(err)?))
}

#[pyfunction]
fn union_all(py: Python<'_>, parts: Vec<PyRef<'_, Brep>>) -> PyResult<Brep> {
    let refs: Vec<&SBrep> = parts.iter().map(|p| &p.b).collect();
    Ok(brep(py.detach(|| boolean::union_all(&refs)).map_err(err)?))
}

/// The edges (indices) rounded to `radius`; the new faces are named "feature.round_<i>".
#[pyfunction]
fn fillet_edges(py: Python<'_>, body: &Brep, edges: Vec<usize>, radius: f64, feature: &str) -> PyResult<Brep> {
    let es: Vec<EdgeId> = edges.into_iter().map(|e| body.edge(e)).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| blend::fillet_edges(&body.b, &es, radius, feature)).map_err(err)?))
}

/// Each edge (index) rounded at its own radius: [(edge, radius)].
#[pyfunction]
fn fillet_radii(py: Python<'_>, body: &Brep, edges: Vec<(usize, f64)>, feature: &str) -> PyResult<Brep> {
    let es: Vec<(EdgeId, f64)> = edges.into_iter().map(|(e, r)| Ok((body.edge(e)?, r))).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| blend::fillet_radii(&body.b, &es, feature)).map_err(err)?))
}

/// The chain of edge `edge` rounded with a radius running evenly from `r_from` at the end nearest `start` to
/// `r_to` at the other.
#[pyfunction]
fn fillet_variable(py: Python<'_>, body: &Brep, edge: usize, start: &Bound<'_, PyAny>, r_from: f64, r_to: f64,
                   feature: &str) -> PyResult<Brep> {
    let e = body.edge(edge)?;
    let p = v3(start)?;
    Ok(brep(py.detach(|| blend::fillet_variable(&body.b, e, p, r_from, r_to, feature)).map_err(err)?))
}

/// The edges (indices) bevelled by `distance` on both faces; new faces "feature.bevel_<i>".
#[pyfunction]
fn chamfer_edges(py: Python<'_>, body: &Brep, edges: Vec<usize>, distance: f64, feature: &str) -> PyResult<Brep> {
    let es: Vec<EdgeId> = edges.into_iter().map(|e| body.edge(e)).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| blend::chamfer_edges(&body.b, &es, distance, feature)).map_err(err)?))
}

/// The edge bevelled `along_first` back on face `first`'s side and `along_other` on the other face's.
#[pyfunction]
fn chamfer_two(py: Python<'_>, body: &Brep, edge: usize, first: usize, along_first: f64, along_other: f64, feature: &str) -> PyResult<Brep> {
    let (e, f) = (body.edge(edge)?, body.face(first)?);
    Ok(brep(py.detach(|| blend::chamfer_two_edges(&body.b, e, f, along_first, along_other, feature)).map_err(err)?))
}

/// The edge bevelled `distance` back on face `first`'s side, the bevel leaving that face at `angle` radians.
#[pyfunction]
fn chamfer_angle(py: Python<'_>, body: &Brep, edge: usize, first: usize, distance: f64, angle: f64, feature: &str) -> PyResult<Brep> {
    let (e, f) = (body.edge(edge)?, body.face(first)?);
    Ok(brep(py.detach(|| blend::chamfer_distance_angle(&body.b, e, f, distance, angle, feature)).map_err(err)?))
}

/// The solid hollowed to a wall `thickness` thick, open through the faces `open` (indices); the wall inside the
/// solid, or outside it when `outward`. The cavity's faces are named "feature.inner".
#[pyfunction]
#[pyo3(signature = (body, open, thickness, feature, outward = false))]
fn shell(py: Python<'_>, body: &Brep, open: Vec<usize>, thickness: f64, feature: &str, outward: bool) -> PyResult<Brep> {
    let fs: Vec<FaceId> = open.into_iter().map(|f| body.face(f)).collect::<PyResult<_>>()?;
    let wall = if outward { ::springrep::edit::Wall::Outward } else { ::springrep::edit::Wall::Inward };
    Ok(brep(py.detach(|| ::springrep::edit::shell(&body.b, &fs, thickness, wall, feature)).map_err(err)?))
}

/// Glued parts: the solids `parts` with their faces cut where they lie on each other, gathered in one arena in
/// order, the separate imprinted parts, and each contact as (face, face, [(edge, edge)]) in that arena's indices,
/// the earlier part's face first. Parts that share material are an error.
#[pyfunction]
fn imprint(py: Python<'_>, parts: Vec<PyRef<'_, Brep>>) -> PyResult<(Brep, Vec<Brep>, Vec<(usize, usize, Vec<(usize, usize)>)>)> {
    let bs: Vec<SBrep> = parts.iter().map(|p| p.b.clone()).collect();
    let imp = py
        .detach(|| {
            let refs: Vec<&SBrep> = bs.iter().collect();
            boolean::imprint(&refs, boolean::Glue::Off)
        })
        .map_err(err)?;
    let mut all = SBrep::new();
    let mut offs = Vec::with_capacity(imp.parts.len());
    for p in &imp.parts {
        offs.push((all.face_ids().count(), all.edge_ids().count()));
        all.append(p);
    }
    let contacts = imp
        .contacts
        .iter()
        .map(|c| {
            let ((pa, fa), (pb, fb)) = (c.a, c.b);
            let edges = c.edges.iter().map(|(ea, eb)| (ea.index() + offs[pa].1, eb.index() + offs[pb].1)).collect();
            (fa.index() + offs[pa].0, fb.index() + offs[pb].0, edges)
        })
        .collect();
    Ok((brep(all), imp.parts.into_iter().map(brep).collect(), contacts))
}

// ------------------------------------------------------------------------------------------------ sheets
fn run(segs: &Bound<'_, PyList>) -> PyResult<Vec<NamedSegment>> {
    segs.iter().enumerate().map(|(i, s)| segment(&s, i)).collect()
}

/// A sheet: the run of segments (as a profile loop takes them, joined end to end, closed or open), placed in
/// `frame`, swept along the frame's z by `distance`, without caps.
#[pyfunction]
fn sheet_extrude(py: Python<'_>, segments: &Bound<'_, PyList>, frame: &Frame, distance: f64, feature: &str) -> PyResult<Brep> {
    let r = run(segments)?;
    Ok(brep(py.detach(|| ::springrep::sheet::extrude(&r, &frame.f, distance, feature)).map_err(err)?))
}

/// A sheet: the run of segments, placed in `frame`, turned by `angle` radians about the axis through `origin`
/// along `axis` (in the sketch plane, not crossing the run).
#[pyfunction]
fn sheet_revolve(
    py: Python<'_>,
    segments: &Bound<'_, PyList>,
    frame: &Frame,
    origin: &Bound<'_, PyAny>,
    axis: &Bound<'_, PyAny>,
    angle: f64,
    feature: &str,
) -> PyResult<Brep> {
    let r = run(segments)?;
    let (o, a) = (v3(origin)?, v3(axis)?);
    Ok(brep(py.detach(|| ::springrep::sheet::revolve(&r, &frame.f, o, a, angle, feature)).map_err(err)?))
}

/// A sheet of copies of faces of `body` (indices), keeping their surfaces, normals and names; faces that share
/// an edge in the body share it in the sheet. Face i of the sheet copies faces[i].
#[pyfunction]
fn sheet_from_faces(py: Python<'_>, body: &Brep, faces: Vec<usize>) -> PyResult<Brep> {
    let fs: Vec<FaceId> = faces.into_iter().map(|f| body.face(f)).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| ::springrep::sheet::from_faces(&body.b, &fs)).map_err(err)?))
}

/// A sheet like sheet_from_faces of faces of several bodies [(body, face)], joining whole edges whose ends meet
/// within `tolerance`.
#[pyfunction]
#[pyo3(signature = (faces, tolerance = None))]
fn sheet_from_faces_of(py: Python<'_>, faces: Vec<(PyRef<'_, Brep>, usize)>, tolerance: Option<f64>) -> PyResult<Brep> {
    let ids: Vec<FaceId> = faces.iter().map(|(b, f)| b.face(*f)).collect::<PyResult<_>>()?;
    let pairs: Vec<(&SBrep, FaceId)> = faces.iter().zip(ids).map(|((b, _), f)| (&b.b, f)).collect();
    Ok(brep(py.detach(|| ::springrep::sheet::from_faces_of(&pairs, tolerance)).map_err(err)?))
}

/// The sheet turned over: its front is the side that was its back.
#[pyfunction]
fn sheet_flipped(py: Python<'_>, sheet: &Brep) -> PyResult<Brep> {
    Ok(brep(py.detach(|| ::springrep::sheet::flipped(&sheet.b)).map_err(err)?))
}

/// The solid the sheet sweeps moving from `back` behind it to `front` in front of it along its normals (each at
/// least zero); creases closed sharp, or rounded when `rounded`. Walls are "feature.side", rounds "feature.round".
#[pyfunction]
#[pyo3(signature = (sheet, front, back, feature, rounded = false))]
fn thicken(py: Python<'_>, sheet: &Brep, front: f64, back: f64, feature: &str, rounded: bool) -> PyResult<Brep> {
    let c = if rounded { ::springrep::sheet::Corners::Rounded } else { ::springrep::sheet::Corners::Sharp };
    Ok(brep(py.detach(|| ::springrep::sheet::thicken(&sheet.b, front, back, c, feature)).map_err(err)?))
}

/// The sheet moved `distance` along its normals (against them when negative), keeping its front.
#[pyfunction]
fn sheet_offset(py: Python<'_>, sheet: &Brep, distance: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| ::springrep::sheet::offset(&sheet.b, distance, feature)).map_err(err)?))
}

/// The solids of a STEP file, its faces named "feature.<n>".
#[pyfunction]
fn read_step(py: Python<'_>, text: &[u8], feature: &str) -> PyResult<Brep> {
    let t = text.to_vec();
    Ok(brep(py.detach(|| step::read_part(&t, feature)).map_err(err)?))
}

/// The solids of a STEP file, each on its own: [(brep, product name or None, the names of the uses placing it
/// from the root down, colour or None, [(face, colour)])], faces named "feature.<n>".
#[pyfunction]
#[allow(clippy::type_complexity)]
fn read_step_parts(py: Python<'_>, text: &[u8], feature: &str)
    -> PyResult<Vec<(Brep, Option<String>, Vec<String>, Option<(f64, f64, f64)>, Vec<(usize, (f64, f64, f64))>)>> {
    let t = text.to_vec();
    let feature = feature.to_string();
    let imp = py.detach(move || step::read(&t, &feature)).map_err(err)?;
    let mut by_source: std::collections::HashMap<u64, [f64; 3]> = std::collections::HashMap::new();
    for (f, c) in &imp.face_colours {
        let src = imp.face_sources.get(f.index()).copied().unwrap_or(0);
        if src != 0 {
            by_source.insert(src, *c);
        }
    }
    let mut out = Vec::new();
    for (k, body) in imp.bodies.iter().enumerate() {
        let (part, sources) = imp.body(k);
        let faces: Vec<(usize, (f64, f64, f64))> = sources
            .iter()
            .enumerate()
            .filter_map(|(i, src)| by_source.get(src).map(|c| (i, (c[0], c[1], c[2]))))
            .collect();
        out.push((brep(part), body.name.clone(), body.instance.clone(), body.colour.map(|c| (c[0], c[1], c[2])), faces));
    }
    Ok(out)
}

/// An assembly as STEP text: parts [(brep, name, colour or None)] and instances [(name, part, rotation rows,
/// translation)], each a rigid placement of its part.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn write_step_assembly(py: Python<'_>, name: &str, parts: Vec<(PyRef<'_, Brep>, String, Option<(f64, f64, f64)>)>,
                       instances: Vec<(String, usize, [[f64; 3]; 3], (f64, f64, f64))>) -> PyResult<String> {
    let ps: Vec<step::Part> = parts
        .iter()
        .map(|(b, n, c)| step::Part::new(n.as_str(), &b.b, c.map(|c| [c.0, c.1, c.2])))
        .collect();
    let mut ins = Vec::new();
    for (n, k, r, t) in &instances {
        let at = STransform::rigid(*r, Vec3::new(t.0, t.1, t.2)).map_err(err)?;
        ins.push(step::Instance::new(n.as_str(), *k, at));
    }
    let _ = py;
    step::write_assembly(name, &ps, &ins).map_err(err)
}

/// `body` cut by the plane through `origin` square to `normal`: (the part on the normal's side, the other part).
#[pyfunction]
fn split(py: Python<'_>, body: &Brep, origin: &Bound<'_, PyAny>, normal: &Bound<'_, PyAny>) -> PyResult<(Brep, Brep)> {
    let (o, n) = (v3(origin)?, v3(normal)?);
    let (a, b) = py.detach(|| boolean::split(&body.b, o, n)).map_err(err)?;
    Ok((brep(a), brep(b)))
}

/// The solid grown (distance > 0) or shrunk (< 0) by `distance` all round.
#[pyfunction]
fn offset(py: Python<'_>, body: &Brep, distance: f64, feature: &str) -> PyResult<Brep> {
    Ok(brep(py.detach(|| ::springrep::edit::offset(&body.b, distance, feature)).map_err(err)?))
}

/// The solid with each face of [(face, distance)] moved that far along its outward normal.
#[pyfunction]
fn offset_faces(py: Python<'_>, body: &Brep, by: Vec<(usize, f64)>) -> PyResult<Brep> {
    #[allow(clippy::disallowed_types)]
    let mut m = std::collections::HashMap::new();
    for (f, d) in by {
        m.insert(body.face(f)?, d);
    }
    Ok(brep(py.detach(|| ::springrep::edit::offset_faces(&body.b, &m)).map_err(err)?))
}

/// The solid with `faces` taken out and the gap closed by the faces round it, run on until they meet.
#[pyfunction]
fn delete_faces(py: Python<'_>, body: &Brep, faces: Vec<usize>) -> PyResult<Brep> {
    let fs: Vec<FaceId> = faces.into_iter().map(|f| body.face(f)).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| ::springrep::edit::delete_faces(&body.b, &fs)).map_err(err)?))
}

/// `profile` on `frame` screwed about the axis through `origin` along `axis`, rising `rise` mm a radian
/// (sign 1 right-handed, -1 left), through `angle` radians.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn helix(
    py: Python<'_>,
    profile: &Profile,
    frame: &Frame,
    origin: &Bound<'_, PyAny>,
    axis: &Bound<'_, PyAny>,
    rise: f64,
    sign: f64,
    angle: f64,
    feature: &str,
) -> PyResult<Brep> {
    let screw = sweep::Helix { origin: v3(origin)?, axis: v3(axis)?, rise, sign };
    Ok(brep(py.detach(|| sweep::helix(&profile.p, &frame.f, &screw, angle, feature)).map_err(err)?))
}

/// A span from Python: ("edge", brep, edge, reversed), ("line", a, b) or ("arc", centre, normal, x direction,
/// radius, a0, a1) (angles in radians; a1 < a0 runs backwards).
fn span_of(sp: &Bound<'_, PyAny>) -> PyResult<::springrep::sew::Span> {
    use ::springrep::sew::Span;
    let t = sp.cast::<PyTuple>()?;
    let kind: String = t.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "edge" => {
            let item = t.get_item(1)?;
            let b = item.cast::<Brep>()?.borrow();
            let e: usize = t.get_item(2)?.extract()?;
            let rev: bool = t.get_item(3)?.extract()?;
            let edge = b.b.edge(b.edge(e)?);
            let c = edge.curve.clone().ok_or_else(|| PyValueError::new_err("a span can't run along a point"))?;
            let (t0, t1) = edge.range;
            if rev { Span::new(c, t1, t0) } else { Span::new(c, t0, t1) }
        }
        "line" => Span::line(v3(&t.get_item(1)?)?, v3(&t.get_item(2)?)?).map_err(err)?,
        "arc" => {
            let f = SFrame::new(v3(&t.get_item(1)?)?, v3(&t.get_item(2)?)?, v3(&t.get_item(3)?)?).map_err(err)?;
            let circle = ::springrep::geom::Circle { frame: f, radius: t.get_item(4)?.extract()? };
            Span::new(Curve::Circle(circle), t.get_item(5)?.extract()?, t.get_item(6)?.extract()?)
        }
        _ => return Err(PyValueError::new_err("a span is edge, line or arc")),
    })
}

/// A sheet filling a closed loop of spans (see span_of).
#[pyfunction]
fn fill(py: Python<'_>, spans: &Bound<'_, PyList>, feature: &str) -> PyResult<Brep> {
    let out: Vec<_> = spans.iter().map(|sp| span_of(&sp)).collect::<PyResult<_>>()?;
    Ok(brep(py.detach(|| ::springrep::sheet::fill(&out, feature)).map_err(err)?))
}

/// The solid closed by faces of breps [(brep, face)] and flat caps, each a list of loops of spans (outer loop
/// first; see span_of), sewn where their edges meet within `tolerance`.
#[pyfunction]
fn sew_solid(py: Python<'_>, faces: Vec<(PyRef<'_, Brep>, usize)>, caps: &Bound<'_, PyList>, tolerance: f64,
             feature: &str) -> PyResult<Brep> {
    use ::springrep::sew::{Piece, Span};
    let mut pieces = Vec::new();
    for (k, (b, f)) in faces.iter().enumerate() {
        let face = b.b.face(b.face(*f)?);
        let mut loops = Vec::new();
        for l in &face.loops {
            let mut spans = Vec::new();
            for c in &b.b.lp(*l).coedges {
                let co = b.b.coedge(*c);
                let edge = b.b.edge(co.edge);
                let Some(curve) = edge.curve.clone() else { continue };
                let (t0, t1) = edge.range;
                spans.push(if co.reversed { Span::new(curve, t1, t0) } else { Span::new(curve, t0, t1) });
            }
            loops.push(spans);
        }
        pieces.push(Piece::bounded(face.surface.clone(), loops, &format!("f{k}")));
    }
    for (k, cap) in caps.iter().enumerate() {
        let mut loops = Vec::new();
        for l in cap.cast::<PyList>()?.iter() {
            loops.push(l.cast::<PyList>()?.iter().map(|sp| span_of(&sp)).collect::<PyResult<Vec<_>>>()?);
        }
        pieces.push(Piece::planar(loops, &format!("cap{k}")).map_err(err)?);
    }
    Ok(brep(py.detach(|| ::springrep::sew::sew(&pieces, tolerance, feature)).map_err(err)?))
}

/// Several breps in springrep's own binary encoding, kept apart (from_bytes gives them back in order).
#[pyfunction]
fn to_bytes_all<'py>(py: Python<'py>, breps: Vec<PyRef<'py, Brep>>) -> Bound<'py, PyBytes> {
    let v: Vec<_> = breps.iter().map(|b| b.b.clone()).collect();
    PyBytes::new(py, &codec::to_bytes(&v))
}

/// The solids to_bytes encoded.
#[pyfunction]
fn from_bytes(data: &[u8]) -> PyResult<Vec<Brep>> {
    codec::from_bytes(data)
        .map(|v| v.into_iter().map(brep).collect())
        .ok_or_else(|| SpringrepError::new_err("not springrep's encoding"))
}

#[pymodule(name = "springrep_py")]
fn springrep_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("VERSION", ::springrep::VERSION)?;
    m.add("SpringrepError", m.py().get_type::<SpringrepError>())?;
    m.add_class::<Frame>()?;
    m.add_class::<Transform>()?;
    m.add_class::<Profile>()?;
    m.add_class::<Region>()?;
    m.add_class::<Brep>()?;
    for f in [
        wrap_pyfunction!(block, m)?,
        wrap_pyfunction!(cylinder, m)?,
        wrap_pyfunction!(sphere, m)?,
        wrap_pyfunction!(cone, m)?,
        wrap_pyfunction!(torus, m)?,
        wrap_pyfunction!(extrude, m)?,
        wrap_pyfunction!(revolve, m)?,
        wrap_pyfunction!(sweep_along, m)?,
        wrap_pyfunction!(loft, m)?,
        wrap_pyfunction!(union, m)?,
        wrap_pyfunction!(difference, m)?,
        wrap_pyfunction!(intersection, m)?,
        wrap_pyfunction!(union_all, m)?,
        wrap_pyfunction!(fillet_edges, m)?,
        wrap_pyfunction!(fillet_radii, m)?,
        wrap_pyfunction!(fillet_variable, m)?,
        wrap_pyfunction!(chamfer_edges, m)?,
        wrap_pyfunction!(imprint, m)?,
        wrap_pyfunction!(chamfer_two, m)?,
        wrap_pyfunction!(chamfer_angle, m)?,
        wrap_pyfunction!(shell, m)?,
        wrap_pyfunction!(read_step, m)?,
        wrap_pyfunction!(sheet_extrude, m)?,
        wrap_pyfunction!(sheet_revolve, m)?,
        wrap_pyfunction!(sheet_from_faces, m)?,
        wrap_pyfunction!(sheet_from_faces_of, m)?,
        wrap_pyfunction!(sheet_flipped, m)?,
        wrap_pyfunction!(thicken, m)?,
        wrap_pyfunction!(sheet_offset, m)?,
        wrap_pyfunction!(from_bytes, m)?,
        wrap_pyfunction!(to_bytes_all, m)?,
        wrap_pyfunction!(split, m)?,
        wrap_pyfunction!(offset, m)?,
        wrap_pyfunction!(offset_faces, m)?,
        wrap_pyfunction!(delete_faces, m)?,
        wrap_pyfunction!(helix, m)?,
        wrap_pyfunction!(fill, m)?,
        wrap_pyfunction!(read_step_parts, m)?,
        wrap_pyfunction!(write_step_assembly, m)?,
        wrap_pyfunction!(sew_solid, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
