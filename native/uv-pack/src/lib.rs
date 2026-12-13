//! UV rasterization for SAM's CPU texture and normal bakers.
//! Keep source triangle order inside each strip so shared edges and overlapping
//! UVs have exactly the same owner as the sequential NumPy rasterizer.
#![forbid(unsafe_code)]

use bin_packing::one_d::{CutDemand1D, OneDAlgorithm, OneDOptions, OneDProblem, Stock1D, solve_1d};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

const ROWS: usize = 32;
const MAX_SIZE: usize = 8192;
type Vec3 = [f32; 3];

struct Triangle {
    uv: [[f32; 2]; 3],
    positions: [Vec3; 3],
    normals: [Vec3; 3],
    lo: [usize; 2],
    hi: [usize; 2],
    denom: f32,
    id: i32,
}

#[derive(Default)]
struct Strip {
    faces: Vec<usize>,
    cost: u64,
}

// Budget by bounding-box pixel tests plus a fixed charge per face. The solver
// minimizes bins at the mean worker load. Fold any extra bin into the lightest
// worker instead of exceeding the requested thread count.
fn pack(strips: &[Strip], workers: usize) -> Result<Vec<usize>, String> {
    if workers == 1 {
        return Ok(vec![0; strips.len()]);
    }
    let total = strips.iter().map(|s| s.cost).sum::<u64>();
    let unit = total.div_ceil(1 << 28).max(1);
    let demands: Vec<_> = strips
        .iter()
        .enumerate()
        .map(|(i, s)| CutDemand1D {
            name: i.to_string(),
            length: s.cost.div_ceil(unit).max(1) as u32,
            quantity: 1,
        })
        .collect();
    let capacity = demands
        .iter()
        .map(|d| d.length)
        .sum::<u32>()
        .div_ceil(workers as u32)
        .max(demands.iter().map(|d| d.length).max().unwrap_or(1));
    let stock = vec![Stock1D {
        name: "worker".into(),
        length: capacity,
        kerf: 0,
        trim: 0,
        cost: 1.0,
        available: None,
    }];
    let plan = solve_1d(
        OneDProblem { stock, demands },
        OneDOptions {
            algorithm: OneDAlgorithm::BestFitDecreasing,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut loads = vec![0u64; workers];
    let mut owners = vec![usize::MAX; strips.len()];
    for layout in plan.layouts {
        let worker = loads
            .iter()
            .enumerate()
            .min_by_key(|(_, cost)| **cost)
            .unwrap()
            .0;
        for cut in layout.cuts {
            let i = cut.name.parse::<usize>().map_err(|e| e.to_string())?;
            owners[i] = worker;
            loads[worker] += strips[i].cost;
        }
    }
    if owners.contains(&usize::MAX) {
        return Err("incomplete strip assignment".into());
    }
    Ok(owners)
}

struct Output<'a> {
    start: usize,
    positions: &'a mut [Vec3],
    normals: &'a mut [Vec3],
    ids: &'a mut [i32],
}

fn interpolate(v: &[Vec3; 3], a: f32, b: f32, c: f32) -> Vec3 {
    // Same accumulation order as float32 matmul on Apple Silicon.
    std::array::from_fn(|j| c.mul_add(v[2][j], b.mul_add(v[1][j], a * v[0][j])))
}

fn draw(t: &Triangle, out: &mut Output<'_>, size: usize) {
    let [[x0, y0], [x1, y1], [x2, y2]] = t.uv;
    let end = out.start + out.ids.len() / size;
    for y in t.lo[1].max(out.start)..(t.hi[1] + 1).min(end) {
        let dy = y as f32 + 0.5 - y2;
        for x in t.lo[0]..=t.hi[0] {
            let dx = x as f32 + 0.5 - x2;
            let a = ((y1 - y2) * dx + (x2 - x1) * dy) / t.denom;
            let b = ((y2 - y0) * dx + (x0 - x2) * dy) / t.denom;
            let c = 1.0 - a - b;
            if a >= -1e-5 && b >= -1e-5 && c >= -1e-5 {
                let i = (y - out.start) * size + x;
                out.positions[i] = interpolate(&t.positions, a, b, c);
                out.normals[i] = interpolate(&t.normals, a, b, c);
                out.ids[i] = t.id;
            }
        }
    }
}

type Raster<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i32>>,
);

#[pyfunction]
#[pyo3(signature = (vertices, faces, uvs, normals, size, workers, *, packed=true))]
#[allow(clippy::too_many_arguments)]
fn rasterize<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f32>,
    faces: PyReadonlyArray2<'py, i64>,
    uvs: PyReadonlyArray2<'py, f32>,
    normals: PyReadonlyArray2<'py, f32>,
    size: usize,
    workers: usize,
    packed: bool,
) -> PyResult<Raster<'py>> {
    let n = vertices.shape()[0];
    if !(1..=MAX_SIZE).contains(&size)
        || !(1..=32).contains(&workers)
        || vertices.shape() != [n, 3]
        || normals.shape() != [n, 3]
        || uvs.shape() != [n, 2]
        || faces.shape()[1] != 3
        || faces.shape()[0] > i32::MAX as usize
        || !vertices.is_c_contiguous()
        || !normals.is_c_contiguous()
        || !uvs.is_c_contiguous()
        || !faces.is_c_contiguous()
    {
        return Err(PyValueError::new_err(
            "invalid UV raster dimensions or strides",
        ));
    }
    let vertices = vertices.as_slice()?.as_chunks::<3>().0;
    let normals = normals.as_slice()?.as_chunks::<3>().0;
    let uv = uvs.as_slice()?.as_chunks::<2>().0;
    let faces = faces.as_slice()?.as_chunks::<3>().0;
    if uv.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(PyValueError::new_err("expected finite normalized UVs"));
    }
    let mut strips: Vec<Strip> = (0..size.div_ceil(ROWS)).map(|_| Strip::default()).collect();
    let mut triangles = Vec::with_capacity(faces.len());
    for (id, face) in faces.iter().enumerate() {
        if face.iter().any(|&i| i < 0 || i as usize >= n) {
            return Err(PyValueError::new_err("UV triangle index out of range"));
        }
        let coords = face.map(|i| uv[i as usize].map(|x| x * (size - 1) as f32));
        let [[x0, y0], [x1, y1], [x2, y2]] = coords;
        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (denom as f64).abs() < 1e-10 {
            continue;
        }
        let lo = [x0.min(x1).min(x2) as usize, y0.min(y1).min(y2) as usize];
        let hi = [
            x0.max(x1).max(x2).ceil() as usize,
            y0.max(y1).max(y2).ceil() as usize,
        ];
        for (offset, strip) in strips[lo[1] / ROWS..=hi[1] / ROWS].iter_mut().enumerate() {
            let y = (lo[1] / ROWS + offset) * ROWS;
            let rows = (hi[1] + 1).min(y + ROWS) - lo[1].max(y);
            strip.cost += (rows * (hi[0] + 1 - lo[0]) + 16) as u64;
            strip.faces.push(triangles.len());
        }
        triangles.push(Triangle {
            uv: coords,
            positions: face.map(|i| vertices[i as usize]),
            normals: face.map(|i| normals[i as usize]),
            lo,
            hi,
            denom,
            id: id as i32,
        });
    }
    let workers = workers.min(strips.len());
    let owners = if packed {
        pack(&strips, workers).map_err(PyValueError::new_err)?
    } else {
        // Equal-height control for measuring the solver independently of Rust.
        (0..strips.len())
            .map(|i| i * workers / strips.len())
            .collect()
    };
    let count = size * size;
    let mut positions = vec![[0.; 3]; count];
    let mut low = vec![[0.; 3]; count];
    let mut ids = vec![-1; count];
    let mut jobs: Vec<Vec<_>> = (0..workers).map(|_| Vec::new()).collect();
    let len = size * ROWS;
    for (i, ((p, n), f)) in positions
        .chunks_mut(len)
        .zip(low.chunks_mut(len))
        .zip(ids.chunks_mut(len))
        .enumerate()
    {
        jobs[owners[i]].push((
            &strips[i],
            Output {
                start: i * ROWS,
                positions: p,
                normals: n,
                ids: f,
            },
        ));
    }
    py.detach(|| {
        std::thread::scope(|scope| {
            let triangles = &triangles;
            for job in jobs {
                scope.spawn(move || {
                    for (strip, mut out) in job {
                        for &idx in &strip.faces {
                            draw(&triangles[idx], &mut out, size);
                        }
                    }
                });
            }
        })
    });
    let array = |v: Vec<Vec3>| {
        Array2::from_shape_vec((count, 3), v.into_flattened())
            .unwrap()
            .into_pyarray(py)
    };
    Ok((array(positions), array(low), ids.into_pyarray(py)))
}

fn root(parent: &mut [i32], mut i: usize) -> usize {
    while i != parent[i] as usize {
        parent[i] = parent[parent[i] as usize];
        i = parent[i] as usize;
    }
    i
}

/// Label each edge-connected face set by its first triangle, the same label
/// obtained by iterating minimum-label propagation to convergence in utils3d.
#[pyfunction]
fn component_labels<'py>(
    py: Python<'py>,
    faces: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    if faces.shape()[1] != 3 || faces.shape()[0] > i32::MAX as usize || !faces.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous triangles"));
    }
    let faces = faces.as_slice()?.as_chunks::<3>().0;
    let mut parent: Vec<_> = (0..faces.len() as i32).collect();
    let mut edges = std::collections::HashMap::with_capacity(faces.len() * 2);
    for (i, &[a, b, c]) in faces.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let other = *edges.entry((u.min(v), u.max(v))).or_insert(i);
            if other != i {
                let x = root(&mut parent, i);
                let y = root(&mut parent, other);
                parent[x.max(y)] = x.min(y) as i32;
            }
        }
    }
    for i in 0..parent.len() {
        parent[i] = root(&mut parent, i) as i32;
    }
    Ok(parent.into_pyarray(py))
}

#[pymodule]
fn _sam3d_uv_pack(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(component_labels, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uneven_strips_fill_two_workers_exactly() {
        let strips = [9, 8, 2, 1].map(|cost| Strip {
            cost,
            ..Default::default()
        });
        let owners = pack(&strips, 2).unwrap();
        let mut totals = [0, 0];
        for (strip, owner) in strips.iter().zip(owners) {
            totals[owner] += strip.cost;
        }
        assert_eq!(totals, [10, 10]);
    }

    #[test]
    fn excess_bins_and_empty_strips_stay_within_thread_budget() {
        for weights in [[7, 7, 7, 0], [0; 4], [u32::MAX as u64; 4]] {
            let strips = weights.map(|cost| Strip {
                cost,
                ..Default::default()
            });
            let owners = pack(&strips, 2).unwrap();
            assert_eq!(owners.len(), strips.len());
            assert!(owners.iter().all(|&owner| owner < 2));
        }
    }
}
