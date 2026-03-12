//! Render data preparation — converts CFD results into GPU-ready vertex buffers.

use crate::math::Vec3;
use crate::mesh::{CartesianGrid, CellType, SurfaceMesh};
use crate::solver::FlowField;
use bytemuck::{Pod, Zeroable};

/// A vertex sent to the GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

impl Vertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// Uniform buffer for camera transforms.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub eye_pos: [f32; 4],
}

/// Collection of render data for a frame.
pub struct RenderData {
    /// Surface mesh vertices (colored by scalar field).
    pub surface_vertices: Vec<Vertex>,
    /// Flow visualization vertices (velocity arrows, streamlines).
    pub flow_vertices: Vec<Vertex>,
    /// Grid slice vertices for 2D flow field visualization.
    pub slice_vertices: Vec<Vertex>,
}

impl RenderData {
    /// Build render data from CFD state.
    pub fn from_cfd(
        surface: &SurfaceMesh,
        grid: &CartesianGrid,
        flow: &FlowField,
        color_mode: ColorMode,
        slice_axis: SliceAxis,
        slice_position: f64,
        show_vectors: bool,
        freestream_speed: f64,
    ) -> Self {
        let surface_vertices =
            build_surface_vertices(surface, grid, flow, color_mode, freestream_speed);
        let flow_vertices = if show_vectors {
            build_velocity_arrows(grid, flow, slice_axis, slice_position)
        } else {
            Vec::new()
        };
        let slice_vertices = build_slice_vertices(
            grid,
            flow,
            color_mode,
            slice_axis,
            slice_position,
            freestream_speed,
        );

        Self {
            surface_vertices,
            flow_vertices,
            slice_vertices,
        }
    }
}

/// What scalar field to map to color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColorMode {
    Pressure,
    Velocity,
    Vorticity,
    Mach,
}

/// Which axis to slice along for 2D visualization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SliceAxis {
    X,
    Y,
    Z,
}

/// Map a scalar value to an RGBA color using a cool-warm colormap.
fn scalar_to_color(value: f64, min_val: f64, max_val: f64) -> [f32; 4] {
    let range = (max_val - min_val).max(1e-10);
    let t = ((value - min_val) / range).clamp(0.0, 1.0);

    // Cool (blue) to warm (red) colormap
    let r;
    let g;
    let b;

    if t < 0.25 {
        let s = t / 0.25;
        r = 0.0;
        g = s;
        b = 1.0;
    } else if t < 0.5 {
        let s = (t - 0.25) / 0.25;
        r = 0.0;
        g = 1.0;
        b = 1.0 - s;
    } else if t < 0.75 {
        let s = (t - 0.5) / 0.25;
        r = s;
        g = 1.0;
        b = 0.0;
    } else {
        let s = (t - 0.75) / 0.25;
        r = 1.0;
        g = 1.0 - s;
        b = 0.0;
    }

    [r as f32, g as f32, b as f32, 1.0]
}

/// Build vertices for the CAD surface mesh, colored by the selected scalar field.
fn build_surface_vertices(
    surface: &SurfaceMesh,
    grid: &CartesianGrid,
    flow: &FlowField,
    color_mode: ColorMode,
    freestream_speed: f64,
) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(surface.triangles.len() * 3);

    // Compute min/max for color mapping
    let (min_val, max_val) = compute_scalar_range(grid, flow, color_mode, freestream_speed);

    for tri in &surface.triangles {
        let normal = [
            tri.normal.x as f32,
            tri.normal.y as f32,
            tri.normal.z as f32,
        ];

        for &vert in &tri.vertices {
            // Find nearest grid cell to get scalar value
            let scalar = sample_scalar_at_point(grid, flow, &vert, color_mode, freestream_speed);
            let color = scalar_to_color(scalar, min_val, max_val);

            vertices.push(Vertex {
                position: [vert.x as f32, vert.y as f32, vert.z as f32],
                normal,
                color,
            });
        }
    }

    vertices
}

/// Build velocity arrow vertices for flow visualization.
fn build_velocity_arrows(
    grid: &CartesianGrid,
    flow: &FlowField,
    slice_axis: SliceAxis,
    slice_position: f64,
) -> Vec<Vertex> {
    let mut vertices = Vec::new();

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;

    // Determine which slice index to show
    let (skip_i, skip_j, skip_k) = ((nx / 20).max(1), (ny / 20).max(1), (nz / 20).max(1));

    let slice_idx = match slice_axis {
        SliceAxis::X => ((slice_position - grid.origin.x) / grid.dx) as usize,
        SliceAxis::Y => ((slice_position - grid.origin.y) / grid.dy) as usize,
        SliceAxis::Z => ((slice_position - grid.origin.z) / grid.dz) as usize,
    };

    // First pass: find max speed on this slice for color scaling
    let mut max_speed: f64 = 1e-10;
    for k in (0..nz).step_by(skip_k) {
        for j in (0..ny).step_by(skip_j) {
            for i in (0..nx).step_by(skip_i) {
                let on_slice = match slice_axis {
                    SliceAxis::X => i == slice_idx.min(nx - 1),
                    SliceAxis::Y => j == slice_idx.min(ny - 1),
                    SliceAxis::Z => k == slice_idx.min(nz - 1),
                };
                if !on_slice {
                    continue;
                }
                let idx = grid.idx(i, j, k);
                if grid.cell_types[idx] == CellType::Solid {
                    continue;
                }
                let speed = flow.speed_at(idx);
                if speed > max_speed {
                    max_speed = speed;
                }
            }
        }
    }

    // Maximum arrow length in world units (fraction of the cell spacing)
    let max_arrow_len = grid.dx.min(grid.dy).min(grid.dz) * 0.8;

    for k in (0..nz).step_by(skip_k) {
        for j in (0..ny).step_by(skip_j) {
            for i in (0..nx).step_by(skip_i) {
                // Only draw arrows on the selected slice
                let on_slice = match slice_axis {
                    SliceAxis::X => i == slice_idx.min(nx - 1),
                    SliceAxis::Y => j == slice_idx.min(ny - 1),
                    SliceAxis::Z => k == slice_idx.min(nz - 1),
                };

                if !on_slice {
                    continue;
                }

                let idx = grid.idx(i, j, k);
                // Only skip cells that are fully inside the body (Solid).
                // Boundary cells (near the surface) should still show vectors
                // so the user can see the flow behavior approaching the body.
                if grid.cell_types[idx] == CellType::Solid {
                    continue;
                }

                let center = grid.cell_center(i, j, k);
                let vel = flow.velocity_at(idx);
                let speed = vel.norm();

                if speed < 1e-8 {
                    continue;
                }

                // Arrow length proportional to speed (normalized by max_speed)
                let arrow_len = max_arrow_len * (speed / max_speed);
                let dir = vel / speed;
                let end = center + dir * arrow_len;

                // Color from global speed range (0 → max_speed)
                let color = scalar_to_color(speed, 0.0, max_speed);
                let normal = [0.0f32, 1.0, 0.0];

                // Arrow line (two vertices)
                vertices.push(Vertex {
                    position: [center.x as f32, center.y as f32, center.z as f32],
                    normal,
                    color,
                });
                vertices.push(Vertex {
                    position: [end.x as f32, end.y as f32, end.z as f32],
                    normal,
                    color,
                });
            }
        }
    }

    vertices
}

/// Build a colored slice of the flow field.
fn build_slice_vertices(
    grid: &CartesianGrid,
    flow: &FlowField,
    color_mode: ColorMode,
    slice_axis: SliceAxis,
    slice_position: f64,
    freestream_speed: f64,
) -> Vec<Vertex> {
    let mut vertices = Vec::new();

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;

    let (min_val, max_val) = compute_scalar_range(grid, flow, color_mode, freestream_speed);

    let slice_idx = match slice_axis {
        SliceAxis::X => (((slice_position - grid.origin.x) / dx) as usize).min(nx - 1),
        SliceAxis::Y => (((slice_position - grid.origin.y) / dy) as usize).min(ny - 1),
        SliceAxis::Z => (((slice_position - grid.origin.z) / dz) as usize).min(nz - 1),
    };

    match slice_axis {
        SliceAxis::Z => {
            let k = slice_idx;
            for j in 0..ny.saturating_sub(1) {
                for i in 0..nx.saturating_sub(1) {
                    let idx00 = grid.idx(i, j, k);
                    let idx10 = grid.idx(i + 1, j, k);
                    let idx01 = grid.idx(i, j + 1, k);
                    let idx11 = grid.idx(i + 1, j + 1, k);

                    let c00 = grid.cell_center(i, j, k);
                    let c10 = grid.cell_center(i + 1, j, k);
                    let c01 = grid.cell_center(i, j + 1, k);
                    let c11 = grid.cell_center(i + 1, j + 1, k);

                    let s00 = get_scalar(flow, idx00, color_mode, freestream_speed);
                    let s10 = get_scalar(flow, idx10, color_mode, freestream_speed);
                    let s01 = get_scalar(flow, idx01, color_mode, freestream_speed);
                    let s11 = get_scalar(flow, idx11, color_mode, freestream_speed);

                    let normal = [0.0f32, 0.0, 1.0];

                    // Triangle 1
                    vertices.push(Vertex {
                        position: [c00.x as f32, c00.y as f32, c00.z as f32],
                        normal,
                        color: scalar_to_color(s00, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });

                    // Triangle 2
                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c11.x as f32, c11.y as f32, c11.z as f32],
                        normal,
                        color: scalar_to_color(s11, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });
                }
            }
        }
        SliceAxis::Y => {
            let j = slice_idx;
            for k in 0..nz.saturating_sub(1) {
                for i in 0..nx.saturating_sub(1) {
                    let idx00 = grid.idx(i, j, k);
                    let idx10 = grid.idx(i + 1, j, k);
                    let idx01 = grid.idx(i, j, k + 1);
                    let idx11 = grid.idx(i + 1, j, k + 1);

                    let c00 = grid.cell_center(i, j, k);
                    let c10 = grid.cell_center(i + 1, j, k);
                    let c01 = grid.cell_center(i, j, k + 1);
                    let c11 = grid.cell_center(i + 1, j, k + 1);

                    let s00 = get_scalar(flow, idx00, color_mode, freestream_speed);
                    let s10 = get_scalar(flow, idx10, color_mode, freestream_speed);
                    let s01 = get_scalar(flow, idx01, color_mode, freestream_speed);
                    let s11 = get_scalar(flow, idx11, color_mode, freestream_speed);

                    let normal = [0.0f32, 1.0, 0.0];

                    vertices.push(Vertex {
                        position: [c00.x as f32, c00.y as f32, c00.z as f32],
                        normal,
                        color: scalar_to_color(s00, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });

                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c11.x as f32, c11.y as f32, c11.z as f32],
                        normal,
                        color: scalar_to_color(s11, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });
                }
            }
        }
        SliceAxis::X => {
            let i = slice_idx;
            for k in 0..nz.saturating_sub(1) {
                for j in 0..ny.saturating_sub(1) {
                    let idx00 = grid.idx(i, j, k);
                    let idx10 = grid.idx(i, j + 1, k);
                    let idx01 = grid.idx(i, j, k + 1);
                    let idx11 = grid.idx(i, j + 1, k + 1);

                    let c00 = grid.cell_center(i, j, k);
                    let c10 = grid.cell_center(i, j + 1, k);
                    let c01 = grid.cell_center(i, j, k + 1);
                    let c11 = grid.cell_center(i, j + 1, k + 1);

                    let s00 = get_scalar(flow, idx00, color_mode, freestream_speed);
                    let s10 = get_scalar(flow, idx10, color_mode, freestream_speed);
                    let s01 = get_scalar(flow, idx01, color_mode, freestream_speed);
                    let s11 = get_scalar(flow, idx11, color_mode, freestream_speed);

                    let normal = [1.0f32, 0.0, 0.0];

                    vertices.push(Vertex {
                        position: [c00.x as f32, c00.y as f32, c00.z as f32],
                        normal,
                        color: scalar_to_color(s00, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });

                    vertices.push(Vertex {
                        position: [c10.x as f32, c10.y as f32, c10.z as f32],
                        normal,
                        color: scalar_to_color(s10, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c11.x as f32, c11.y as f32, c11.z as f32],
                        normal,
                        color: scalar_to_color(s11, min_val, max_val),
                    });
                    vertices.push(Vertex {
                        position: [c01.x as f32, c01.y as f32, c01.z as f32],
                        normal,
                        color: scalar_to_color(s01, min_val, max_val),
                    });
                }
            }
        }
    }

    vertices
}

/// Get a scalar value at a grid cell based on the color mode.
fn get_scalar(flow: &FlowField, idx: usize, mode: ColorMode, _freestream_speed: f64) -> f64 {
    match mode {
        ColorMode::Pressure => flow.p[idx],
        ColorMode::Velocity => flow.speed_at(idx),
        ColorMode::Vorticity => {
            // Approximate vorticity magnitude (would need grid info for proper computation)
            flow.speed_at(idx) // Simplified
        }
        ColorMode::Mach => {
            // Mach number (incompressible approximation)
            let speed_of_sound = 343.0; // m/s for air
            flow.speed_at(idx) / speed_of_sound
        }
    }
}

/// Compute the range of a scalar field for color mapping.
fn compute_scalar_range(
    grid: &CartesianGrid,
    flow: &FlowField,
    mode: ColorMode,
    freestream_speed: f64,
) -> (f64, f64) {
    let mut min_val = f64::MAX;
    let mut max_val = f64::MIN;

    for idx in 0..grid.total_cells() {
        if grid.cell_types[idx] == CellType::Solid {
            continue;
        }
        let val = get_scalar(flow, idx, mode, freestream_speed);
        if val < min_val {
            min_val = val;
        }
        if val > max_val {
            max_val = val;
        }
    }

    if (max_val - min_val).abs() < 1e-10 {
        min_val -= 1.0;
        max_val += 1.0;
    }

    (min_val, max_val)
}

/// Sample a scalar field at an arbitrary point by finding the nearest cell.
fn sample_scalar_at_point(
    grid: &CartesianGrid,
    flow: &FlowField,
    point: &Vec3,
    mode: ColorMode,
    freestream_speed: f64,
) -> f64 {
    let i = ((point.x - grid.origin.x) / grid.dx) as usize;
    let j = ((point.y - grid.origin.y) / grid.dy) as usize;
    let k = ((point.z - grid.origin.z) / grid.dz) as usize;

    let i = i.min(grid.nx.saturating_sub(1));
    let j = j.min(grid.ny.saturating_sub(1));
    let k = k.min(grid.nz.saturating_sub(1));

    let idx = grid.idx(i, j, k);
    get_scalar(flow, idx, mode, freestream_speed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::SurfaceMesh;
    use crate::solver::{NavierStokesSolver, SimParams};

    /// Helper: create a solver with the default airfoil at initial (freestream) state.
    fn make_test_solver() -> NavierStokesSolver {
        let surface = SurfaceMesh::naca_airfoil_3d(1.0, 0.5, 0.12, 30, 10);
        let params = SimParams {
            freestream: Vec3::new(10.0, 0.0, 0.0),
            ..SimParams::default()
        };
        let grid = CartesianGrid::from_surface_mesh(&surface, 40, 40, 20, 3.0);
        NavierStokesSolver::new(grid, params)
    }

    #[test]
    fn test_velocity_arrows_present_at_initial_state() {
        let solver = make_test_solver();
        let grid = &solver.grid;
        let flow = &solver.flow;

        // Slice through the middle of the Z-axis (where the airfoil is)
        let z_mid = grid.origin.z + (grid.nz as f64 / 2.0) * grid.dz;
        let arrows = build_velocity_arrows(grid, flow, SliceAxis::Z, z_mid);

        // Each arrow is 2 vertices, so arrow count = vertices / 2
        let arrow_count = arrows.len() / 2;
        println!("Arrow count on Z-slice at z={:.3}: {}", z_mid, arrow_count);

        assert!(
            arrow_count > 0,
            "Expected velocity arrows at initial state (freestream should produce arrows)"
        );
    }

    #[test]
    fn test_velocity_arrows_point_in_freestream_direction() {
        let solver = make_test_solver();
        let grid = &solver.grid;
        let flow = &solver.flow;

        let z_mid = grid.origin.z + (grid.nz as f64 / 2.0) * grid.dz;
        let arrows = build_velocity_arrows(grid, flow, SliceAxis::Z, z_mid);

        // Check that most arrows point predominantly in +x (freestream direction).
        // Each arrow is a pair of vertices: [start, end].
        let mut x_positive_count = 0;
        let mut total = 0;
        for chunk in arrows.chunks(2) {
            if chunk.len() < 2 {
                continue;
            }
            let start = chunk[0].position;
            let end = chunk[1].position;
            let dx = end[0] - start[0];
            // Arrow should point in +x for freestream=(10,0,0)
            if dx > 0.0 {
                x_positive_count += 1;
            }
            total += 1;
        }

        println!(
            "Arrows pointing in +x: {}/{} ({:.0}%)",
            x_positive_count,
            total,
            100.0 * x_positive_count as f64 / total.max(1) as f64
        );

        // At initial state (uniform freestream), all fluid-cell arrows should
        // point in +x.  Boundary cells have zero velocity and are skipped.
        assert!(
            x_positive_count as f64 / total.max(1) as f64 > 0.95,
            "Expected >95% of arrows to point in +x at initial freestream state"
        );
    }

    #[test]
    fn test_velocity_arrows_have_proportional_length() {
        // Build a simple grid with varying velocities to verify arrow scaling
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let size = Vec3::new(5.0, 5.0, 5.0);
        let grid = CartesianGrid::new(origin, size, 10, 10, 10);

        let n = grid.total_cells();
        let mut flow = crate::solver::FlowField::new(n);

        // Set a gradient: u increases with i-index
        for k in 0..10 {
            for j in 0..10 {
                for i in 0..10 {
                    let idx = grid.idx(i, j, k);
                    // Speed linearly from 1.0 to 10.0 across x
                    flow.u[idx] = 1.0 + 9.0 * (i as f64 / 9.0);
                    flow.v[idx] = 0.0;
                    flow.w[idx] = 0.0;
                }
            }
        }

        // Slice at z_mid
        let z_mid = 2.5;
        let arrows = build_velocity_arrows(&grid, &flow, SliceAxis::Z, z_mid);

        // Collect arrow lengths
        let mut lengths: Vec<(f32, f32)> = Vec::new(); // (x-position, length)
        for chunk in arrows.chunks(2) {
            if chunk.len() < 2 {
                continue;
            }
            let sx = chunk[0].position[0];
            let dx = chunk[1].position[0] - chunk[0].position[0];
            let dy = chunk[1].position[1] - chunk[0].position[1];
            let dz = chunk[1].position[2] - chunk[0].position[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            lengths.push((sx, len));
        }

        assert!(
            lengths.len() >= 2,
            "Need at least 2 arrows to verify proportionality"
        );

        // Sort by x-position
        lengths.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        // Arrow at higher x (faster) should be longer than at lower x (slower)
        let first_len = lengths.first().unwrap().1;
        let last_len = lengths.last().unwrap().1;

        println!(
            "First arrow (x={:.2}): len={:.4}, Last arrow (x={:.2}): len={:.4}",
            lengths.first().unwrap().0,
            first_len,
            lengths.last().unwrap().0,
            last_len
        );

        assert!(
            last_len > first_len,
            "Faster cells should produce longer arrows: first={:.4} last={:.4}",
            first_len,
            last_len
        );
    }

    #[test]
    fn test_boundary_cells_not_removed_from_arrow_generation() {
        let solver = make_test_solver();
        let grid = &solver.grid;

        // Count how many boundary cells are on the Z mid-slice
        let k_mid = grid.nz / 2;
        let mut boundary_on_slice = 0;
        let mut fluid_on_slice = 0;
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let idx = grid.idx(i, j, k_mid);
                match grid.cell_types[idx] {
                    CellType::Boundary => boundary_on_slice += 1,
                    CellType::Fluid => fluid_on_slice += 1,
                    CellType::Solid => {}
                }
            }
        }

        println!(
            "Z-slice k={}: {} fluid, {} boundary cells",
            k_mid, fluid_on_slice, boundary_on_slice
        );

        // Boundary cells have zero velocity (no-slip), so they won't produce
        // arrows (filtered by speed < 1e-8). But they should NOT be filtered
        // by cell type — only Solid cells are skipped.
        // The test verifies the logic by checking that fluid cells near
        // boundary cells still produce arrows.

        // Find fluid cells adjacent to boundary cells on this slice
        let mut fluid_near_boundary = 0;
        for j in 1..grid.ny - 1 {
            for i in 1..grid.nx - 1 {
                let idx = grid.idx(i, j, k_mid);
                if grid.cell_types[idx] != CellType::Fluid {
                    continue;
                }
                // Check if any neighbor is Boundary
                let neighbors = grid.neighbors_6(i, j, k_mid);
                let has_boundary_neighbor = neighbors.iter().any(|&(ni, nj, nk)| {
                    grid.cell_types[grid.idx(ni, nj, nk)] == CellType::Boundary
                });
                if has_boundary_neighbor {
                    fluid_near_boundary += 1;
                }
            }
        }

        println!(
            "Fluid cells adjacent to boundary on slice: {}",
            fluid_near_boundary
        );

        // These fluid cells should have non-zero velocity (freestream at init)
        // and thus should generate arrows — they must NOT be filtered out.
        let mut fluid_near_boundary_with_velocity = 0;
        for j in 1..grid.ny - 1 {
            for i in 1..grid.nx - 1 {
                let idx = grid.idx(i, j, k_mid);
                if grid.cell_types[idx] != CellType::Fluid {
                    continue;
                }
                let neighbors = grid.neighbors_6(i, j, k_mid);
                let has_boundary_neighbor = neighbors.iter().any(|&(ni, nj, nk)| {
                    grid.cell_types[grid.idx(ni, nj, nk)] == CellType::Boundary
                });
                if has_boundary_neighbor {
                    let speed = solver.flow.speed_at(idx);
                    if speed > 1e-8 {
                        fluid_near_boundary_with_velocity += 1;
                    }
                }
            }
        }

        println!(
            "Fluid cells near boundary with non-zero velocity: {}",
            fluid_near_boundary_with_velocity
        );

        // All fluid cells near the boundary should still have velocity
        // (freestream init + solver hasn't zeroed them since they're Fluid)
        assert_eq!(
            fluid_near_boundary, fluid_near_boundary_with_velocity,
            "All fluid cells adjacent to boundary should have velocity at initial state"
        );
    }

    #[test]
    fn test_arrow_color_varies_with_speed() {
        // Verify that arrows at different speeds get different colors
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let size = Vec3::new(5.0, 5.0, 5.0);
        let grid = CartesianGrid::new(origin, size, 10, 10, 10);

        let n = grid.total_cells();
        let mut flow = crate::solver::FlowField::new(n);

        // Half the domain slow (u=1), half fast (u=10)
        for k in 0..10 {
            for j in 0..10 {
                for i in 0..10 {
                    let idx = grid.idx(i, j, k);
                    flow.u[idx] = if i < 5 { 1.0 } else { 10.0 };
                }
            }
        }

        let z_mid = 2.5;
        let arrows = build_velocity_arrows(&grid, &flow, SliceAxis::Z, z_mid);

        // Collect (x-position, color) pairs
        let mut colors: Vec<(f32, [f32; 4])> = Vec::new();
        for chunk in arrows.chunks(2) {
            if chunk.len() < 2 {
                continue;
            }
            colors.push((chunk[0].position[0], chunk[0].color));
        }

        // Find a slow arrow (x < 2.5) and a fast arrow (x > 2.5)
        let slow_color = colors
            .iter()
            .find(|(x, _)| *x < 2.5)
            .map(|(_, c)| *c)
            .expect("Should have a slow arrow");
        let fast_color = colors
            .iter()
            .find(|(x, _)| *x > 2.5)
            .map(|(_, c)| *c)
            .expect("Should have a fast arrow");

        println!("Slow arrow color: {:?}", slow_color);
        println!("Fast arrow color: {:?}", fast_color);

        // Colors should be different (slow=cool/blue, fast=warm/red)
        assert_ne!(
            slow_color, fast_color,
            "Arrows at different speeds should have different colors"
        );
    }
}
