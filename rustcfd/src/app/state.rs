//! Application state management.

use crate::aero;
use crate::math::Vec3;
use crate::mesh::{CartesianGrid, SurfaceMesh};
use crate::render::pipeline::{ColorMode, RenderData, SliceAxis};
use crate::solver::{NavierStokesSolver, SimParams};

/// Top-level application state holding the solver and surface mesh.
pub struct AppState {
    pub solver: NavierStokesSolver,
    pub surface: SurfaceMesh,
}

impl AppState {
    /// Create a new application state with default airfoil model.
    pub fn new_with_airfoil(resolution: usize, params: SimParams) -> Self {
        let surface = SurfaceMesh::naca_airfoil_3d(1.0, 0.5, 0.12, 30, 10);
        let padding = 3.0;
        let grid = CartesianGrid::from_surface_mesh(
            &surface,
            resolution,
            resolution,
            resolution / 2,
            padding,
        );

        log::info!(
            "Grid: {}x{}x{} = {} cells, dx={:.4}, dy={:.4}, dz={:.4}",
            grid.nx,
            grid.ny,
            grid.nz,
            grid.total_cells(),
            grid.dx,
            grid.dy,
            grid.dz
        );

        let solver = NavierStokesSolver::new(grid, params);

        Self { solver, surface }
    }

    /// Create state from an STL file.
    pub fn new_from_stl(path: &str, resolution: usize, params: SimParams) -> Result<Self, String> {
        let surface = SurfaceMesh::from_stl(path)?;

        log::info!(
            "Loaded STL: {} triangles, bbox=[{:.3},{:.3},{:.3}] to [{:.3},{:.3},{:.3}]",
            surface.triangles.len(),
            surface.bbox_min.x,
            surface.bbox_min.y,
            surface.bbox_min.z,
            surface.bbox_max.x,
            surface.bbox_max.y,
            surface.bbox_max.z,
        );

        let extent = surface.bbox_max - surface.bbox_min;
        let max_extent = extent.x.max(extent.y).max(extent.z);
        let padding = max_extent * 3.0;

        let nx = resolution;
        let ny = (resolution as f64 * extent.y / max_extent).max(10.0) as usize;
        let nz = (resolution as f64 * extent.z / max_extent).max(10.0) as usize;

        let grid = CartesianGrid::from_surface_mesh(&surface, nx, ny, nz, padding);
        let solver = NavierStokesSolver::new(grid, params);

        Ok(Self { solver, surface })
    }

    /// Reset the simulation with new parameters.
    pub fn reset(&mut self, resolution: usize, params: SimParams) {
        let padding = 3.0;
        let grid = CartesianGrid::from_surface_mesh(
            &self.surface,
            resolution,
            resolution,
            resolution / 2,
            padding,
        );
        self.solver = NavierStokesSolver::new(grid, params);
    }

    /// Advance the solver by one step.
    pub fn step(&mut self) {
        self.solver.step();
    }

    /// Compute current aerodynamic coefficients.
    pub fn compute_aero(&self) -> aero::AeroCoefficients {
        let ref_area = 1.0 * 0.5; // chord * span
        let ref_point = Vec3::new(0.25, 0.0, 0.0); // quarter-chord

        aero::compute_aero_forces(
            &self.solver.grid,
            &self.solver.flow,
            &self.surface,
            &self.solver.params.freestream,
            self.solver.params.density,
            self.solver.params.viscosity,
            ref_area,
            &ref_point,
        )
    }

    /// Build render data for the current state.
    pub fn build_render_data(
        &self,
        color_mode: ColorMode,
        slice_axis: SliceAxis,
        slice_position_normalized: f64,
        show_vectors: bool,
    ) -> RenderData {
        let grid = &self.solver.grid;

        // Convert normalized position to world coordinates
        let slice_position = match slice_axis {
            SliceAxis::X => grid.origin.x + slice_position_normalized * grid.nx as f64 * grid.dx,
            SliceAxis::Y => grid.origin.y + slice_position_normalized * grid.ny as f64 * grid.dy,
            SliceAxis::Z => grid.origin.z + slice_position_normalized * grid.nz as f64 * grid.dz,
        };

        RenderData::from_cfd(
            &self.surface,
            grid,
            &self.solver.flow,
            color_mode,
            slice_axis,
            slice_position,
            show_vectors,
            self.solver.params.freestream.norm(),
        )
    }
}
