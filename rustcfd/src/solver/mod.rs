//! Incompressible Navier-Stokes solver on a Cartesian grid.
//!
//! Implements the fractional-step (projection) method:
//! 1. Compute intermediate velocity (advection + diffusion)
//! 2. Solve pressure Poisson equation
//! 3. Project velocity to be divergence-free
//!
//! Uses finite-difference discretization on a staggered-like arrangement
//! with collocated storage and Rhie-Chow interpolation.

use crate::math::{self, SparseMatrix, Vec3};
use crate::mesh::{CartesianGrid, CellType};

/// Flow field state on the Cartesian grid.
#[derive(Debug, Clone)]
pub struct FlowField {
    /// Velocity components (u, v, w) at cell centers.
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub w: Vec<f64>,
    /// Pressure at cell centers.
    pub p: Vec<f64>,
    /// Previous time-step velocities (for Adams-Bashforth).
    pub u_prev: Vec<f64>,
    pub v_prev: Vec<f64>,
    pub w_prev: Vec<f64>,
}

impl FlowField {
    pub fn new(n: usize) -> Self {
        Self {
            u: vec![0.0; n],
            v: vec![0.0; n],
            w: vec![0.0; n],
            p: vec![0.0; n],
            u_prev: vec![0.0; n],
            v_prev: vec![0.0; n],
            w_prev: vec![0.0; n],
        }
    }

    /// Initialize with uniform freestream velocity.
    pub fn set_freestream(&mut self, vel: &Vec3) {
        for i in 0..self.u.len() {
            self.u[i] = vel.x;
            self.v[i] = vel.y;
            self.w[i] = vel.z;
            self.u_prev[i] = vel.x;
            self.v_prev[i] = vel.y;
            self.w_prev[i] = vel.z;
        }
    }

    /// Get velocity vector at cell index.
    #[inline]
    pub fn velocity_at(&self, idx: usize) -> Vec3 {
        Vec3::new(self.u[idx], self.v[idx], self.w[idx])
    }

    /// Get speed (magnitude) at cell index.
    #[inline]
    pub fn speed_at(&self, idx: usize) -> f64 {
        (self.u[idx].powi(2) + self.v[idx].powi(2) + self.w[idx].powi(2)).sqrt()
    }
}

/// Simulation parameters.
#[derive(Debug, Clone)]
pub struct SimParams {
    /// Kinematic viscosity (nu = mu / rho).
    pub viscosity: f64,
    /// Fluid density.
    pub density: f64,
    /// Time step.
    pub dt: f64,
    /// Freestream velocity.
    pub freestream: Vec3,
    /// Maximum CG iterations for pressure solve.
    pub max_pressure_iters: usize,
    /// Pressure solver tolerance.
    pub pressure_tol: f64,
    /// CFL safety factor (0 < cfl <= 1).
    pub cfl: f64,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            viscosity: 1.5e-5, // air at ~20C
            density: 1.225,    // air at sea level
            dt: 0.001,
            freestream: Vec3::new(10.0, 0.0, 0.0),
            max_pressure_iters: 500,
            pressure_tol: 1e-6,
            cfl: 0.5,
        }
    }
}

/// The incompressible Navier-Stokes solver.
pub struct NavierStokesSolver {
    pub grid: CartesianGrid,
    pub flow: FlowField,
    pub params: SimParams,
    /// Right-hand side for pressure Poisson equation.
    rhs: Vec<f64>,
    /// Pressure Poisson matrix (built once if grid doesn't change).
    laplacian: SparseMatrix,
    /// Current simulation time.
    pub time: f64,
    /// Current time step number.
    pub step: usize,
}

impl NavierStokesSolver {
    /// Create a new solver on the given grid.
    pub fn new(grid: CartesianGrid, params: SimParams) -> Self {
        let n = grid.total_cells();
        let mut flow = FlowField::new(n);
        flow.set_freestream(&params.freestream);

        // Zero out velocity in solid cells
        for idx in 0..n {
            if grid.cell_types[idx] == CellType::Solid {
                flow.u[idx] = 0.0;
                flow.v[idx] = 0.0;
                flow.w[idx] = 0.0;
                flow.u_prev[idx] = 0.0;
                flow.v_prev[idx] = 0.0;
                flow.w_prev[idx] = 0.0;
            }
        }

        let rhs = vec![0.0; n];
        let laplacian = build_pressure_laplacian(&grid);

        Self {
            grid,
            flow,
            params,
            rhs,
            laplacian,
            time: 0.0,
            step: 0,
        }
    }

    /// Compute a stable time step based on CFL condition.
    pub fn compute_dt(&self) -> f64 {
        let dx_min = self.grid.dx.min(self.grid.dy).min(self.grid.dz);
        let mut max_speed = 1e-10;

        for idx in 0..self.grid.total_cells() {
            if self.grid.cell_types[idx] == CellType::Fluid
                || self.grid.cell_types[idx] == CellType::Boundary
            {
                let speed = self.flow.speed_at(idx);
                if speed > max_speed {
                    max_speed = speed;
                }
            }
        }

        // CFL condition: dt <= CFL * dx / max_vel
        let dt_convective = self.params.cfl * dx_min / max_speed;

        // Viscous stability: dt <= dx^2 / (6 * nu) for 3D
        let dt_viscous = dx_min * dx_min / (6.0 * self.params.viscosity + 1e-20);

        dt_convective.min(dt_viscous).min(self.params.dt)
    }

    /// Advance the simulation by one time step using the fractional-step method.
    pub fn step(&mut self) {
        let dt = self.compute_dt();
        let n = self.grid.total_cells();
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let nz = self.grid.nz;

        // Store previous velocities for Adams-Bashforth
        self.flow.u_prev.copy_from_slice(&self.flow.u);
        self.flow.v_prev.copy_from_slice(&self.flow.v);
        self.flow.w_prev.copy_from_slice(&self.flow.w);

        // ---- Step 1: Compute intermediate velocity (advection + diffusion) ----
        let mut u_star = vec![0.0; n];
        let mut v_star = vec![0.0; n];
        let mut w_star = vec![0.0; n];

        let dx = self.grid.dx;
        let dy = self.grid.dy;
        let dz = self.grid.dz;
        let nu = self.params.viscosity;

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.grid.idx(i, j, k);

                    match self.grid.cell_types[idx] {
                        CellType::Solid => {
                            u_star[idx] = 0.0;
                            v_star[idx] = 0.0;
                            w_star[idx] = 0.0;
                            continue;
                        }
                        CellType::Boundary => {
                            // No-slip condition: velocity = 0 at boundary
                            u_star[idx] = 0.0;
                            v_star[idx] = 0.0;
                            w_star[idx] = 0.0;
                            continue;
                        }
                        CellType::Fluid => {}
                    }

                    let u_c = self.flow.u[idx];
                    let v_c = self.flow.v[idx];
                    let w_c = self.flow.w[idx];

                    // Fetch neighbor values with boundary handling
                    let u_xm = if i > 0 {
                        self.flow.u[self.grid.idx(i - 1, j, k)]
                    } else {
                        self.params.freestream.x
                    };
                    let u_xp = if i < nx - 1 {
                        self.flow.u[self.grid.idx(i + 1, j, k)]
                    } else {
                        self.params.freestream.x
                    };
                    let u_ym = if j > 0 {
                        self.flow.u[self.grid.idx(i, j - 1, k)]
                    } else {
                        u_c
                    };
                    let u_yp = if j < ny - 1 {
                        self.flow.u[self.grid.idx(i, j + 1, k)]
                    } else {
                        u_c
                    };
                    let u_zm = if k > 0 {
                        self.flow.u[self.grid.idx(i, j, k - 1)]
                    } else {
                        u_c
                    };
                    let u_zp = if k < nz - 1 {
                        self.flow.u[self.grid.idx(i, j, k + 1)]
                    } else {
                        u_c
                    };

                    let v_xm = if i > 0 {
                        self.flow.v[self.grid.idx(i - 1, j, k)]
                    } else {
                        self.params.freestream.y
                    };
                    let v_xp = if i < nx - 1 {
                        self.flow.v[self.grid.idx(i + 1, j, k)]
                    } else {
                        self.params.freestream.y
                    };
                    let v_ym = if j > 0 {
                        self.flow.v[self.grid.idx(i, j - 1, k)]
                    } else {
                        v_c
                    };
                    let v_yp = if j < ny - 1 {
                        self.flow.v[self.grid.idx(i, j + 1, k)]
                    } else {
                        v_c
                    };
                    let v_zm = if k > 0 {
                        self.flow.v[self.grid.idx(i, j, k - 1)]
                    } else {
                        v_c
                    };
                    let v_zp = if k < nz - 1 {
                        self.flow.v[self.grid.idx(i, j, k + 1)]
                    } else {
                        v_c
                    };

                    let w_xm = if i > 0 {
                        self.flow.w[self.grid.idx(i - 1, j, k)]
                    } else {
                        self.params.freestream.z
                    };
                    let w_xp = if i < nx - 1 {
                        self.flow.w[self.grid.idx(i + 1, j, k)]
                    } else {
                        self.params.freestream.z
                    };
                    let w_ym = if j > 0 {
                        self.flow.w[self.grid.idx(i, j - 1, k)]
                    } else {
                        w_c
                    };
                    let w_yp = if j < ny - 1 {
                        self.flow.w[self.grid.idx(i, j + 1, k)]
                    } else {
                        w_c
                    };
                    let w_zm = if k > 0 {
                        self.flow.w[self.grid.idx(i, j, k - 1)]
                    } else {
                        w_c
                    };
                    let w_zp = if k < nz - 1 {
                        self.flow.w[self.grid.idx(i, j, k + 1)]
                    } else {
                        w_c
                    };

                    // Convective terms (central differencing)
                    let conv_u = u_c * (u_xp - u_xm) / (2.0 * dx)
                        + v_c * (u_yp - u_ym) / (2.0 * dy)
                        + w_c * (u_zp - u_zm) / (2.0 * dz);

                    let conv_v = u_c * (v_xp - v_xm) / (2.0 * dx)
                        + v_c * (v_yp - v_ym) / (2.0 * dy)
                        + w_c * (v_zp - v_zm) / (2.0 * dz);

                    let conv_w = u_c * (w_xp - w_xm) / (2.0 * dx)
                        + v_c * (w_yp - w_ym) / (2.0 * dy)
                        + w_c * (w_zp - w_zm) / (2.0 * dz);

                    // Diffusion terms (Laplacian)
                    let diff_u = nu
                        * ((u_xp - 2.0 * u_c + u_xm) / (dx * dx)
                            + (u_yp - 2.0 * u_c + u_ym) / (dy * dy)
                            + (u_zp - 2.0 * u_c + u_zm) / (dz * dz));

                    let diff_v = nu
                        * ((v_xp - 2.0 * v_c + v_xm) / (dx * dx)
                            + (v_yp - 2.0 * v_c + v_ym) / (dy * dy)
                            + (v_zp - 2.0 * v_c + v_zm) / (dz * dz));

                    let diff_w = nu
                        * ((w_xp - 2.0 * w_c + w_xm) / (dx * dx)
                            + (w_yp - 2.0 * w_c + w_ym) / (dy * dy)
                            + (w_zp - 2.0 * w_c + w_zm) / (dz * dz));

                    // Forward Euler time integration
                    u_star[idx] = u_c + dt * (-conv_u + diff_u);
                    v_star[idx] = v_c + dt * (-conv_v + diff_v);
                    w_star[idx] = w_c + dt * (-conv_w + diff_w);
                }
            }
        }

        // ---- Step 2: Solve pressure Poisson equation ----
        // ∇²p = (ρ/dt) * ∇·u*
        let rho = self.params.density;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.grid.idx(i, j, k);

                    if self.grid.cell_types[idx] != CellType::Fluid {
                        self.rhs[idx] = 0.0;
                        continue;
                    }

                    // Divergence of intermediate velocity
                    let du_dx = if i < nx - 1 && i > 0 {
                        (u_star[self.grid.idx(i + 1, j, k)] - u_star[self.grid.idx(i - 1, j, k)])
                            / (2.0 * dx)
                    } else if i == 0 {
                        (u_star[self.grid.idx(i + 1, j, k)] - u_star[idx]) / dx
                    } else {
                        (u_star[idx] - u_star[self.grid.idx(i - 1, j, k)]) / dx
                    };

                    let dv_dy = if j < ny - 1 && j > 0 {
                        (v_star[self.grid.idx(i, j + 1, k)] - v_star[self.grid.idx(i, j - 1, k)])
                            / (2.0 * dy)
                    } else if j == 0 {
                        (v_star[self.grid.idx(i, j + 1, k)] - v_star[idx]) / dy
                    } else {
                        (v_star[idx] - v_star[self.grid.idx(i, j - 1, k)]) / dy
                    };

                    let dw_dz = if k < nz - 1 && k > 0 {
                        (w_star[self.grid.idx(i, j, k + 1)] - w_star[self.grid.idx(i, j, k - 1)])
                            / (2.0 * dz)
                    } else if k == 0 {
                        (w_star[self.grid.idx(i, j, k + 1)] - w_star[idx]) / dz
                    } else {
                        (w_star[idx] - w_star[self.grid.idx(i, j, k - 1)]) / dz
                    };

                    self.rhs[idx] = (rho / dt) * (du_dx + dv_dy + dw_dz);
                }
            }
        }

        // Solve ∇²p = rhs using Conjugate Gradient
        math::conjugate_gradient(
            &self.laplacian,
            &self.rhs,
            &mut self.flow.p,
            self.params.max_pressure_iters,
            self.params.pressure_tol,
        );

        // ---- Step 3: Pressure correction (projection) ----
        // u^(n+1) = u* - (dt/ρ) * ∇p
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.grid.idx(i, j, k);

                    if self.grid.cell_types[idx] != CellType::Fluid {
                        self.flow.u[idx] = u_star[idx];
                        self.flow.v[idx] = v_star[idx];
                        self.flow.w[idx] = w_star[idx];
                        continue;
                    }

                    let dp_dx = if i > 0 && i < nx - 1 {
                        (self.flow.p[self.grid.idx(i + 1, j, k)]
                            - self.flow.p[self.grid.idx(i - 1, j, k)])
                            / (2.0 * dx)
                    } else if i == 0 {
                        (self.flow.p[self.grid.idx(i + 1, j, k)] - self.flow.p[idx]) / dx
                    } else {
                        (self.flow.p[idx] - self.flow.p[self.grid.idx(i - 1, j, k)]) / dx
                    };

                    let dp_dy = if j > 0 && j < ny - 1 {
                        (self.flow.p[self.grid.idx(i, j + 1, k)]
                            - self.flow.p[self.grid.idx(i, j - 1, k)])
                            / (2.0 * dy)
                    } else if j == 0 {
                        (self.flow.p[self.grid.idx(i, j + 1, k)] - self.flow.p[idx]) / dy
                    } else {
                        (self.flow.p[idx] - self.flow.p[self.grid.idx(i, j - 1, k)]) / dy
                    };

                    let dp_dz = if k > 0 && k < nz - 1 {
                        (self.flow.p[self.grid.idx(i, j, k + 1)]
                            - self.flow.p[self.grid.idx(i, j, k - 1)])
                            / (2.0 * dz)
                    } else if k == 0 {
                        (self.flow.p[self.grid.idx(i, j, k + 1)] - self.flow.p[idx]) / dz
                    } else {
                        (self.flow.p[idx] - self.flow.p[self.grid.idx(i, j, k - 1)]) / dz
                    };

                    self.flow.u[idx] = u_star[idx] - (dt / rho) * dp_dx;
                    self.flow.v[idx] = v_star[idx] - (dt / rho) * dp_dy;
                    self.flow.w[idx] = w_star[idx] - (dt / rho) * dp_dz;
                }
            }
        }

        // Enforce boundary conditions
        self.apply_boundary_conditions();

        self.time += dt;
        self.step += 1;
    }

    /// Apply boundary conditions.
    fn apply_boundary_conditions(&mut self) {
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let nz = self.grid.nz;
        let fs = self.params.freestream;

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = self.grid.idx(i, j, k);

                    match self.grid.cell_types[idx] {
                        CellType::Solid | CellType::Boundary => {
                            // No-slip
                            self.flow.u[idx] = 0.0;
                            self.flow.v[idx] = 0.0;
                            self.flow.w[idx] = 0.0;
                        }
                        CellType::Fluid => {
                            // Inflow (left boundary)
                            if i == 0 {
                                self.flow.u[idx] = fs.x;
                                self.flow.v[idx] = fs.y;
                                self.flow.w[idx] = fs.z;
                            }
                            // Outflow (right boundary) — zero-gradient (Neumann)
                            if i == nx - 1 && nx > 1 {
                                let idx_m = self.grid.idx(i - 1, j, k);
                                self.flow.u[idx] = self.flow.u[idx_m];
                                self.flow.v[idx] = self.flow.v[idx_m];
                                self.flow.w[idx] = self.flow.w[idx_m];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Compute the maximum divergence (continuity residual) for diagnostics.
    pub fn max_divergence(&self) -> f64 {
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let nz = self.grid.nz;
        let dx = self.grid.dx;
        let dy = self.grid.dy;
        let dz = self.grid.dz;
        let mut max_div = 0.0f64;

        for k in 1..nz - 1 {
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let idx = self.grid.idx(i, j, k);
                    if self.grid.cell_types[idx] != CellType::Fluid {
                        continue;
                    }

                    let div = (self.flow.u[self.grid.idx(i + 1, j, k)]
                        - self.flow.u[self.grid.idx(i - 1, j, k)])
                        / (2.0 * dx)
                        + (self.flow.v[self.grid.idx(i, j + 1, k)]
                            - self.flow.v[self.grid.idx(i, j - 1, k)])
                            / (2.0 * dy)
                        + (self.flow.w[self.grid.idx(i, j, k + 1)]
                            - self.flow.w[self.grid.idx(i, j, k - 1)])
                            / (2.0 * dz);

                    max_div = max_div.max(div.abs());
                }
            }
        }
        max_div
    }
}

/// Build the discrete Laplacian matrix for the pressure Poisson equation.
fn build_pressure_laplacian(grid: &CartesianGrid) -> SparseMatrix {
    let n = grid.total_cells();
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let dx2 = 1.0 / (grid.dx * grid.dx);
    let dy2 = 1.0 / (grid.dy * grid.dy);
    let dz2 = 1.0 / (grid.dz * grid.dz);

    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n * 7);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let idx = grid.idx(i, j, k);

                if grid.cell_types[idx] != CellType::Fluid {
                    // Identity row for non-fluid cells (p = 0)
                    triplets.push((idx, idx, 1.0));
                    continue;
                }

                let mut diag = 0.0;

                // x-direction
                if i > 0 {
                    let neighbor = grid.idx(i - 1, j, k);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dx2));
                        diag -= dx2;
                    }
                } else {
                    diag -= dx2; // Neumann BC
                }

                if i < nx - 1 {
                    let neighbor = grid.idx(i + 1, j, k);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dx2));
                        diag -= dx2;
                    }
                } else {
                    diag -= dx2;
                }

                // y-direction
                if j > 0 {
                    let neighbor = grid.idx(i, j - 1, k);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dy2));
                        diag -= dy2;
                    }
                } else {
                    diag -= dy2;
                }

                if j < ny - 1 {
                    let neighbor = grid.idx(i, j + 1, k);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dy2));
                        diag -= dy2;
                    }
                } else {
                    diag -= dy2;
                }

                // z-direction
                if k > 0 {
                    let neighbor = grid.idx(i, j, k - 1);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dz2));
                        diag -= dz2;
                    }
                } else {
                    diag -= dz2;
                }

                if k < nz - 1 {
                    let neighbor = grid.idx(i, j, k + 1);
                    if grid.cell_types[neighbor] == CellType::Fluid {
                        triplets.push((idx, neighbor, dz2));
                        diag -= dz2;
                    }
                } else {
                    diag -= dz2;
                }

                triplets.push((idx, idx, diag));
            }
        }
    }

    SparseMatrix::from_triplets(n, n, &mut triplets)
}
