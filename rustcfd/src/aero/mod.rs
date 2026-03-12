//! Aerodynamic force and coefficient computation.
//!
//! Computes lift, drag, side force, and moment coefficients by integrating
//! pressure and viscous stresses over the immersed boundary surface.

use crate::math::Vec3;
use crate::mesh::{CartesianGrid, CellType, SurfaceMesh};
use crate::solver::FlowField;

/// Computed aerodynamic forces and coefficients.
#[derive(Debug, Clone, Default)]
pub struct AeroCoefficients {
    /// Total aerodynamic force vector.
    pub force: Vec3,
    /// Pressure contribution to force.
    pub force_pressure: Vec3,
    /// Viscous (friction) contribution to force.
    pub force_viscous: Vec3,
    /// Lift force (component perpendicular to freestream in lift direction).
    pub lift: f64,
    /// Drag force (component parallel to freestream).
    pub drag: f64,
    /// Side force.
    pub side_force: f64,
    /// Lift coefficient.
    pub cl: f64,
    /// Drag coefficient.
    pub cd: f64,
    /// Moment about reference point.
    pub moment: Vec3,
    /// Pitching moment coefficient.
    pub cm: f64,
    /// Reference area.
    pub ref_area: f64,
    /// Dynamic pressure.
    pub q_inf: f64,
}

/// Compute aerodynamic forces by integrating over boundary cells.
///
/// Surface normals are estimated using the signed-distance field from the
/// surface mesh (gradient of signed distance = outward normal). This is
/// robust even for thin bodies where there are no Solid cells interior to
/// the boundary layer.
pub fn compute_aero_forces(
    grid: &CartesianGrid,
    flow: &FlowField,
    surface: &SurfaceMesh,
    freestream: &Vec3,
    density: f64,
    viscosity: f64,
    ref_area: f64,
    ref_point: &Vec3,
) -> AeroCoefficients {
    let speed = freestream.norm();
    let q_inf = 0.5 * density * speed * speed;

    // Freestream direction
    let drag_dir = if speed > 1e-12 {
        freestream / speed
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };

    // Lift direction (perpendicular to freestream in x-y plane)
    let lift_dir = Vec3::new(-drag_dir.y, drag_dir.x, 0.0);
    let lift_dir = if lift_dir.norm() > 1e-12 {
        lift_dir.normalize()
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };

    let side_dir = drag_dir.cross(&lift_dir);

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;

    let mut force_pressure = Vec3::zeros();
    let mut force_viscous = Vec3::zeros();
    let mut moment = Vec3::zeros();

    // Integrate over boundary cells
    for k in 1..nz.saturating_sub(1) {
        for j in 1..ny.saturating_sub(1) {
            for i in 1..nx.saturating_sub(1) {
                let idx = grid.idx(i, j, k);
                if grid.cell_types[idx] != CellType::Boundary {
                    continue;
                }

                let cell_center = grid.cell_center(i, j, k);

                // Estimate outward normal from gradient of signed-distance field.
                // The signed-distance gradient points outward from the surface,
                // which is correct for pressure integration (force = -p * n_out * dA).
                let sd_xp = surface.signed_distance_to_point(&grid.cell_center(i + 1, j, k));
                let sd_xm = surface.signed_distance_to_point(&grid.cell_center(i.max(1) - 1, j, k));
                let sd_yp = surface.signed_distance_to_point(&grid.cell_center(i, j + 1, k));
                let sd_ym = surface.signed_distance_to_point(&grid.cell_center(i, j.max(1) - 1, k));
                let sd_zp = surface.signed_distance_to_point(&grid.cell_center(i, j, k + 1));
                let sd_zm = surface.signed_distance_to_point(&grid.cell_center(i, j, k.max(1) - 1));

                let nx_grad = (sd_xp - sd_xm) / (2.0 * dx);
                let ny_grad = (sd_yp - sd_ym) / (2.0 * dy);
                let nz_grad = (sd_zp - sd_zm) / (2.0 * dz);

                let normal = Vec3::new(nx_grad, ny_grad, nz_grad);
                let normal_mag = normal.norm();
                if normal_mag < 1e-12 {
                    continue;
                }
                let normal = normal / normal_mag;

                // Face area approximation
                let face_area = dx * dy; // simplified

                // Pressure force: F_p = -p * n * dA
                let p = flow.p[idx];
                let fp = -p * normal * face_area;
                force_pressure += fp;

                // Viscous force (wall shear stress estimation)
                // tau = mu * du/dn at the wall
                let mu = density * viscosity;

                // Velocity gradient at boundary
                let du_dx = (flow.u[grid.idx(i + 1, j, k)]
                    - flow.u[grid.idx(i.saturating_sub(1), j, k)])
                    / (2.0 * dx);
                let du_dy = (flow.u[grid.idx(i, j + 1, k)]
                    - flow.u[grid.idx(i, j.saturating_sub(1), k)])
                    / (2.0 * dy);
                let du_dz = (flow.u[grid.idx(i, j, k + 1)]
                    - flow.u[grid.idx(i, j, k.saturating_sub(1))])
                    / (2.0 * dz);

                let dv_dx = (flow.v[grid.idx(i + 1, j, k)]
                    - flow.v[grid.idx(i.saturating_sub(1), j, k)])
                    / (2.0 * dx);
                let dv_dy = (flow.v[grid.idx(i, j + 1, k)]
                    - flow.v[grid.idx(i, j.saturating_sub(1), k)])
                    / (2.0 * dy);
                let dv_dz = (flow.v[grid.idx(i, j, k + 1)]
                    - flow.v[grid.idx(i, j, k.saturating_sub(1))])
                    / (2.0 * dz);

                let dw_dx = (flow.w[grid.idx(i + 1, j, k)]
                    - flow.w[grid.idx(i.saturating_sub(1), j, k)])
                    / (2.0 * dx);
                let dw_dy = (flow.w[grid.idx(i, j + 1, k)]
                    - flow.w[grid.idx(i, j.saturating_sub(1), k)])
                    / (2.0 * dy);
                let dw_dz = (flow.w[grid.idx(i, j, k + 1)]
                    - flow.w[grid.idx(i, j, k.saturating_sub(1))])
                    / (2.0 * dz);

                // Viscous stress tensor
                let tau_xx = mu * 2.0 * du_dx;
                let tau_yy = mu * 2.0 * dv_dy;
                let tau_zz = mu * 2.0 * dw_dz;
                let tau_xy = mu * (du_dy + dv_dx);
                let tau_xz = mu * (du_dz + dw_dx);
                let tau_yz = mu * (dv_dz + dw_dy);

                // Viscous force: F_v = tau . n * dA
                let fv = Vec3::new(
                    tau_xx * normal.x + tau_xy * normal.y + tau_xz * normal.z,
                    tau_xy * normal.x + tau_yy * normal.y + tau_yz * normal.z,
                    tau_xz * normal.x + tau_yz * normal.y + tau_zz * normal.z,
                ) * face_area;
                force_viscous += fv;

                // Moment about reference point
                let r = cell_center - ref_point;
                moment += r.cross(&(fp + fv));
            }
        }
    }

    let force = force_pressure + force_viscous;
    let lift = force.dot(&lift_dir);
    let drag = force.dot(&drag_dir);
    let side_force = force.dot(&side_dir);

    let cl = if q_inf * ref_area > 1e-20 {
        lift / (q_inf * ref_area)
    } else {
        0.0
    };
    let cd = if q_inf * ref_area > 1e-20 {
        drag / (q_inf * ref_area)
    } else {
        0.0
    };

    // Pitching moment coefficient (about y-axis)
    let ref_length = ref_area.sqrt(); // approximate chord
    let cm = if q_inf * ref_area * ref_length > 1e-20 {
        moment.y / (q_inf * ref_area * ref_length)
    } else {
        0.0
    };

    AeroCoefficients {
        force,
        force_pressure,
        force_viscous,
        lift,
        drag,
        side_force,
        cl,
        cd,
        moment,
        cm,
        ref_area,
        q_inf,
    }
}

/// Compute the pressure coefficient at each boundary cell.
pub fn compute_cp_field(
    grid: &CartesianGrid,
    flow: &FlowField,
    q_inf: f64,
    p_inf: f64,
) -> Vec<Option<f64>> {
    let n = grid.total_cells();
    let mut cp = vec![None; n];

    for idx in 0..n {
        if grid.cell_types[idx] == CellType::Boundary {
            let p = flow.p[idx];
            cp[idx] = Some((p - p_inf) / q_inf.max(1e-20));
        }
    }

    cp
}
