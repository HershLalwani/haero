//! Mesh representation, STL loading, and computational grid generation.
//!
//! The CFD domain uses a structured Cartesian grid with immersed boundary
//! method to handle complex CAD geometries loaded from STL files.
//!
//! Cell classification uses a hybrid approach:
//! 1. Distance-based: any cell whose center is within a threshold distance
//!    of a surface triangle is marked as Boundary.
//! 2. Ray-casting: for watertight meshes, cells inside the body are Solid.
//! 3. For thin/open meshes, only distance-based classification is used.

use crate::math::Vec3;
use std::path::Path;

/// A single triangle in the surface mesh.
#[derive(Debug, Clone)]
pub struct Triangle {
    pub vertices: [Vec3; 3],
    pub normal: Vec3,
}

impl Triangle {
    pub fn new(v0: Vec3, v1: Vec3, v2: Vec3) -> Self {
        let edge1 = v1 - v0;
        let edge2 = v2 - v0;
        let n = edge1.cross(&edge2);
        let normal = if n.norm() > 1e-15 {
            n.normalize()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        Self {
            vertices: [v0, v1, v2],
            normal,
        }
    }

    /// Compute the centroid of this triangle.
    pub fn centroid(&self) -> Vec3 {
        (self.vertices[0] + self.vertices[1] + self.vertices[2]) / 3.0
    }

    /// Compute the area of this triangle.
    pub fn area(&self) -> f64 {
        let edge1 = self.vertices[1] - self.vertices[0];
        let edge2 = self.vertices[2] - self.vertices[0];
        edge1.cross(&edge2).norm() * 0.5
    }

    /// Compute the minimum distance from a point to this triangle.
    pub fn distance_to_point(&self, p: &Vec3) -> f64 {
        let v0 = self.vertices[0];
        let v1 = self.vertices[1];
        let v2 = self.vertices[2];

        let e0 = v1 - v0;
        let e1 = v2 - v0;
        let v = p - v0;

        let d00 = e0.dot(&e0);
        let d01 = e0.dot(&e1);
        let d11 = e1.dot(&e1);
        let d20 = v.dot(&e0);
        let d21 = v.dot(&e1);

        let denom = d00 * d11 - d01 * d01;
        if denom.abs() < 1e-20 {
            // Degenerate triangle, return distance to centroid
            return (p - self.centroid()).norm();
        }

        let bary_v = (d11 * d20 - d01 * d21) / denom;
        let bary_w = (d00 * d21 - d01 * d20) / denom;
        let bary_u = 1.0 - bary_v - bary_w;

        // If the projection is inside the triangle
        if bary_u >= 0.0 && bary_v >= 0.0 && bary_w >= 0.0 {
            let proj = v0 + e0 * bary_v + e1 * bary_w;
            return (p - proj).norm();
        }

        // Otherwise, find closest point on edges
        let d_e0 = Self::point_segment_distance(p, &v0, &v1);
        let d_e1 = Self::point_segment_distance(p, &v1, &v2);
        let d_e2 = Self::point_segment_distance(p, &v2, &v0);

        d_e0.min(d_e1).min(d_e2)
    }

    /// Signed distance (positive = on normal side, negative = behind).
    pub fn signed_distance_to_point(&self, p: &Vec3) -> f64 {
        let dist = self.distance_to_point(p);
        let to_point = p - self.centroid();
        if to_point.dot(&self.normal) >= 0.0 {
            dist
        } else {
            -dist
        }
    }

    fn point_segment_distance(p: &Vec3, a: &Vec3, b: &Vec3) -> f64 {
        let ab = b - a;
        let ap = p - a;
        let t = ap.dot(&ab) / ab.dot(&ab).max(1e-20);
        let t = t.clamp(0.0, 1.0);
        let closest = a + ab * t;
        (p - closest).norm()
    }
}

/// Surface mesh loaded from a CAD file (STL).
#[derive(Debug, Clone)]
pub struct SurfaceMesh {
    pub triangles: Vec<Triangle>,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
}

impl SurfaceMesh {
    /// Load a surface mesh from an STL file (binary or ASCII).
    pub fn from_stl<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .open(path.as_ref())
            .map_err(|e| format!("Failed to open STL file: {}", e))?;

        let stl = stl_io::read_stl(&mut file).map_err(|e| format!("Failed to parse STL: {}", e))?;

        let mut triangles = Vec::with_capacity(stl.faces.len());
        let mut bbox_min = Vec3::new(f64::MAX, f64::MAX, f64::MAX);
        let mut bbox_max = Vec3::new(f64::MIN, f64::MIN, f64::MIN);

        for face in &stl.faces {
            let verts: [Vec3; 3] = [
                Vec3::new(
                    stl.vertices[face.vertices[0] as usize][0] as f64,
                    stl.vertices[face.vertices[0] as usize][1] as f64,
                    stl.vertices[face.vertices[0] as usize][2] as f64,
                ),
                Vec3::new(
                    stl.vertices[face.vertices[1] as usize][0] as f64,
                    stl.vertices[face.vertices[1] as usize][1] as f64,
                    stl.vertices[face.vertices[1] as usize][2] as f64,
                ),
                Vec3::new(
                    stl.vertices[face.vertices[2] as usize][0] as f64,
                    stl.vertices[face.vertices[2] as usize][1] as f64,
                    stl.vertices[face.vertices[2] as usize][2] as f64,
                ),
            ];

            for v in &verts {
                for d in 0..3 {
                    if v[d] < bbox_min[d] {
                        bbox_min[d] = v[d];
                    }
                    if v[d] > bbox_max[d] {
                        bbox_max[d] = v[d];
                    }
                }
            }

            triangles.push(Triangle::new(verts[0], verts[1], verts[2]));
        }

        Ok(Self {
            triangles,
            bbox_min,
            bbox_max,
        })
    }

    /// Generate a simple test surface mesh (unit sphere approximation).
    pub fn unit_sphere(subdivisions: usize) -> Self {
        let mut triangles = Vec::new();
        let n = subdivisions;

        for i in 0..n {
            let theta0 = std::f64::consts::PI * (i as f64) / (n as f64);
            let theta1 = std::f64::consts::PI * ((i + 1) as f64) / (n as f64);

            for j in 0..2 * n {
                let phi0 = std::f64::consts::PI * (j as f64) / (n as f64);
                let phi1 = std::f64::consts::PI * ((j + 1) as f64) / (n as f64);

                let p00 = Vec3::new(
                    theta0.sin() * phi0.cos(),
                    theta0.sin() * phi0.sin(),
                    theta0.cos(),
                );
                let p10 = Vec3::new(
                    theta1.sin() * phi0.cos(),
                    theta1.sin() * phi0.sin(),
                    theta1.cos(),
                );
                let p01 = Vec3::new(
                    theta0.sin() * phi1.cos(),
                    theta0.sin() * phi1.sin(),
                    theta0.cos(),
                );
                let p11 = Vec3::new(
                    theta1.sin() * phi1.cos(),
                    theta1.sin() * phi1.sin(),
                    theta1.cos(),
                );

                if i > 0 {
                    triangles.push(Triangle::new(p00, p10, p01));
                }
                if i < n - 1 {
                    triangles.push(Triangle::new(p10, p11, p01));
                }
            }
        }

        let bbox_min = Vec3::new(-1.0, -1.0, -1.0);
        let bbox_max = Vec3::new(1.0, 1.0, 1.0);

        Self {
            triangles,
            bbox_min,
            bbox_max,
        }
    }

    /// Generate a watertight NACA airfoil extruded into 3D.
    ///
    /// Creates a closed volume with:
    /// - Upper and lower surface panels
    /// - Two span-end cap faces
    /// - Leading/trailing edge connectivity (the NACA profile is inherently
    ///   closed at LE/TE since upper and lower surfaces meet there)
    pub fn naca_airfoil_3d(
        chord: f64,
        span: f64,
        thickness: f64,
        n_chord: usize,
        n_span: usize,
    ) -> Self {
        let mut triangles = Vec::new();

        // Generate NACA 4-digit symmetric airfoil profile points.
        // We generate points from trailing edge (x=chord) around the upper
        // surface to the leading edge (x=0) and back along the lower surface
        // to trailing edge, forming a closed loop.
        let n_half = n_chord;

        // Upper surface points: TE -> LE (x goes chord -> 0)
        let mut upper_pts: Vec<(f64, f64)> = Vec::with_capacity(n_half + 1);
        // Lower surface points: LE -> TE (x goes 0 -> chord)
        let mut lower_pts: Vec<(f64, f64)> = Vec::with_capacity(n_half + 1);

        for i in 0..=n_half {
            let t_param = i as f64 / n_half as f64;
            // Cosine spacing for better LE resolution
            let x = chord * (1.0 + (std::f64::consts::PI * t_param).cos()) / 2.0;
            let xt = x / chord;
            let yt = 5.0
                * thickness
                * chord
                * (0.2969 * xt.sqrt() - 0.1260 * xt - 0.3516 * xt.powi(2) + 0.2843 * xt.powi(3)
                    - 0.1015 * xt.powi(4));
            upper_pts.push((x, yt));
        }
        // Lower surface: from LE back to TE (skip LE point to avoid duplicate)
        for i in 1..=n_half {
            let t_param = i as f64 / n_half as f64;
            let x = chord * (1.0 - (std::f64::consts::PI * t_param).cos()) / 2.0;
            let xt = x / chord;
            let yt = 5.0
                * thickness
                * chord
                * (0.2969 * xt.sqrt() - 0.1260 * xt - 0.3516 * xt.powi(2) + 0.2843 * xt.powi(3)
                    - 0.1015 * xt.powi(4));
            lower_pts.push((x, -yt));
        }

        // Full closed profile loop (going around: TE upper -> LE -> TE lower -> close)
        let mut profile: Vec<(f64, f64)> = Vec::new();
        profile.extend_from_slice(&upper_pts); // TE -> LE (upper)
        profile.extend_from_slice(&lower_pts); // LE -> TE (lower)
                                               // The loop is closed: profile[0] and profile[last] are both at TE
        let n_profile = profile.len();

        // Extrude along span (z-direction)
        for j in 0..n_span {
            let z0 = -span / 2.0 + span * (j as f64 / n_span as f64);
            let z1 = -span / 2.0 + span * ((j + 1) as f64 / n_span as f64);

            for i in 0..n_profile {
                let i_next = (i + 1) % n_profile;

                let (x0, y0) = profile[i];
                let (x1, y1) = profile[i_next];

                let p00 = Vec3::new(x0, y0, z0);
                let p10 = Vec3::new(x1, y1, z0);
                let p01 = Vec3::new(x0, y0, z1);
                let p11 = Vec3::new(x1, y1, z1);

                triangles.push(Triangle::new(p00, p10, p01));
                triangles.push(Triangle::new(p10, p11, p01));
            }
        }

        // End caps (z = -span/2 and z = +span/2)
        // Use a fan from the centroid of the profile
        let centroid_x: f64 = profile.iter().map(|(x, _)| x).sum::<f64>() / n_profile as f64;
        let centroid_y: f64 = profile.iter().map(|(_, y)| y).sum::<f64>() / n_profile as f64;

        let z_min = -span / 2.0;
        let z_max = span / 2.0;

        let cap_center_min = Vec3::new(centroid_x, centroid_y, z_min);
        let cap_center_max = Vec3::new(centroid_x, centroid_y, z_max);

        for i in 0..n_profile {
            let i_next = (i + 1) % n_profile;
            let (x0, y0) = profile[i];
            let (x1, y1) = profile[i_next];

            // z_min cap (normal points in -z, so wind CCW from -z view)
            let p0 = Vec3::new(x0, y0, z_min);
            let p1 = Vec3::new(x1, y1, z_min);
            triangles.push(Triangle::new(cap_center_min, p1, p0));

            // z_max cap (normal points in +z)
            let p0 = Vec3::new(x0, y0, z_max);
            let p1 = Vec3::new(x1, y1, z_max);
            triangles.push(Triangle::new(cap_center_max, p0, p1));
        }

        // Compute accurate bounding box
        let mut bbox_min = Vec3::new(f64::MAX, f64::MAX, f64::MAX);
        let mut bbox_max = Vec3::new(f64::MIN, f64::MIN, f64::MIN);
        for tri in &triangles {
            for v in &tri.vertices {
                for d in 0..3 {
                    if v[d] < bbox_min[d] {
                        bbox_min[d] = v[d];
                    }
                    if v[d] > bbox_max[d] {
                        bbox_max[d] = v[d];
                    }
                }
            }
        }

        Self {
            triangles,
            bbox_min,
            bbox_max,
        }
    }

    /// Compute the minimum distance from a point to any triangle in the mesh.
    pub fn min_distance_to_point(&self, p: &Vec3) -> f64 {
        self.triangles
            .iter()
            .map(|tri| tri.distance_to_point(p))
            .fold(f64::MAX, f64::min)
    }

    /// Compute signed distance: negative inside, positive outside.
    /// Uses the closest triangle's normal to determine sign.
    pub fn signed_distance_to_point(&self, p: &Vec3) -> f64 {
        let mut min_dist = f64::MAX;
        let mut best_signed = f64::MAX;

        for tri in &self.triangles {
            let dist = tri.distance_to_point(p);
            if dist < min_dist {
                min_dist = dist;
                best_signed = tri.signed_distance_to_point(p);
            }
        }

        best_signed
    }
}

/// Cell type in the immersed boundary grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellType {
    /// Fluid cell — full Navier-Stokes equations apply.
    Fluid,
    /// Solid cell — inside the CAD body.
    Solid,
    /// Boundary cell — on or near the immersed boundary surface.
    Boundary,
}

/// Structured Cartesian grid for the CFD domain.
#[derive(Debug, Clone)]
pub struct CartesianGrid {
    /// Number of cells in each direction.
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Cell sizes.
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// Domain origin (minimum corner).
    pub origin: Vec3,
    /// Cell types (nx * ny * nz), stored in row-major order [z][y][x].
    pub cell_types: Vec<CellType>,
}

impl CartesianGrid {
    /// Create a grid that encompasses the surface mesh with padding.
    pub fn from_surface_mesh(
        surface: &SurfaceMesh,
        nx: usize,
        ny: usize,
        nz: usize,
        padding: f64,
    ) -> Self {
        let extent = surface.bbox_max - surface.bbox_min;
        let center = (surface.bbox_min + surface.bbox_max) / 2.0;

        let domain_size = Vec3::new(
            extent.x + 2.0 * padding,
            extent.y + 2.0 * padding,
            extent.z + 2.0 * padding,
        );

        let origin = center - domain_size / 2.0;
        let dx = domain_size.x / nx as f64;
        let dy = domain_size.y / ny as f64;
        let dz = domain_size.z / nz as f64;

        let total_cells = nx * ny * nz;
        let cell_types = vec![CellType::Fluid; total_cells];

        let mut grid = Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            origin,
            cell_types,
        };

        grid.classify_cells(surface);

        grid
    }

    /// Create a uniform grid given domain bounds.
    pub fn new(origin: Vec3, size: Vec3, nx: usize, ny: usize, nz: usize) -> Self {
        let dx = size.x / nx as f64;
        let dy = size.y / ny as f64;
        let dz = size.z / nz as f64;
        let total_cells = nx * ny * nz;
        let cell_types = vec![CellType::Fluid; total_cells];

        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            origin,
            cell_types,
        }
    }

    /// Get the flat index for cell (i, j, k).
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        k * self.ny * self.nx + j * self.nx + i
    }

    /// Get the cell center position.
    #[inline]
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> Vec3 {
        Vec3::new(
            self.origin.x + (i as f64 + 0.5) * self.dx,
            self.origin.y + (j as f64 + 0.5) * self.dy,
            self.origin.z + (k as f64 + 0.5) * self.dz,
        )
    }

    /// Total number of cells.
    pub fn total_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Classify cells using signed-distance from the surface mesh.
    ///
    /// Strategy:
    /// - Compute signed distance from each cell center to the surface.
    /// - Cells whose center is within half a cell-diagonal of the surface
    ///   are **Boundary** — the surface passes through or very near them.
    /// - Cells with signed_distance < 0 and farther away are **Solid** (fully inside).
    /// - Everything else is **Fluid**.
    ///
    /// Using 0.5 * cell_diagonal keeps the boundary layer thin (roughly one
    /// cell thick) so that nearby fluid cells retain their velocity vectors
    /// and are not erroneously zeroed out.
    fn classify_cells(&mut self, surface: &SurfaceMesh) {
        use rayon::prelude::*;

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let origin = self.origin;
        let dx = self.dx;
        let dy = self.dy;
        let dz = self.dz;
        let cell_diag = (dx * dx + dy * dy + dz * dz).sqrt();
        // Boundary layer thickness: use half the cell diagonal so that only
        // cells whose centers are within ~half a cell of the surface are
        // marked Boundary.  This keeps the immersed-boundary band thin and
        // avoids swallowing nearby fluid cells.
        let boundary_threshold = cell_diag * 0.5;

        let cell_types: Vec<CellType> = (0..nz)
            .into_par_iter()
            .flat_map(|k| {
                let mut row = Vec::with_capacity(ny * nx);
                for j in 0..ny {
                    for i in 0..nx {
                        let center = Vec3::new(
                            origin.x + (i as f64 + 0.5) * dx,
                            origin.y + (j as f64 + 0.5) * dy,
                            origin.z + (k as f64 + 0.5) * dz,
                        );

                        let signed_dist = surface.signed_distance_to_point(&center);
                        let abs_dist = signed_dist.abs();

                        let cell_type = if abs_dist < boundary_threshold {
                            // Surface passes through (or very near) this cell
                            CellType::Boundary
                        } else if signed_dist < 0.0 {
                            // Fully inside the body
                            CellType::Solid
                        } else {
                            CellType::Fluid
                        };

                        row.push(cell_type);
                    }
                }
                row
            })
            .collect();

        self.cell_types = cell_types;

        // Count for diagnostics
        let n_solid = self
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Solid)
            .count();
        let n_boundary = self
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Boundary)
            .count();
        let n_fluid = self
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Fluid)
            .count();

        log::info!(
            "Cell classification: {} fluid, {} boundary, {} solid (threshold={:.4})",
            n_fluid,
            n_boundary,
            n_solid,
            boundary_threshold
        );
    }

    /// Get the 6 face-adjacent neighbors, clamped to grid bounds.
    pub fn neighbors_6(&self, i: usize, j: usize, k: usize) -> Vec<(usize, usize, usize)> {
        let mut n = Vec::with_capacity(6);
        if i > 0 {
            n.push((i - 1, j, k));
        }
        if i < self.nx - 1 {
            n.push((i + 1, j, k));
        }
        if j > 0 {
            n.push((i, j - 1, k));
        }
        if j < self.ny - 1 {
            n.push((i, j + 1, k));
        }
        if k > 0 {
            n.push((i, j, k - 1));
        }
        if k < self.nz - 1 {
            n.push((i, j, k + 1));
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_airfoil_classification_has_boundary_cells() {
        let surface = SurfaceMesh::naca_airfoil_3d(1.0, 0.5, 0.12, 30, 10);
        let grid = CartesianGrid::from_surface_mesh(&surface, 40, 40, 20, 3.0);

        let n_boundary = grid
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Boundary)
            .count();
        let n_solid = grid
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Solid)
            .count();
        let n_fluid = grid
            .cell_types
            .iter()
            .filter(|&&c| c == CellType::Fluid)
            .count();

        println!(
            "Classification: {} fluid, {} boundary, {} solid (total={})",
            n_fluid,
            n_boundary,
            n_solid,
            grid.total_cells()
        );
        println!(
            "Grid: {}x{}x{}, dx={:.4}, dy={:.4}, dz={:.4}",
            grid.nx, grid.ny, grid.nz, grid.dx, grid.dy, grid.dz
        );

        // Must have at least some boundary cells for the airfoil to affect flow
        assert!(
            n_boundary > 0,
            "Expected boundary cells but found 0! Airfoil has no effect on flow."
        );
        // Boundary cells should be a reasonable fraction (not too many, not too few)
        let boundary_pct = n_boundary as f64 / grid.total_cells() as f64 * 100.0;
        println!("Boundary cells: {:.1}% of total", boundary_pct);
        assert!(
            boundary_pct < 50.0,
            "Too many boundary cells ({:.1}%) - threshold may be too large",
            boundary_pct
        );
    }

    #[test]
    fn test_airfoil_is_watertight() {
        let surface = SurfaceMesh::naca_airfoil_3d(1.0, 0.5, 0.12, 30, 10);

        // A point inside the airfoil (center of chord, y=0, z=0) should have
        // negative signed distance
        let inside = Vec3::new(0.5, 0.0, 0.0);
        let sd = surface.signed_distance_to_point(&inside);
        println!("Signed distance at airfoil center: {:.6}", sd);
        assert!(
            sd < 0.0,
            "Point at airfoil center should be inside (negative signed distance), got {}",
            sd
        );

        // A point well outside should have positive signed distance
        let outside = Vec3::new(0.5, 1.0, 0.0);
        let sd_out = surface.signed_distance_to_point(&outside);
        println!("Signed distance at (0.5, 1.0, 0.0): {:.6}", sd_out);
        assert!(
            sd_out > 0.0,
            "Point outside airfoil should have positive signed distance, got {}",
            sd_out
        );
    }
}
