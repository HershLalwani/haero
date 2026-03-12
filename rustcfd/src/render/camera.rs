//! Orbital camera for 3D visualization.

use nalgebra::{Matrix4, Point3, Vector3};

/// An orbital camera that rotates around a target point.
#[derive(Debug, Clone)]
pub struct Camera {
    /// Camera position in world space.
    pub position: Point3<f32>,
    /// Point the camera looks at.
    pub target: Point3<f32>,
    /// Up direction.
    pub up: Vector3<f32>,
    /// Field of view in radians.
    pub fov: f32,
    /// Near clipping plane.
    pub near: f32,
    /// Far clipping plane.
    pub far: f32,
    /// Aspect ratio (width / height).
    pub aspect: f32,
    /// Orbital distance from target.
    pub distance: f32,
    /// Azimuth angle (horizontal rotation) in radians.
    pub azimuth: f32,
    /// Elevation angle (vertical rotation) in radians.
    pub elevation: f32,
}

impl Camera {
    pub fn new(target: Point3<f32>, distance: f32, aspect: f32) -> Self {
        Self {
            position: Point3::new(0.0, 0.0, distance),
            target,
            up: Vector3::new(0.0, 1.0, 0.0),
            fov: std::f32::consts::FRAC_PI_4,
            near: 0.01,
            far: 1000.0,
            aspect,
            distance,
            azimuth: 0.0,
            elevation: 0.3,
        }
    }

    /// Update the camera position based on orbital parameters.
    pub fn update(&mut self) {
        let x = self.distance * self.elevation.cos() * self.azimuth.sin();
        let y = self.distance * self.elevation.sin();
        let z = self.distance * self.elevation.cos() * self.azimuth.cos();

        self.position = Point3::new(self.target.x + x, self.target.y + y, self.target.z + z);
    }

    /// Rotate the camera by delta angles.
    pub fn rotate(&mut self, d_azimuth: f32, d_elevation: f32) {
        self.azimuth += d_azimuth;
        self.elevation = (self.elevation + d_elevation).clamp(
            -std::f32::consts::FRAC_PI_2 + 0.01,
            std::f32::consts::FRAC_PI_2 - 0.01,
        );
        self.update();
    }

    /// Zoom the camera.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).max(0.1).min(500.0);
        self.update();
    }

    /// Pan the camera target.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let forward = (self.target - self.position).normalize();
        let right = forward.cross(&self.up).normalize();
        let up = right.cross(&forward);

        let scale = self.distance * 0.002;
        self.target += right * dx * scale + up * dy * scale;
        self.update();
    }

    /// Get the view matrix.
    pub fn view_matrix(&self) -> Matrix4<f32> {
        Matrix4::look_at_rh(&self.position, &self.target, &self.up)
    }

    /// Get the projection matrix.
    pub fn projection_matrix(&self) -> Matrix4<f32> {
        Matrix4::new_perspective(self.aspect, self.fov, self.near, self.far)
    }

    /// Get the combined view-projection matrix.
    pub fn view_projection_matrix(&self) -> Matrix4<f32> {
        self.projection_matrix() * self.view_matrix()
    }
}
