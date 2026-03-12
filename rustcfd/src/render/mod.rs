//! 3D rendering engine for CFD visualization using wgpu.
//!
//! Renders:
//! - CAD surface mesh colored by pressure coefficient or velocity magnitude
//! - Flow field slices with velocity vectors
//! - Streamlines
//! - Isosurfaces of pressure or vorticity

pub mod camera;
pub mod gpu;
pub mod pipeline;

pub use camera::Camera;
pub use gpu::GpuRenderer;
pub use pipeline::RenderData;
