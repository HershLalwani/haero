//! RustCFD — Navier-Stokes CFD solver with 3D visualization.
//!
//! A Rust application that solves the incompressible Navier-Stokes equations
//! on a Cartesian grid using the immersed boundary method, and displays
//! aerodynamic effects on CAD models loaded from STL files.
//!
//! # Architecture
//!
//! - `math`: Linear algebra, sparse matrices, CG solver
//! - `mesh`: STL loading, Cartesian grid, immersed boundary classification
//! - `solver`: Fractional-step incompressible N-S solver
//! - `aero`: Aerodynamic force and coefficient computation
//! - `render`: wgpu-based 3D rendering with Phong shading
//! - `app`: Application state and egui GUI

pub mod math;
pub mod mesh;
pub mod solver;
pub mod aero;
pub mod render;
pub mod app;
