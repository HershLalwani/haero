//! GUI overlay using egui for simulation controls and diagnostics.

use crate::aero::AeroCoefficients;
use crate::render::pipeline::{ColorMode, SliceAxis};

/// GUI state and controls.
#[derive(Debug)]
pub struct GuiState {
    /// Whether the simulation is running.
    pub running: bool,
    /// Single-step mode.
    pub single_step: bool,
    /// Reset requested.
    pub reset: bool,
    /// Visualization color mode.
    pub color_mode: ColorMode,
    /// Slice axis for flow visualization.
    pub slice_axis: SliceAxis,
    /// Slice position (normalized 0..1 along the axis).
    pub slice_position: f32,
    /// Show velocity vectors.
    pub show_vectors: bool,
    /// Show surface mesh.
    pub show_surface: bool,
    /// Show flow field slice.
    pub show_slice: bool,
    /// Freestream velocity magnitude.
    pub freestream_speed: f32,
    /// Angle of attack (degrees).
    pub angle_of_attack: f32,
    /// Grid resolution.
    pub grid_resolution: u32,
    /// Viscosity.
    pub viscosity: f32,
    /// STL file path.
    pub stl_path: String,
    /// Use built-in airfoil model.
    pub use_builtin_model: bool,
    /// Last computed aero coefficients.
    pub aero: AeroCoefficients,
    /// Solver diagnostics.
    pub sim_time: f64,
    pub sim_step: usize,
    pub max_divergence: f64,
    pub dt: f64,
    /// History for plotting.
    pub cl_history: Vec<f64>,
    pub cd_history: Vec<f64>,
    /// Frames per second.
    pub fps: f32,
}

impl Default for GuiState {
    fn default() -> Self {
        Self {
            running: false,
            single_step: false,
            reset: false,
            color_mode: ColorMode::Pressure,
            slice_axis: SliceAxis::Z,
            slice_position: 0.5,
            show_vectors: true,
            show_surface: true,
            show_slice: true,
            freestream_speed: 10.0,
            angle_of_attack: 5.0,
            grid_resolution: 40,
            viscosity: 1.5e-5,
            stl_path: String::new(),
            use_builtin_model: true,
            aero: AeroCoefficients::default(),
            sim_time: 0.0,
            sim_step: 0,
            max_divergence: 0.0,
            dt: 0.0,
            cl_history: Vec::new(),
            cd_history: Vec::new(),
            fps: 0.0,
        }
    }
}

impl GuiState {
    /// Draw the GUI using egui.
    pub fn draw(&mut self, ctx: &egui::Context) {
        // Left panel: simulation controls
        egui::SidePanel::left("controls")
            .default_width(280.0)
            .show(ctx, |ui| {
                ui.heading("RustCFD - Navier-Stokes Solver");
                ui.separator();

                // Simulation controls
                ui.heading("Simulation");
                ui.horizontal(|ui| {
                    if ui
                        .button(if self.running { "Pause" } else { "Run" })
                        .clicked()
                    {
                        self.running = !self.running;
                    }
                    if ui.button("Step").clicked() {
                        self.single_step = true;
                    }
                    if ui.button("Reset").clicked() {
                        self.reset = true;
                        self.running = false;
                    }
                });

                ui.separator();
                ui.heading("Flow Parameters");

                ui.horizontal(|ui| {
                    ui.label("Freestream (m/s):");
                    ui.add(
                        egui::DragValue::new(&mut self.freestream_speed)
                            .speed(0.1)
                            .clamp_range(0.1..=100.0),
                    );
                });

                ui.horizontal(|ui| {
                    ui.label("AoA (deg):");
                    ui.add(
                        egui::DragValue::new(&mut self.angle_of_attack)
                            .speed(0.1)
                            .clamp_range(-30.0..=30.0),
                    );
                });

                ui.horizontal(|ui| {
                    ui.label("Viscosity:");
                    ui.add(
                        egui::DragValue::new(&mut self.viscosity)
                            .speed(1e-6)
                            .clamp_range(1e-7..=1e-2),
                    );
                });

                ui.horizontal(|ui| {
                    ui.label("Grid resolution:");
                    ui.add(
                        egui::DragValue::new(&mut self.grid_resolution)
                            .speed(1)
                            .clamp_range(10..=200),
                    );
                });

                ui.separator();
                ui.heading("Model");

                ui.checkbox(&mut self.use_builtin_model, "Use built-in NACA airfoil");
                if !self.use_builtin_model {
                    ui.horizontal(|ui| {
                        ui.label("STL file:");
                        ui.text_edit_singleline(&mut self.stl_path);
                    });
                }

                ui.separator();
                ui.heading("Visualization");

                ui.horizontal(|ui| {
                    ui.label("Color by:");
                    egui::ComboBox::from_label("")
                        .selected_text(match self.color_mode {
                            ColorMode::Pressure => "Pressure",
                            ColorMode::Velocity => "Velocity",
                            ColorMode::Vorticity => "Vorticity",
                            ColorMode::Mach => "Mach Number",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.color_mode,
                                ColorMode::Pressure,
                                "Pressure",
                            );
                            ui.selectable_value(
                                &mut self.color_mode,
                                ColorMode::Velocity,
                                "Velocity",
                            );
                            ui.selectable_value(
                                &mut self.color_mode,
                                ColorMode::Vorticity,
                                "Vorticity",
                            );
                            ui.selectable_value(
                                &mut self.color_mode,
                                ColorMode::Mach,
                                "Mach Number",
                            );
                        });
                });

                ui.checkbox(&mut self.show_surface, "Show surface mesh");
                ui.checkbox(&mut self.show_vectors, "Show velocity vectors");
                ui.checkbox(&mut self.show_slice, "Show flow slice");

                if self.show_slice || self.show_vectors {
                    ui.horizontal(|ui| {
                        ui.label("Slice axis:");
                        egui::ComboBox::from_label(" ")
                            .selected_text(match self.slice_axis {
                                SliceAxis::X => "X",
                                SliceAxis::Y => "Y",
                                SliceAxis::Z => "Z",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.slice_axis, SliceAxis::X, "X");
                                ui.selectable_value(&mut self.slice_axis, SliceAxis::Y, "Y");
                                ui.selectable_value(&mut self.slice_axis, SliceAxis::Z, "Z");
                            });
                    });

                    ui.horizontal(|ui| {
                        ui.label("Slice position:");
                        ui.add(egui::Slider::new(&mut self.slice_position, 0.0..=1.0));
                    });
                }
            });

        // Right panel: diagnostics
        egui::SidePanel::right("diagnostics")
            .default_width(250.0)
            .show(ctx, |ui| {
                ui.heading("Aerodynamic Coefficients");
                ui.separator();

                ui.label(format!("Lift (CL):  {:.4}", self.aero.cl));
                ui.label(format!("Drag (CD):  {:.4}", self.aero.cd));
                ui.label(format!(
                    "L/D:        {:.2}",
                    if self.aero.cd.abs() > 1e-10 {
                        self.aero.cl / self.aero.cd
                    } else {
                        0.0
                    }
                ));
                ui.label(format!("Moment (CM): {:.4}", self.aero.cm));

                ui.separator();
                ui.label(format!("Lift Force:  {:.3} N", self.aero.lift));
                ui.label(format!("Drag Force:  {:.3} N", self.aero.drag));
                ui.label(format!("Side Force:  {:.3} N", self.aero.side_force));

                ui.separator();
                ui.heading("Solver Diagnostics");
                ui.label(format!("Time:       {:.6} s", self.sim_time));
                ui.label(format!("Step:       {}", self.sim_step));
                ui.label(format!("dt:         {:.2e} s", self.dt));
                ui.label(format!("Max div:    {:.2e}", self.max_divergence));
                ui.label(format!("FPS:        {:.0}", self.fps));

                ui.separator();
                ui.label(format!("q_inf:      {:.2} Pa", self.aero.q_inf));
                ui.label(format!(
                    "Re (approx): {:.0}",
                    self.freestream_speed as f64 * 1.0 / self.viscosity as f64
                ));

                // CL/CD history plot
                if !self.cl_history.is_empty() {
                    ui.separator();
                    ui.heading("Convergence History");

                    let cl_points: Vec<[f64; 2]> = self
                        .cl_history
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| [i as f64, v])
                        .collect();

                    let cd_points: Vec<[f64; 2]> = self
                        .cd_history
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| [i as f64, v])
                        .collect();

                    let cl_line =
                        egui_plot::Line::new(egui_plot::PlotPoints::from(cl_points)).name("CL");
                    let cd_line =
                        egui_plot::Line::new(egui_plot::PlotPoints::from(cd_points)).name("CD");

                    egui_plot::Plot::new("convergence_plot")
                        .height(150.0)
                        .show(ui, |plot_ui| {
                            plot_ui.line(cl_line);
                            plot_ui.line(cd_line);
                        });
                }
            });
    }
}
