//! RustCFD — Main entry point.
//!
//! Launches the windowed application with the Navier-Stokes solver
//! and 3D visualization engine.

use rustcfd::app::{AppState, GuiState};
use rustcfd::math::Vec3;
use rustcfd::render::Camera;
use rustcfd::render::GpuRenderer;
use rustcfd::solver::SimParams;

use nalgebra::Point3;
use std::sync::Arc;
use std::time::Instant;
use winit::{
    event::*,
    event_loop::EventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::WindowBuilder,
};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .init();

    log::info!("RustCFD - Navier-Stokes CFD Solver starting...");

    // Parse command line args
    let args: Vec<String> = std::env::args().collect();
    let stl_path = args.get(1).cloned();

    pollster::block_on(run(stl_path));
}

async fn run(stl_path: Option<String>) {
    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let window = WindowBuilder::new()
        .with_title("RustCFD - Navier-Stokes Aero Solver")
        .with_inner_size(winit::dpi::LogicalSize::new(1400, 900))
        .build(&event_loop)
        .expect("Failed to create window");

    let window = Arc::new(window);

    // Initialize renderer
    let mut renderer = GpuRenderer::new(window.clone()).await;

    // Initialize GUI (egui)
    let mut egui_state = egui_winit::State::new(
        egui::Context::default(),
        egui::ViewportId::ROOT,
        &window,
        None,
        None,
    );
    let mut egui_renderer = egui_wgpu::Renderer::new(
        &renderer.device,
        renderer.surface_config.format,
        None,
        1,
    );

    // Initialize camera
    let size = window.inner_size();
    let mut camera = Camera::new(
        Point3::new(0.5, 0.0, 0.0),
        5.0,
        size.width as f32 / size.height.max(1) as f32,
    );
    camera.update();

    // Initialize simulation
    let mut gui = GuiState::default();
    let params = make_sim_params(&gui);

    let mut app_state = if let Some(ref path) = stl_path {
        gui.stl_path = path.clone();
        gui.use_builtin_model = false;
        match AppState::new_from_stl(path, gui.grid_resolution as usize, params.clone()) {
            Ok(state) => state,
            Err(e) => {
                log::error!("Failed to load STL: {}. Using default airfoil.", e);
                gui.use_builtin_model = true;
                AppState::new_with_airfoil(gui.grid_resolution as usize, params)
            }
        }
    } else {
        AppState::new_with_airfoil(gui.grid_resolution as usize, params)
    };

    // Timing
    let mut last_frame = Instant::now();
    let mut frame_count = 0u32;
    let mut fps_timer = Instant::now();

    // Mouse state for camera control
    let mut mouse_pressed = false;
    let mut mouse_right_pressed = false;
    let mut last_mouse_pos: Option<(f64, f64)> = None;

    // Build initial render data
    let render_data = app_state.build_render_data(
        gui.color_mode,
        gui.slice_axis,
        gui.slice_position as f64,
        gui.show_vectors,
    );
    renderer.update_render_data(&render_data);

    event_loop
        .run(move |event, elwt| {
            match event {
                Event::WindowEvent { event, window_id } if window_id == window.id() => {
                    // Let egui handle events first
                    let egui_response = egui_state.on_window_event(&window, &event);
                    if egui_response.consumed {
                        return;
                    }

                    match event {
                        WindowEvent::CloseRequested => {
                            elwt.exit();
                        }
                        WindowEvent::Resized(physical_size) => {
                            renderer.resize(physical_size.width, physical_size.height);
                            camera.aspect =
                                physical_size.width as f32 / physical_size.height.max(1) as f32;
                            camera.update();
                        }
                        WindowEvent::KeyboardInput {
                            event:
                                KeyEvent {
                                    physical_key: PhysicalKey::Code(keycode),
                                    state: ElementState::Pressed,
                                    ..
                                },
                            ..
                        } => match keycode {
                            KeyCode::Space => {
                                gui.running = !gui.running;
                            }
                            KeyCode::KeyR => {
                                gui.reset = true;
                            }
                            KeyCode::KeyS => {
                                gui.single_step = true;
                            }
                            KeyCode::Escape => {
                                elwt.exit();
                            }
                            _ => {}
                        },
                        WindowEvent::MouseInput { state, button, .. } => {
                            match button {
                                MouseButton::Left => {
                                    mouse_pressed = state == ElementState::Pressed;
                                }
                                MouseButton::Right => {
                                    mouse_right_pressed = state == ElementState::Pressed;
                                }
                                _ => {}
                            }
                            if state == ElementState::Released {
                                last_mouse_pos = None;
                            }
                        }
                        WindowEvent::CursorMoved { position, .. } => {
                            if let Some((lx, ly)) = last_mouse_pos {
                                let dx = (position.x - lx) as f32;
                                let dy = (position.y - ly) as f32;

                                if mouse_pressed {
                                    camera.rotate(-dx * 0.005, -dy * 0.005);
                                }
                                if mouse_right_pressed {
                                    camera.pan(-dx, dy);
                                }
                            }
                            last_mouse_pos = Some((position.x, position.y));
                        }
                        WindowEvent::MouseWheel { delta, .. } => {
                            let scroll = match delta {
                                MouseScrollDelta::LineDelta(_, y) => y,
                                MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.01,
                            };
                            camera.zoom(1.0 - scroll * 0.1);
                        }
                        WindowEvent::RedrawRequested => {
                            let now = Instant::now();
                            let _dt = now.duration_since(last_frame).as_secs_f32();
                            last_frame = now;

                            // FPS counter
                            frame_count += 1;
                            let fps_elapsed = now.duration_since(fps_timer).as_secs_f32();
                            if fps_elapsed >= 1.0 {
                                gui.fps = frame_count as f32 / fps_elapsed;
                                frame_count = 0;
                                fps_timer = now;
                            }

                            // Handle reset
                            if gui.reset {
                                gui.reset = false;
                                let params = make_sim_params(&gui);
                                if gui.use_builtin_model {
                                    app_state = AppState::new_with_airfoil(
                                        gui.grid_resolution as usize,
                                        params,
                                    );
                                } else if !gui.stl_path.is_empty() {
                                    match AppState::new_from_stl(
                                        &gui.stl_path,
                                        gui.grid_resolution as usize,
                                        params,
                                    ) {
                                        Ok(state) => app_state = state,
                                        Err(e) => log::error!("Failed to load STL: {}", e),
                                    }
                                } else {
                                    app_state.reset(gui.grid_resolution as usize, params);
                                }
                                gui.cl_history.clear();
                                gui.cd_history.clear();
                            }

                            // Run simulation steps
                            if gui.running || gui.single_step {
                                app_state.solver.params.freestream = freestream_from_gui(&gui);
                                app_state.solver.params.viscosity = gui.viscosity as f64;

                                app_state.step();
                                gui.single_step = false;

                                // Compute aero
                                gui.aero = app_state.compute_aero();
                                gui.sim_time = app_state.solver.time;
                                gui.sim_step = app_state.solver.step;
                                gui.max_divergence = app_state.solver.max_divergence();
                                gui.dt = app_state.solver.compute_dt();

                                // Record history (every 10 steps)
                                if app_state.solver.step % 10 == 0 {
                                    gui.cl_history.push(gui.aero.cl);
                                    gui.cd_history.push(gui.aero.cd);
                                    if gui.cl_history.len() > 500 {
                                        gui.cl_history.remove(0);
                                        gui.cd_history.remove(0);
                                    }
                                }

                                // Update render data
                                let render_data = app_state.build_render_data(
                                    gui.color_mode,
                                    gui.slice_axis,
                                    gui.slice_position as f64,
                                    gui.show_vectors,
                                );
                                renderer.update_render_data(&render_data);
                            }

                            // Update camera
                            renderer.update_camera(&camera);

                            // Run egui
                            let raw_input = egui_state.take_egui_input(&window);
                            let egui_ctx = egui_state.egui_ctx().clone();
                            let full_output = egui_ctx.run(raw_input, |ctx| {
                                gui.draw(ctx);
                            });

                            egui_state
                                .handle_platform_output(&window, full_output.platform_output);

                            let paint_jobs = egui_ctx.tessellate(
                                full_output.shapes,
                                full_output.pixels_per_point,
                            );

                            let screen_descriptor = egui_wgpu::ScreenDescriptor {
                                size_in_pixels: [
                                    renderer.surface_config.width,
                                    renderer.surface_config.height,
                                ],
                                pixels_per_point: window.scale_factor() as f32,
                            };

                            for (id, delta) in &full_output.textures_delta.set {
                                egui_renderer.update_texture(
                                    &renderer.device,
                                    &renderer.queue,
                                    *id,
                                    delta,
                                );
                            }

                            match renderer.surface.get_current_texture() {
                                Ok(output) => {
                                    let view = output.texture.create_view(
                                        &wgpu::TextureViewDescriptor::default(),
                                    );

                                    let mut encoder = renderer.device.create_command_encoder(
                                        &wgpu::CommandEncoderDescriptor {
                                            label: Some("Main Encoder"),
                                        },
                                    );

                                    // 3D scene pass
                                    {
                                        let mut pass = encoder.begin_render_pass(
                                            &wgpu::RenderPassDescriptor {
                                                label: Some("3D Scene Pass"),
                                                color_attachments: &[Some(
                                                    wgpu::RenderPassColorAttachment {
                                                        view: &view,
                                                        resolve_target: None,
                                                        ops: wgpu::Operations {
                                                            load: wgpu::LoadOp::Clear(
                                                                wgpu::Color {
                                                                    r: 0.08,
                                                                    g: 0.08,
                                                                    b: 0.12,
                                                                    a: 1.0,
                                                                },
                                                            ),
                                                            store: wgpu::StoreOp::Store,
                                                        },
                                                    },
                                                )],
                                                depth_stencil_attachment: Some(
                                                    wgpu::RenderPassDepthStencilAttachment {
                                                        view: &renderer.depth_texture,
                                                        depth_ops: Some(wgpu::Operations {
                                                            load: wgpu::LoadOp::Clear(1.0),
                                                            store: wgpu::StoreOp::Store,
                                                        }),
                                                        stencil_ops: None,
                                                    },
                                                ),
                                                timestamp_writes: None,
                                                occlusion_query_set: None,
                                            },
                                        );

                                        if gui.show_slice {
                                            if let Some(ref buffer) =
                                                renderer.slice_vertex_buffer
                                            {
                                                pass.set_pipeline(&renderer.render_pipeline);
                                                pass.set_bind_group(
                                                    0,
                                                    &renderer.uniform_bind_group,
                                                    &[],
                                                );
                                                pass.set_vertex_buffer(0, buffer.slice(..));
                                                pass.draw(
                                                    0..renderer.slice_vertex_count,
                                                    0..1,
                                                );
                                            }
                                        }

                                        if gui.show_surface {
                                            if let Some(ref buffer) =
                                                renderer.surface_vertex_buffer
                                            {
                                                pass.set_pipeline(&renderer.render_pipeline);
                                                pass.set_bind_group(
                                                    0,
                                                    &renderer.uniform_bind_group,
                                                    &[],
                                                );
                                                pass.set_vertex_buffer(0, buffer.slice(..));
                                                pass.draw(
                                                    0..renderer.surface_vertex_count,
                                                    0..1,
                                                );
                                            }
                                        }

                                        if gui.show_vectors {
                                            if let Some(ref buffer) =
                                                renderer.flow_vertex_buffer
                                            {
                                                pass.set_pipeline(&renderer.line_pipeline);
                                                pass.set_bind_group(
                                                    0,
                                                    &renderer.uniform_bind_group,
                                                    &[],
                                                );
                                                pass.set_vertex_buffer(0, buffer.slice(..));
                                                pass.draw(
                                                    0..renderer.flow_vertex_count,
                                                    0..1,
                                                );
                                            }
                                        }
                                    }

                                    // egui overlay pass
                                    egui_renderer.update_buffers(
                                        &renderer.device,
                                        &renderer.queue,
                                        &mut encoder,
                                        &paint_jobs,
                                        &screen_descriptor,
                                    );

                                    {
                                        let mut pass = encoder.begin_render_pass(
                                            &wgpu::RenderPassDescriptor {
                                                label: Some("egui Pass"),
                                                color_attachments: &[Some(
                                                    wgpu::RenderPassColorAttachment {
                                                        view: &view,
                                                        resolve_target: None,
                                                        ops: wgpu::Operations {
                                                            load: wgpu::LoadOp::Load,
                                                            store: wgpu::StoreOp::Store,
                                                        },
                                                    },
                                                )],
                                                depth_stencil_attachment: None,
                                                timestamp_writes: None,
                                                occlusion_query_set: None,
                                            },
                                        );

                                        egui_renderer.render(
                                            &mut pass,
                                            &paint_jobs,
                                            &screen_descriptor,
                                        );
                                    }

                                    renderer.queue.submit(std::iter::once(encoder.finish()));
                                    output.present();
                                }
                                Err(
                                    wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated,
                                ) => {
                                    let size = window.inner_size();
                                    renderer.resize(size.width, size.height);
                                }
                                Err(wgpu::SurfaceError::OutOfMemory) => {
                                    log::error!("Out of GPU memory");
                                    elwt.exit();
                                }
                                Err(e) => {
                                    log::warn!("Surface error: {:?}", e);
                                }
                            }

                            for id in &full_output.textures_delta.free {
                                egui_renderer.free_texture(id);
                            }
                        }
                        _ => {}
                    }
                }
                Event::AboutToWait => {
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .expect("Event loop error");
}

/// Build SimParams from the GUI state.
fn make_sim_params(gui: &GuiState) -> SimParams {
    SimParams {
        viscosity: gui.viscosity as f64,
        density: 1.225,
        dt: 0.001,
        freestream: freestream_from_gui(gui),
        max_pressure_iters: 500,
        pressure_tol: 1e-6,
        cfl: 0.5,
    }
}

/// Compute freestream vector from speed and angle of attack.
fn freestream_from_gui(gui: &GuiState) -> Vec3 {
    let aoa_rad = (gui.angle_of_attack as f64).to_radians();
    Vec3::new(
        gui.freestream_speed as f64 * aoa_rad.cos(),
        gui.freestream_speed as f64 * aoa_rad.sin(),
        0.0,
    )
}
