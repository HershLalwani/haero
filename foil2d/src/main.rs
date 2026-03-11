use macroquad::prelude::*;
use std::f64::consts::PI;

// ── Geometry types ──────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct Vec2d {
    x: f64,
    y: f64,
}

impl Vec2d {
    fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    fn len(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

// ── NACA 4-digit airfoil generation ─────────────────────────────────────────

/// Generate a NACA 4-digit airfoil as a closed polygon of points.
/// `m` = max camber, `p` = location of max camber, `t` = max thickness.
/// Points go from trailing edge along the upper surface to the leading edge,
/// then back along the lower surface to the trailing edge.
fn naca4_points(m: f64, p: f64, t: f64, n: usize) -> Vec<Vec2d> {
    let half = n / 2;

    // cosine-spaced x coordinates (clusters points near LE and TE)
    let xs: Vec<f64> = (0..=half)
        .map(|i| {
            let beta = PI * i as f64 / half as f64;
            0.5 * (1.0 - beta.cos())
        })
        .collect();

    let thickness = |x: f64| -> f64 {
        5.0 * t
            * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x
                + 0.2843 * x * x * x
                - 0.1015 * x * x * x * x)
    };

    let camber_and_gradient = |x: f64| -> (f64, f64) {
        if p < 1e-9 {
            return (0.0, 0.0);
        }
        if x < p {
            let yc = m / (p * p) * (2.0 * p * x - x * x);
            let dyc = 2.0 * m / (p * p) * (p - x);
            (yc, dyc)
        } else {
            let yc = m / ((1.0 - p) * (1.0 - p)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x);
            let dyc = 2.0 * m / ((1.0 - p) * (1.0 - p)) * (p - x);
            (yc, dyc)
        }
    };

    let mut upper = Vec::with_capacity(half + 1);
    let mut lower = Vec::with_capacity(half + 1);

    for &x in &xs {
        let yt = thickness(x);
        let (yc, dyc) = camber_and_gradient(x);
        let theta = dyc.atan();
        upper.push(Vec2d::new(x - yt * theta.sin(), yc + yt * theta.cos()));
        lower.push(Vec2d::new(x + yt * theta.sin(), yc - yt * theta.cos()));
    }

    // Build closed polygon: upper surface (TE→LE) then lower surface (LE→TE)
    let mut pts = Vec::with_capacity(2 * half + 1);
    for i in (0..=half).rev() {
        pts.push(upper[i]);
    }
    for i in 1..=half {
        pts.push(lower[i]);
    }
    pts
}

fn parse_naca4(code: &str) -> Option<(f64, f64, f64)> {
    if code.len() != 4 {
        return None;
    }
    let d: Vec<u32> = code.chars().filter_map(|c| c.to_digit(10)).collect();
    if d.len() != 4 {
        return None;
    }
    let m = d[0] as f64 / 100.0;
    let p = d[1] as f64 / 10.0;
    let t = (d[2] * 10 + d[3]) as f64 / 100.0;
    Some((m, p, t))
}

// ── Panel method (constant-strength vortex panel method) ────────────────────

struct PanelResult {
    /// pressure coefficient at each panel control point
    cp: Vec<f64>,
    /// lift coefficient
    cl: f64,
    /// control points (midpoint of each panel)
    control_pts: Vec<Vec2d>,
    /// outward unit normals at each panel
    normals: Vec<Vec2d>,
    /// tangent unit vectors at each panel
    tangents: Vec<Vec2d>,
}

/// Solve the inviscid flow around the airfoil using a constant-strength vortex
/// panel method (Kutta condition enforced).
///
/// `pts` – airfoil nodes (open polygon, first and last point are at TE).
/// `alpha` – angle of attack in radians.
fn panel_method(pts: &[Vec2d], alpha: f64) -> PanelResult {
    let n = pts.len() - 1; // number of panels

    // Free-stream unit vector
    let u_inf = Vec2d::new(alpha.cos(), alpha.sin());

    // Panel geometry
    let mut ctrl = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut tangents = Vec::with_capacity(n);
    let mut lengths = Vec::with_capacity(n);

    for i in 0..n {
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let mid = p1.add(p2).scale(0.5);
        ctrl.push(mid);
        let d = p2.sub(p1);
        let l = d.len();
        lengths.push(l);
        let tv = d.scale(1.0 / l);
        tangents.push(tv);
        // outward normal (for our ordering: upper TE→LE then lower LE→TE,
        // the CW-rotated tangent points outward)
        normals.push(Vec2d::new(tv.y, -tv.x));
    }

    // Build influence coefficient matrix A (n+1 x n+1) and RHS b.
    // Unknowns: gamma_j (vortex strength on each panel j), j=0..n-1
    // Extra equation: Kutta condition.
    let size = n + 1;
    let mut a = vec![0.0f64; size * size];
    let mut b = vec![0.0f64; size];

    // Helper: influence of panel j on control point i
    // Returns (a_n, a_t) = normal and tangential velocity induced by unit-strength
    // constant vortex panel j at control point of panel i.
    let influence = |i: usize, j: usize| -> (f64, f64) {
        if i == j {
            // Self-influence of constant vortex panel
            return (0.0, 0.5);
        }
        let xi = ctrl[i];
        let xj1 = pts[j];
        let xj2 = pts[j + 1];

        // Transform to local panel j frame
        let tj = tangents[j];
        let nj = normals[j];
        let d1 = xi.sub(xj1);

        let x1 = d1.dot(tj);
        let y1 = d1.dot(nj);
        let d2 = xi.sub(xj2);
        let x2 = d2.dot(tj);

        let r1sq = x1 * x1 + y1 * y1;
        let r2sq = x2 * x2 + y1 * y1;

        let theta1 = y1.atan2(x1);
        let theta2 = y1.atan2(x2);
        let dtheta = theta2 - theta1;

        let ln_ratio = if r1sq > 1e-30 && r2sq > 1e-30 {
            0.5 * (r1sq / r2sq).ln()
        } else {
            0.0
        };

        // Velocity in panel-j local frame due to unit constant-gamma panel
        let u_local = dtheta / (2.0 * PI);
        let v_local = -ln_ratio / (2.0 * PI);

        // Transform back to global frame
        let vel = tj.scale(u_local).add(nj.scale(v_local));

        let a_n = vel.dot(normals[i]);
        let a_t = vel.dot(tangents[i]);
        (a_n, a_t)
    };

    // Fill matrix: flow-tangency (no-penetration) on panels 0..n-1
    for i in 0..n {
        for j in 0..n {
            let (a_n, _a_t) = influence(i, j);
            a[i * size + j] = a_n;
        }
        b[i] = -u_inf.dot(normals[i]);
    }

    // Kutta condition: gamma(first panel) + gamma(last panel) = 0
    a[n * size + 0] = 1.0;
    a[n * size + (n - 1)] = 1.0;
    b[n] = 0.0;

    // Solve A * gamma = b using Gaussian elimination with partial pivoting
    let gamma = gauss_solve(&mut a, &mut b, size);

    // Compute tangential velocity and Cp at each panel
    let mut cp = Vec::with_capacity(n);
    for i in 0..n {
        let mut vt = u_inf.dot(tangents[i]);
        for j in 0..n {
            let (_a_n, a_t) = influence(i, j);
            vt += a_t * gamma[j];
        }
        cp.push(1.0 - vt * vt);
    }

    // Lift coefficient (Kutta-Joukowski)
    let cl: f64 = 2.0 * (0..n).map(|j| gamma[j] * lengths[j]).sum::<f64>();

    PanelResult {
        cp,
        cl,
        control_pts: ctrl,
        normals,
        tangents,
    }
}

fn gauss_solve(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    // Forward elimination with partial pivoting
    for col in 0..n {
        let mut max_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_val {
                max_val = v;
                max_row = row;
            }
        }
        if max_row != col {
            for k in 0..n {
                a.swap(col * n + k, max_row * n + k);
            }
            b.swap(col, max_row);
        }
        let pivot = a[col * n + col];
        if pivot.abs() < 1e-30 {
            continue;
        }
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        x[i] = if diag.abs() > 1e-30 { s / diag } else { 0.0 };
    }
    x
}

// ── Rendering helpers ───────────────────────────────────────────────────────

/// Map airfoil coordinates to screen coordinates.
fn to_screen(p: Vec2d, offset_x: f32, offset_y: f32, scale: f32) -> (f32, f32) {
    let sx = offset_x + p.x as f32 * scale;
    let sy = offset_y - p.y as f32 * scale; // y flipped
    (sx, sy)
}

/// Interpolate between two colours based on `t` in [0, 1].
fn lerp_color(a: Color, b_col: Color, t: f32) -> Color {
    Color::new(
        a.r + (b_col.r - a.r) * t,
        a.g + (b_col.g - a.g) * t,
        a.b + (b_col.b - a.b) * t,
        1.0,
    )
}

/// Map a Cp value to a colour (blue = low pressure / suction, red = high pressure).
fn cp_color(cp: f64) -> Color {
    let t = ((cp + 3.0) / 4.0).clamp(0.0, 1.0) as f32;
    if t < 0.5 {
        lerp_color(BLUE, GREEN, t * 2.0)
    } else {
        lerp_color(GREEN, RED, (t - 0.5) * 2.0)
    }
}

// ── Main ────────────────────────────────────────────────────────────────────

const PRESETS: &[&str] = &["0012", "2412", "4412", "6412", "0024", "2418", "4515"];

#[macroquad::main("foil2d – Airfoil Aerodynamics Viewer")]
async fn main() {
    let num_panels: usize = 120;
    let mut naca_code = String::from("2412");
    let mut alpha_deg: f64 = 4.0;
    let mut show_normals = true;
    let mut show_cp_colors = true;
    let mut show_cp_plot = true;
    let mut show_vectors = true;
    let mut preset_idx: usize = 1;

    // Generate initial geometry + solution
    let (mut m, mut p, mut t) = parse_naca4(&naca_code).unwrap();
    let mut pts = naca4_points(m, p, t, num_panels);
    let mut result = panel_method(&pts, alpha_deg.to_radians());

    let mut needs_recompute = false;

    loop {
        // ── Input handling ──────────────────────────────────────────────
        if is_key_pressed(KeyCode::Up) {
            alpha_deg += 1.0;
            needs_recompute = true;
        }
        if is_key_pressed(KeyCode::Down) {
            alpha_deg -= 1.0;
            needs_recompute = true;
        }
        if is_key_pressed(KeyCode::Right) {
            preset_idx = (preset_idx + 1) % PRESETS.len();
            naca_code = PRESETS[preset_idx].to_string();
            (m, p, t) = parse_naca4(&naca_code).unwrap();
            needs_recompute = true;
        }
        if is_key_pressed(KeyCode::Left) {
            preset_idx = if preset_idx == 0 {
                PRESETS.len() - 1
            } else {
                preset_idx - 1
            };
            naca_code = PRESETS[preset_idx].to_string();
            (m, p, t) = parse_naca4(&naca_code).unwrap();
            needs_recompute = true;
        }
        if is_key_pressed(KeyCode::N) {
            show_normals = !show_normals;
        }
        if is_key_pressed(KeyCode::C) {
            show_cp_colors = !show_cp_colors;
        }
        if is_key_pressed(KeyCode::P) {
            show_cp_plot = !show_cp_plot;
        }
        if is_key_pressed(KeyCode::V) {
            show_vectors = !show_vectors;
        }

        if needs_recompute {
            pts = naca4_points(m, p, t, num_panels);
            result = panel_method(&pts, alpha_deg.to_radians());
            needs_recompute = false;
        }

        // ── Drawing ─────────────────────────────────────────────────────
        clear_background(Color::new(0.08, 0.08, 0.12, 1.0));

        let sw = screen_width();
        let sh = screen_height();

        // Airfoil viewport (left 60% of screen)
        let foil_w = sw * 0.60;
        let scale = foil_w * 0.75;
        let ox = sw * 0.08 + foil_w * 0.1;
        let oy = sh * 0.50;

        // ── Draw chord line ─────────────────────────────────────────────
        {
            let (x1, y1) = to_screen(Vec2d::new(0.0, 0.0), ox, oy, scale);
            let (x2, y2) = to_screen(Vec2d::new(1.0, 0.0), ox, oy, scale);
            draw_line(x1, y1, x2, y2, 1.0, Color::new(0.3, 0.3, 0.4, 1.0));
        }

        // ── Draw free-stream arrow ──────────────────────────────────────
        {
            let alpha_rad = alpha_deg.to_radians();
            let ax = -0.15;
            let ay = 0.0;
            let dx = 0.18 * alpha_rad.cos();
            let dy = 0.18 * alpha_rad.sin();
            let (x1, y1) = to_screen(Vec2d::new(ax, ay), ox, oy, scale);
            let (x2, y2) = to_screen(Vec2d::new(ax + dx, ay + dy), ox, oy, scale);
            draw_line(x1, y1, x2, y2, 2.0, YELLOW);
            // arrowhead
            let angle = (-(y2 - y1) as f64).atan2((x2 - x1) as f64);
            let arr = 8.0f32;
            draw_line(
                x2,
                y2,
                x2 - arr * (angle - 0.4).cos() as f32,
                y2 + arr * (angle - 0.4).sin() as f32,
                2.0,
                YELLOW,
            );
            draw_line(
                x2,
                y2,
                x2 - arr * (angle + 0.4).cos() as f32,
                y2 + arr * (angle + 0.4).sin() as f32,
                2.0,
                YELLOW,
            );
        }

        // ── Draw panels with Cp colouring ───────────────────────────────
        let n_panels = pts.len() - 1;
        for i in 0..n_panels {
            let (x1, y1) = to_screen(pts[i], ox, oy, scale);
            let (x2, y2) = to_screen(pts[i + 1], ox, oy, scale);
            let color = if show_cp_colors {
                cp_color(result.cp[i])
            } else {
                LIGHTGRAY
            };
            draw_line(x1, y1, x2, y2, 2.0, color);
        }

        // ── Draw panel normal vectors ───────────────────────────────────
        if show_normals {
            let norm_len = 0.03;
            for i in 0..n_panels {
                let cp = result.control_pts[i];
                let tip = cp.add(result.normals[i].scale(norm_len));
                let (x1, y1) = to_screen(cp, ox, oy, scale);
                let (x2, y2) = to_screen(tip, ox, oy, scale);
                draw_line(x1, y1, x2, y2, 1.0, Color::new(0.4, 0.8, 1.0, 0.5));
            }
        }

        // ── Draw panel tangent vectors ──────────────────────────────────
        if show_vectors {
            let tan_len = 0.025;
            for i in 0..n_panels {
                let cp = result.control_pts[i];
                let tip = cp.add(result.tangents[i].scale(tan_len));
                let (x1, y1) = to_screen(cp, ox, oy, scale);
                let (x2, y2) = to_screen(tip, ox, oy, scale);
                draw_line(x1, y1, x2, y2, 1.0, Color::new(1.0, 0.6, 0.2, 0.5));
            }
        }

        // ── Draw control points ─────────────────────────────────────────
        for i in 0..n_panels {
            let (cx, cy) = to_screen(result.control_pts[i], ox, oy, scale);
            draw_circle(cx, cy, 2.0, WHITE);
        }

        // ── Draw vertex points ──────────────────────────────────────────
        for pt in &pts {
            let (px, py) = to_screen(*pt, ox, oy, scale);
            draw_circle(px, py, 3.0, Color::new(1.0, 1.0, 1.0, 0.35));
        }

        // ── Cp plot (right side of screen) ──────────────────────────────
        if show_cp_plot {
            let plot_x = sw * 0.62;
            let plot_y = sh * 0.12;
            let plot_w = sw * 0.34;
            let plot_h = sh * 0.55;

            // Background
            draw_rectangle(
                plot_x - 4.0,
                plot_y - 4.0,
                plot_w + 8.0,
                plot_h + 8.0,
                Color::new(0.12, 0.12, 0.18, 1.0),
            );

            // Axes: x = x/c (0..1), y = Cp (-3..1) — note Cp axis is inverted
            let cp_min = -3.0f64;
            let cp_max = 1.0f64;

            let map_plot = |xc: f64, cpv: f64| -> (f32, f32) {
                let px = plot_x + xc as f32 * plot_w;
                let frac = (cpv - cp_min) / (cp_max - cp_min);
                let py = plot_y + plot_h - frac as f32 * plot_h;
                (px, py)
            };

            // Grid lines
            for &cp_line in &[-3.0, -2.0, -1.0, 0.0, 1.0] {
                let (gx1, gy1) = map_plot(0.0, cp_line);
                let (gx2, gy2) = map_plot(1.0, cp_line);
                draw_line(gx1, gy1, gx2, gy2, 1.0, Color::new(0.25, 0.25, 0.35, 1.0));
                draw_text(
                    &format!("{:.0}", cp_line),
                    plot_x - 28.0,
                    gy1 + 4.0,
                    16.0,
                    GRAY,
                );
            }
            // Cp = 0 line highlighted
            {
                let (gx1, gy1) = map_plot(0.0, 0.0);
                let (gx2, gy2) = map_plot(1.0, 0.0);
                draw_line(gx1, gy1, gx2, gy2, 1.0, Color::new(0.4, 0.4, 0.5, 1.0));
            }

            // Labels
            draw_text("Cp", plot_x - 28.0, plot_y - 8.0, 18.0, WHITE);
            draw_text(
                "x/c",
                plot_x + plot_w * 0.45,
                plot_y + plot_h + 18.0,
                16.0,
                GRAY,
            );

            // Determine upper / lower surface split
            let half = n_panels / 2;

            // Upper surface (blue)
            for i in 0..half {
                let xc = result.control_pts[i].x;
                let cpv = result.cp[i];
                let (px, py) = map_plot(xc, cpv);
                draw_circle(px, py, 3.0, Color::new(0.3, 0.6, 1.0, 0.9));
            }
            for i in 1..half {
                let (x1, y1) = map_plot(result.control_pts[i - 1].x, result.cp[i - 1]);
                let (x2, y2) = map_plot(result.control_pts[i].x, result.cp[i]);
                draw_line(x1, y1, x2, y2, 1.0, Color::new(0.3, 0.6, 1.0, 0.5));
            }

            // Lower surface (red)
            for i in half..n_panels {
                let xc = result.control_pts[i].x;
                let cpv = result.cp[i];
                let (px, py) = map_plot(xc, cpv);
                draw_circle(px, py, 3.0, Color::new(1.0, 0.4, 0.3, 0.9));
            }
            for i in (half + 1)..n_panels {
                let (x1, y1) = map_plot(result.control_pts[i - 1].x, result.cp[i - 1]);
                let (x2, y2) = map_plot(result.control_pts[i].x, result.cp[i]);
                draw_line(x1, y1, x2, y2, 1.0, Color::new(1.0, 0.4, 0.3, 0.5));
            }

            // Legend
            draw_text(
                "Upper",
                plot_x + plot_w - 90.0,
                plot_y + plot_h + 18.0,
                14.0,
                Color::new(0.3, 0.6, 1.0, 1.0),
            );
            draw_text(
                "Lower",
                plot_x + plot_w - 40.0,
                plot_y + plot_h + 18.0,
                14.0,
                Color::new(1.0, 0.4, 0.3, 1.0),
            );
        }

        // ── HUD ─────────────────────────────────────────────────────────
        let hud_y_start = if show_cp_plot { sh * 0.73 } else { sh * 0.12 };
        let hud_x = sw * 0.62;
        let line_h = 22.0;
        let mut ly = hud_y_start;

        draw_text(&format!("NACA {}   (Left/Right to change)", naca_code), hud_x, ly, 18.0, WHITE);
        ly += line_h;
        draw_text(&format!("Alpha: {:.1} deg   (Up/Down)", alpha_deg), hud_x, ly, 18.0, WHITE);
        ly += line_h;
        draw_text(&format!("CL = {:.4}", result.cl), hud_x, ly, 18.0, YELLOW);
        ly += line_h;
        draw_text(&format!("Panels: {}", n_panels), hud_x, ly, 18.0, GRAY);
        ly += line_h;
        ly += line_h * 0.5;
        draw_text("[N] normals", hud_x, ly, 18.0, if show_normals { GREEN } else { GRAY });
        ly += line_h;
        draw_text("[V] tangent vectors", hud_x, ly, 18.0, if show_vectors { GREEN } else { GRAY });
        ly += line_h;
        draw_text("[C] Cp colours", hud_x, ly, 18.0, if show_cp_colors { GREEN } else { GRAY });
        ly += line_h;
        draw_text("[P] Cp plot", hud_x, ly, 18.0, if show_cp_plot { GREEN } else { GRAY });
        let _ = ly; // suppress unused warning

        // Title
        draw_text("foil2d", 12.0, 28.0, 24.0, Color::new(0.5, 0.7, 1.0, 1.0));
        draw_text("2D Airfoil Aerodynamics", 12.0, 48.0, 16.0, GRAY);

        next_frame().await;
    }
}
