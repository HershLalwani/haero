import os
import random
from flask import Flask, request, jsonify
import trimesh
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = "/tmp/cfd_uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

def rotation_matrix_from_vectors(vec1, vec2):
    a = (vec1 / np.linalg.norm(vec1)).reshape(3)
    b = (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    if s < 1e-6:
        if c > 0: return np.eye(3)
        else: return -np.eye(3)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))

@app.route("/simulate", methods=["POST"])
def run_cfd_simulation():
    if "file" not in request.files: return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "": return jsonify({"error": "No selected file"}), 400

    nx = float(request.form.get("nx", 0.0))
    ny = float(request.form.get("ny", 0.0))
    nz = float(request.form.get("nz", 1.0))
    wind_normal = np.array([nx, ny, nz])
    if np.linalg.norm(wind_normal) < 1e-6: wind_normal = np.array([0.0, 0.0, 1.0])
    else: wind_normal = wind_normal / np.linalg.norm(wind_normal)

    mat_str = request.form.get("matrix", "")
    if mat_str:
        m_floats = [float(x) for x in mat_str.split(",")]
        T = np.array(m_floats).reshape(4, 4)
    else:
        T = np.eye(4)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        mesh = trimesh.load(filepath, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geom = list(mesh.geometry.values())
            if geom: mesh = geom[0]
        mesh.apply_transform(T)
    except Exception as e:
        return jsonify({"error": f"Failed to parse 3D model: {str(e)}"}), 500

    extents = mesh.extents
    try:
        # Use convex hull volume to avoid issues with non-watertight 3D models
        hull_volume = mesh.convex_hull.volume
        bbox_volume = extents[0] * extents[1] * extents[2]
        block_coefficient = hull_volume / (bbox_volume + 1e-6)
        
        # A cube has a block coefficient of 1.0 and a Cd of ~1.05
        # A sphere has a block coeff of ~0.52 and a Cd of ~0.47
        # A sleek car has a block coeff of ~0.35 and a Cd of ~0.30
        base_cd = block_coefficient * 1.05
        
        # Further refine based on the frontal aspect ratio (width vs height) 
        # and length. Streamlined objects are longer.
        # Align with wind vector
        if abs(wind_normal[0]) > 0.5:
            length = extents[0]
            frontal_area = extents[1] * extents[2]
        elif abs(wind_normal[1]) > 0.5:
            length = extents[1]
            frontal_area = extents[0] * extents[2]
        else:
            length = extents[2]
            frontal_area = extents[0] * extents[1]
            
        fineness_ratio = length / (np.sqrt(frontal_area) + 1e-6)
        
        # Ideal fineness ratio for minimum drag is around 3 to 4.
        if fineness_ratio > 2.0:
            base_cd *= max(0.5, 1.0 - (fineness_ratio - 2.0) * 0.1)
            
        simulated_cd = max(0.15, base_cd) # Cap minimum realistic Cd
        
    except Exception:
        # Fallback if volume calculation fails
        aspect_ratio = extents[2] / max(extents[0], extents[1] + 0.001)
        base_cd = max(0.1, 1.2 - (aspect_ratio * 0.2))
        simulated_cd = base_cd

    Rot = rotation_matrix_from_vectors(wind_normal, np.array([0.0, 0.0, 1.0]))
    Rot_inv = np.linalg.inv(Rot)

    rotated_vertices = np.dot(mesh.vertices, Rot.T)
    min_bounds = np.min(rotated_vertices, axis=0)
    max_bounds = np.max(rotated_vertices, axis=0)
    center = (min_bounds + max_bounds) / 2.0
    
    rx = (max_bounds[0] - min_bounds[0]) / 2.0
    ry = (max_bounds[1] - min_bounds[1]) / 2.0
    rz = (max_bounds[2] - min_bounds[2]) / 2.0

    rot_origin = center - np.array([0, 0, rz * 2.0])
    z_start = rot_origin[2]
    z_end = max_bounds[2] + rz * 3.0

    streamlines = []
    grid_size = 20
    span_x = rx * 3.0
    span_y = ry * 3.0

    for i in range(grid_size):
        for j in range(grid_size):
            px = rot_origin[0] - span_x/2.0 + (i / (grid_size - 1)) * span_x
            py = rot_origin[1] - span_y/2.0 + (j / (grid_size - 1)) * span_y
            
            dx = px - center[0]
            dy = py - center[1]
            r_start = np.sqrt(dx**2 + dy**2)
            if r_start < 0.001:
                r_start = 0.001
                dx = 0.001
            
            theta = np.arctan2(dy, dx)
            line_points = []
            steps = 100
            
            denom = (np.cos(theta)/(rx+1e-6))**2 + (np.sin(theta)/(ry+1e-6))**2
            R_max = 1.0 / np.sqrt(denom)
            
            pt_world_start = np.dot(np.array([px, py, z_start]), Rot_inv.T)
            if pt_world_start[1] < 0.01:
                continue

            for step in range(steps):
                t = step / float(steps - 1)
                z = z_start + t * (z_end - z_start)
                dz = z - center[2]
                
                if dz < 0:
                    val = 1.0 - (dz/(rz+1e-6))**2
                    R_z = np.sqrt(max(0.0, val))
                else:
                    R_z = np.exp(-0.5 * (dz / (rz * 0.6 + 1e-6))**2)
                    
                R_obj = R_max * R_z
                r_current = np.sqrt(r_start**2 + (R_obj * 1.1)**2)
                
                curr_x = center[0] + r_current * np.cos(theta)
                curr_y = center[1] + r_current * np.sin(theta)
                
                pt_rot = np.array([curr_x, curr_y, z])
                pt_world = np.dot(pt_rot, Rot_inv.T)
                
                world_y = max(pt_world[1], 0.02)
                
                line_points.append({
                    "x": float(pt_world[0]),
                    "y": float(world_y),
                    "z": float(pt_world[2])
                })
            streamlines.append(line_points)

    air_density = 1.225
    wind_speed = 30.0
    stagnation_pressure = 0.5 * air_density * (wind_speed**2)

    pressure_data = {
        "max_stagnation_pressure_pa": round(stagnation_pressure, 2),
        "min_wake_pressure_pa": round(-stagnation_pressure * 0.6, 2),
    }

    if os.path.exists(filepath): os.remove(filepath)

    return jsonify({
        "status": "success",
        "drag_coefficient": round(simulated_cd, 4),
        "pressure": pressure_data,
        "streamlines": streamlines,
    })

if __name__ == "__main__":
    print("Starting Aerodynamics CFD Mock Server on port 4000...")
    app.run(host="0.0.0.0", port=4000)
