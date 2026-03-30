#include <raylib.h>
#include <raymath.h>
#include <iostream>
#include <string>
#include <format>

#include "portable-file-dialogs.h"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <thread>
#include <future>
#include <atomic>

#include <cmath>

using json = nlohmann::json;

// Data structures for CFD
struct StreamlinePoint {
    Vector3 pos;
};

struct CFDResult {
    bool active = false;
    std::atomic<bool> loading{false};
    std::string errorMsg;
    float dragCoefficient = 0.0f;
    float maxPressure = 0.0f;
    float minPressure = 0.0f;
    std::vector<std::vector<StreamlinePoint>> streamlines;
};

void RunCFDSimulation(const std::string& filePath, CFDResult& result, Vector3 windDir, Matrix mat) {
    result.loading = true;
    result.errorMsg = "";
    result.active = false; // Reset to false while loading
    
    std::thread([filePath, &result, windDir, mat]() {
        try {
            httplib::Client cli("localhost", 4000);
            cli.set_connection_timeout(0, 300000); // 5 minutes
            cli.set_read_timeout(5, 0); // 5 seconds
            
            // Read file
            std::ifstream file(filePath, std::ios::binary);
            if (!file) {
                result.errorMsg = "Could not read file for upload";
                result.loading = false;
                return;
            }
            
            std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            std::string filename = GetFileName(filePath.c_str());
            
            std::string matStr = std::to_string(mat.m0) + "," + std::to_string(mat.m4) + "," + std::to_string(mat.m8) + "," + std::to_string(mat.m12) + "," +
                                 std::to_string(mat.m1) + "," + std::to_string(mat.m5) + "," + std::to_string(mat.m9) + "," + std::to_string(mat.m13) + "," +
                                 std::to_string(mat.m2) + "," + std::to_string(mat.m6) + "," + std::to_string(mat.m10) + "," + std::to_string(mat.m14) + "," +
                                 std::to_string(mat.m3) + "," + std::to_string(mat.m7) + "," + std::to_string(mat.m11) + "," + std::to_string(mat.m15);
            
            httplib::MultipartFormDataItems items = {
                { "file", content, filename, "application/octet-stream" },
                { "nx", std::to_string(windDir.x), "", "" },
                { "ny", std::to_string(windDir.y), "", "" },
                { "nz", std::to_string(windDir.z), "", "" },
                { "matrix", matStr, "", "" }
            };

            auto res = cli.Post("/simulate", items);

            if (res && res->status == 200) {
                json j = json::parse(res->body);

                result.dragCoefficient = j["drag_coefficient"];
                result.maxPressure = j["pressure"]["max_stagnation_pressure_pa"];
                result.minPressure = j["pressure"]["min_wake_pressure_pa"];

                result.streamlines.clear();
                for (auto& line : j["streamlines"]) {
                    std::vector<StreamlinePoint> currentLine;
                    for (auto& pt : line) {
                        currentLine.push_back({ {
                            pt["x"].get<float>(),
                            pt["y"].get<float>(),
                            pt["z"].get<float>()
                        } });
                    }
                    result.streamlines.push_back(currentLine);
                }

                result.active = true;
            } else {
                result.errorMsg = "Server error or unreachable. Is the Python server running?";
            }
        } catch(const std::exception& e) {
            result.errorMsg = std::string("Exception: ") + e.what();
        }

        result.loading = false;
    }).detach();
}

// Function to load binary STL
Model LoadSTLModel(const std::string& filePath) {
    Model model = { 0 };
    FILE* file = fopen(filePath.c_str(), "rb");
    if (!file) return model;

    char header[80];
    if (fread(header, 1, 80, file) != 80) { fclose(file); return model; }

    uint32_t numTris = 0;
    if (fread(&numTris, 4, 1, file) != 1) { fclose(file); return model; }

    fseek(file, 0, SEEK_END);
    long fileSize = ftell(file);
    fseek(file, 84, SEEK_SET);

    if (fileSize != 84 + numTris * 50) {
        printf("STL is not standard binary or is ASCII. Not supported natively.\n");
        fclose(file);
        return model;
    }

    Mesh mesh = { 0 };
    mesh.vertexCount = numTris * 3;
    mesh.triangleCount = numTris;
    mesh.vertices = (float*)MemAlloc(mesh.vertexCount * 3 * sizeof(float));
    mesh.normals = (float*)MemAlloc(mesh.vertexCount * 3 * sizeof(float));

    for (uint32_t i = 0; i < numTris; i++) {
        float normal[3];
        float v[3][3];
        uint16_t attributeByteCount;

        fread(normal, sizeof(float), 3, file);
        fread(v[0], sizeof(float), 3, file);
        fread(v[1], sizeof(float), 3, file);
        fread(v[2], sizeof(float), 3, file);
        fread(&attributeByteCount, sizeof(uint16_t), 1, file);

        for (int j = 0; j < 3; j++) {
            mesh.normals[(i * 3 + j) * 3 + 0] = normal[0];
            mesh.normals[(i * 3 + j) * 3 + 1] = normal[1];
            mesh.normals[(i * 3 + j) * 3 + 2] = normal[2];

            mesh.vertices[(i * 3 + j) * 3 + 0] = v[j][0];
            mesh.vertices[(i * 3 + j) * 3 + 1] = v[j][1];
            mesh.vertices[(i * 3 + j) * 3 + 2] = v[j][2];
        }
    }

    fclose(file);
    UploadMesh(&mesh, false);

    model = LoadModelFromMesh(mesh);
    return model;
}

// Function to calculate polygon and vertex counts
void GetModelStats(Model model, int& polyCount, int& vertexCount) {
    polyCount = 0;
    vertexCount = 0;
    for (int i = 0; i < model.meshCount; i++) {
        polyCount += model.meshes[i].triangleCount;
        vertexCount += model.meshes[i].vertexCount;
    }
}

// Function to adjust the camera and model scale to fit into view nicely
void CenterModel(Model& model, Camera& camera) {
    BoundingBox bounds = GetModelBoundingBox(model);
    Vector3 center = {
        (bounds.max.x + bounds.min.x) / 2.0f,
        (bounds.max.y + bounds.min.y) / 2.0f,
        (bounds.max.z + bounds.min.z) / 2.0f
    };

    // Determine the size of the model
    Vector3 size = {
        bounds.max.x - bounds.min.x,
        bounds.max.y - bounds.min.y,
        bounds.max.z - bounds.min.z
    };

    float maxDim = fmax(size.x, fmax(size.y, size.z));

    // Scale the model so it fits somewhat nicely
    float scale = 10.0f / maxDim; // Arbitrary target size 10

    // We adjust the transform to scale and center
    Matrix translate = MatrixTranslate(-center.x, -bounds.min.y, -center.z);
    Matrix transform = MatrixScale(scale, scale, scale);

    model.transform = MatrixMultiply(translate, transform);

    // Reset camera position relative to the scaled model
    camera.target = {0.0f, 0.0f, 0.0f};
    camera.position = {10.0f, 10.0f, 10.0f};
}

int main() {
    // Initialization
    const int screenWidth = 1280;
    const int screenHeight = 720;

    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(screenWidth, screenHeight, "Modern C++20 3D Model Viewer");

    // Define the camera to look into our 3D world
    Camera3D camera = { 0 };
    camera.position = (Vector3){ 10.0f, 10.0f, 10.0f }; // Camera position
    camera.target = (Vector3){ 0.0f, 0.0f, 0.0f };      // Camera looking at point
    camera.up = (Vector3){ 0.0f, 1.0f, 0.0f };          // Camera up vector
    camera.fovy = 45.0f;                                // Camera field-of-view Y
    camera.projection = CAMERA_PERSPECTIVE;             // Camera mode type

    // Initial state
    Model model = { 0 };
    bool modelLoaded = false;
    std::string currentModelName = "No Model Loaded";
    std::string currentModelPath = "";
    bool drawWireframe = false;
    int polyCount = 0;
    int vertexCount = 0;

    CFDResult cfdResult;
    
    // Wind Axis State
    int windDirIndex = 0;
    Vector3 windDirs[] = { {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f} };
    const char* windLabels[] = { "Wind: +Z", "Wind: -Z", "Wind: +X", "Wind: -X" };

    // We can use a default box or sphere just as placeholder if desired
    // model = LoadModelFromMesh(GenMeshCube(2.0f, 2.0f, 2.0f));
    // modelLoaded = true;
    // currentModelName = "Default Cube";
    // GetModelStats(model, polyCount, vertexCount);

    // DisableCursor();                    // Limit cursor to relative movement inside the window
    SetTargetFPS(60);                   // Set our game to run at 60 frames-per-second

    // Main game loop
    while (!WindowShouldClose()) {
        // --- Update Camera ---
        Vector2 delta = GetMouseDelta();
        float wheel = GetMouseWheelMove();

        // Zoom (Scroll Wheel)
        if (wheel != 0.0f) {
            Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
            float distance = Vector3Distance(camera.target, camera.position);
            float zoomSpeed = distance * 0.1f;
            if (distance > 0.5f || wheel < 0) {
                camera.position = Vector3Add(camera.position, Vector3Scale(forward, wheel * zoomSpeed));
            }
        }

        // Orbit (Left Click)
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            float orbitSpeed = 0.005f;
            Vector3 diff = Vector3Subtract(camera.position, camera.target);

            // Calculate yaw (rotation around Y axis)
            Matrix rotY = MatrixRotateY(-delta.x * orbitSpeed);
            diff = Vector3Transform(diff, rotY);

            // Calculate pitch (rotation around local Right vector)
            Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
            Vector3 right = Vector3Normalize(Vector3CrossProduct(forward, camera.up));
            Matrix rotX = MatrixRotate(right, -delta.y * orbitSpeed);

            Vector3 newDiff = Vector3Transform(diff, rotX);
            Vector3 newForward = Vector3Normalize(Vector3Subtract(Vector3Zero(), newDiff));
            float dot = Vector3DotProduct(newForward, camera.up);

            // Clamp pitch to avoid gimbal lock
            if (dot < 0.99f && dot > -0.99f) {
                diff = newDiff;
            }

            camera.position = Vector3Add(camera.target, diff);
        }

        // Pan (Right Click)
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
            Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
            Vector3 right = Vector3Normalize(Vector3CrossProduct(forward, camera.up));
            Vector3 up = Vector3Normalize(Vector3CrossProduct(right, forward));

            float distance = Vector3Distance(camera.target, camera.position);
            float panSpeed = distance * 0.002f;

            Vector3 rightMovement = Vector3Scale(right, -delta.x * panSpeed);
            Vector3 upMovement = Vector3Scale(up, delta.y * panSpeed);

            Vector3 totalMovement = Vector3Add(rightMovement, upMovement);
            camera.position = Vector3Add(camera.position, totalMovement);
            camera.target = Vector3Add(camera.target, totalMovement);
        }

        // Toggle wireframe mode
        if (IsKeyPressed(KEY_W)) {
            drawWireframe = !drawWireframe;
        }

        // --- Load File Button Logic ---
        Rectangle btnBounds = { 10.0f, (float)screenHeight - 50.0f, 160.0f, 40.0f };
        bool btnHover = CheckCollisionPointRec(GetMousePosition(), btnBounds);

        // --- CFD Button Logic ---
        Rectangle cfdBtnBounds = { 180.0f, (float)screenHeight - 50.0f, 150.0f, 40.0f };
        bool cfdBtnHover = CheckCollisionPointRec(GetMousePosition(), cfdBtnBounds);
        
        // --- Emitter Plane Button Logic ---
        Rectangle planeBtnBounds = { 340.0f, (float)screenHeight - 50.0f, 150.0f, 40.0f };
        bool planeBtnHover = CheckCollisionPointRec(GetMousePosition(), planeBtnBounds);
        if (planeBtnHover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && modelLoaded) {
            windDirIndex = (windDirIndex + 1) % 4;
            cfdResult.active = false; // Optional: hide old streamlines when changing direction
        }

        if (btnHover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            auto selections = pfd::open_file("Select 3D Model", ".",
                { "3D Models", "*.obj *.gltf *.glb *.iqm *.stl", "All Files", "*" }).result();

            if (!selections.empty()) {
                std::string filePath = selections[0];

                // Unload previous model if exists
                if (modelLoaded) {
                    UnloadModel(model);
                }

                // Load new model
                if (IsFileExtension(filePath.c_str(), ".stl")) {
                    model = LoadSTLModel(filePath);
                } else {
                    model = LoadModel(filePath.c_str());
                }

                if (model.meshCount > 0) {
                    modelLoaded = true;
                    currentModelName = GetFileName(filePath.c_str());
                    currentModelPath = filePath;
                    cfdResult.active = false; // Reset CFD when new model loaded

                    GetModelStats(model, polyCount, vertexCount);
                    CenterModel(model, camera);
                } else {
                    currentModelName = "Failed to load: " + std::string(GetFileName(filePath.c_str()));
                    UnloadModel(model);
                    modelLoaded = false;
                }
            }
        }

        if (cfdBtnHover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && modelLoaded && !cfdResult.loading) {
            RunCFDSimulation(currentModelPath, cfdResult, windDirs[windDirIndex], model.transform);
        }

        // --- Draw ---
        BeginDrawing();
            ClearBackground(RAYWHITE);

            BeginMode3D(camera);
                // Draw rolling road
                DrawPlane(Vector3{0.0f, 0.0f, 0.0f}, Vector2{40.0f, 40.0f}, Fade(DARKGRAY, 0.5f));
                
                float roadSpeed = 20.0f;
                float roadOffset = fmod(GetTime() * roadSpeed, 2.0f);
                
                for(int i = -20; i <= 20; i++) {
                    if (abs(windDirs[windDirIndex].z) > 0.5f) {
                        float z = i * 2.0f;
                        if (windDirs[windDirIndex].z > 0) z -= roadOffset;
                        else z += roadOffset;
                        
                        if (z > -20.0f && z < 20.0f) {
                            DrawLine3D(Vector3{-20.0f, 0.01f, z}, Vector3{20.0f, 0.01f, z}, GRAY);
                        }
                    } else {
                        float x = i * 2.0f;
                        if (windDirs[windDirIndex].x > 0) x -= roadOffset;
                        else x += roadOffset;
                        
                        if (x > -20.0f && x < 20.0f) {
                            DrawLine3D(Vector3{x, 0.01f, -20.0f}, Vector3{x, 0.01f, 20.0f}, GRAY);
                        }
                    }
                }

                if (modelLoaded) {
                    if (drawWireframe) {
                        DrawModelWires(model, Vector3{ 0.0f, 0.0f, 0.0f }, 1.0f, DARKGRAY);
                    } else {
                        DrawModel(model, Vector3{ 0.0f, 0.0f, 0.0f }, 1.0f, WHITE);
                        // Also draw a subtle wireframe on top for better shape clarity
                        DrawModelWires(model, Vector3{ 0.0f, 0.0f, 0.0f }, 1.0f, Fade(BLACK, 0.3f));
                    }
                }

                DrawGrid(20, 1.0f);

                // Draw CFD Streamlines
                if (cfdResult.active) {
                    for (const auto& line : cfdResult.streamlines) {
                        for (size_t i = 0; i < line.size() - 1; i++) {
                            Color lineColor = { 0, 121, 241, 200 }; // Light blue by default
                            
                            // Points are already in world space from Python now
                            DrawLine3D(line[i].pos, line[i+1].pos, lineColor);
                        }
                    }
                }
            EndMode3D();

            // --- UI Overlay ---
            DrawRectangle(10, 10, 320, 120, Fade(BLACK, 0.8f));
            DrawText("Modern C++20 Model Viewer", 20, 20, 20, RAYWHITE);

            // Format using C++20 std::format (if your compiler supports it, else use fallback)
            #ifdef __cpp_lib_format
            std::string modelInfo = std::format("Model: {}", currentModelName);
            std::string polyInfo = std::format("Polygons (Tris): {}", polyCount);
            std::string vertInfo = std::format("Vertices: {}", vertexCount);
            #else
            std::string modelInfo = "Model: " + currentModelName;
            std::string polyInfo = "Polygons (Tris): " + std::to_string(polyCount);
            std::string vertInfo = "Vertices: " + std::to_string(vertexCount);
            #endif

            DrawText(modelInfo.c_str(), 20, 50, 10, LIGHTGRAY);
            DrawText(polyInfo.c_str(), 20, 70, 10, LIGHTGRAY);
            DrawText(vertInfo.c_str(), 20, 85, 10, LIGHTGRAY);
            DrawText("Orbit: [Left Click], Pan: [Right Click], Zoom: [Scroll]", 20, 105, 10, GRAY);

            // Draw Load Button
            Color btnColor = btnHover ? LIGHTGRAY : GRAY;
            DrawRectangleRec(btnBounds, btnColor);
            DrawRectangleLinesEx(btnBounds, 2, DARKGRAY);
            DrawText("Load Model", btnBounds.x + 30, btnBounds.y + 10, 20, BLACK);

            // Draw CFD Button
            if (modelLoaded) {
                Color cfdColor = cfdResult.loading ? GRAY : (cfdBtnHover ? LIGHTGRAY : RAYWHITE);
                DrawRectangleRec(cfdBtnBounds, cfdColor);
                DrawRectangleLinesEx(cfdBtnBounds, 2, DARKGRAY);
                DrawText(cfdResult.loading ? "Simulating..." : "Run CFD", cfdBtnBounds.x + 30, cfdBtnBounds.y + 10, 20, BLACK);
                
                Color planeColor = planeBtnHover ? LIGHTGRAY : RAYWHITE;
                DrawRectangleRec(planeBtnBounds, planeColor);
                DrawRectangleLinesEx(planeBtnBounds, 2, DARKGRAY);
                DrawText(windLabels[windDirIndex], planeBtnBounds.x + 30, planeBtnBounds.y + 10, 20, BLACK);
            }

            // Draw CFD Results overlay
            if (cfdResult.active) {
                DrawRectangle(screenWidth - 330, 60, 320, 100, Fade(DARKBLUE, 0.8f));
                DrawText("Aerodynamic Results", screenWidth - 320, 70, 20, RAYWHITE);

                #ifdef __cpp_lib_format
                std::string cdText = std::format("Drag Coefficient (Cd): {:.3f}", cfdResult.dragCoefficient);
                std::string pMaxText = std::format("Max Pressure: {:.1f} Pa", cfdResult.maxPressure);
                #else
                std::string cdText = "Drag Coefficient (Cd): " + std::to_string(cfdResult.dragCoefficient);
                std::string pMaxText = "Max Pressure: " + std::to_string(cfdResult.maxPressure) + " Pa";
                #endif

                DrawText(cdText.c_str(), screenWidth - 320, 100, 15, LIGHTGRAY);
                DrawText(pMaxText.c_str(), screenWidth - 320, 120, 15, LIGHTGRAY);
            }

            if (!cfdResult.errorMsg.empty()) {
                DrawText(cfdResult.errorMsg.c_str(), 10, screenHeight - 80, 15, RED);
            }

            DrawFPS(screenWidth - 100, 10);

        EndDrawing();
    }

    // De-Initialization
    if (modelLoaded) UnloadModel(model);

    CloseWindow();

    return 0;
}
