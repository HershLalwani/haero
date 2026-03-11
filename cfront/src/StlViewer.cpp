#include "StlViewer.h"

#include <iostream>
#include <filesystem>
#include <array>
#include <cstdio>
#include <sstream>

#include <vtkSTLReader.h>
#include <vtkPolyDataMapper.h>
#include <vtkActor.h>
#include <vtkActor2D.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkProperty.h>
#include <vtkProperty2D.h>
#include <vtkCamera.h>
#include <vtkAxesActor.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkPolyDataNormals.h>
#include <vtkNamedColors.h>
#include <vtkLight.h>
#include <vtkTextActor.h>
#include <vtkTextProperty.h>
#include <vtkCallbackCommand.h>
#include <vtkCoordinate.h>
#include <vtkPolyDataMapper2D.h>
#include <vtkRegularPolygonSource.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPolyData.h>
#include <vtkNew.h>

// ---------------------------------------------------------------------------
// Utility: run a command and capture stdout
// ---------------------------------------------------------------------------
static std::string execCommand(const std::string& cmd) {
    std::array<char, 256> buffer;
    std::string result;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
        result += buffer.data();
    }
    pclose(pipe);
    // Trim trailing newline
    while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    return result;
}

// ---------------------------------------------------------------------------
// Create a filled rectangle as a vtkActor2D (pixel coordinates)
// ---------------------------------------------------------------------------
static vtkSmartPointer<vtkActor2D> makeRectActor2D(
    double x, double y, double w, double h,
    double r, double g, double b, double opacity = 1.0)
{
    auto points = vtkSmartPointer<vtkPoints>::New();
    points->InsertNextPoint(x,     y,     0);
    points->InsertNextPoint(x + w, y,     0);
    points->InsertNextPoint(x + w, y + h, 0);
    points->InsertNextPoint(x,     y + h, 0);

    auto quad = vtkSmartPointer<vtkCellArray>::New();
    vtkIdType ids[4] = {0, 1, 2, 3};
    quad->InsertNextCell(4, ids);

    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    polyData->SetPolys(quad);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper2D>::New();
    mapper->SetInputData(polyData);

    // Use display coordinates (pixels)
    auto coord = vtkSmartPointer<vtkCoordinate>::New();
    coord->SetCoordinateSystemToDisplay();
    mapper->SetTransformCoordinate(coord);

    auto actor = vtkSmartPointer<vtkActor2D>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(r, g, b);
    actor->GetProperty()->SetOpacity(opacity);

    return actor;
}

// ---------------------------------------------------------------------------
// Custom interactor style: extends trackball camera with key bindings
// and sidebar click detection
// ---------------------------------------------------------------------------
class CFrontInteractorStyle : public vtkInteractorStyleTrackballCamera {
public:
    static CFrontInteractorStyle* New();
    vtkTypeMacro(CFrontInteractorStyle, vtkInteractorStyleTrackballCamera);

    void OnKeyPress() override {
        std::string key = this->Interactor->GetKeySym();

        if (key == "r" || key == "R") {
            this->CurrentRenderer->ResetCamera();
            this->CurrentRenderer->GetRenderWindow()->Render();
        } else if (key == "w" || key == "W") {
            if (m_actor) {
                int rep = m_actor->GetProperty()->GetRepresentation();
                if (rep == VTK_SURFACE) {
                    m_actor->GetProperty()->SetRepresentationToWireframe();
                } else {
                    m_actor->GetProperty()->SetRepresentationToSurface();
                }
                this->CurrentRenderer->GetRenderWindow()->Render();
            }
        } else if (key == "o" || key == "O") {
            if (m_viewer) {
                m_viewer->openFileDialog();
            }
        } else if (key == "q" || key == "Q" || key == "Escape") {
            this->Interactor->ExitCallback();
        } else {
            vtkInteractorStyleTrackballCamera::OnKeyPress();
        }
    }

    void OnLeftButtonDown() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();

        // Check if click is in sidebar region
        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) {
            // Check if click is on the "Open STL" button
            // Button geometry: x=20, y=winH-150, w=sidebarPx-40, h=50
            double btnTop = winSize[1] - 100;
            double btnBot = winSize[1] - 150;
            double btnLeft = 20;
            double btnRight = sidebarPixelWidth - 20;

            if (clickPos[0] >= btnLeft && clickPos[0] <= btnRight &&
                clickPos[1] >= btnBot  && clickPos[1] <= btnTop) {
                if (m_viewer) {
                    m_viewer->openFileDialog();
                }
                return;
            }
            // Click in sidebar but not on button -- ignore (don't rotate)
            return;
        }

        // Otherwise, delegate to trackball camera
        vtkInteractorStyleTrackballCamera::OnLeftButtonDown();
    }

    void OnMiddleButtonDown() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) return;
        vtkInteractorStyleTrackballCamera::OnMiddleButtonDown();
    }

    void OnRightButtonDown() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) return;
        vtkInteractorStyleTrackballCamera::OnRightButtonDown();
    }

    void OnMouseWheelForward() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) return;
        vtkInteractorStyleTrackballCamera::OnMouseWheelForward();
    }

    void OnMouseWheelBackward() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) return;
        vtkInteractorStyleTrackballCamera::OnMouseWheelBackward();
    }

    void SetModelActor(vtkActor* actor) { m_actor = actor; }
    void SetViewer(StlViewer* viewer) { m_viewer = viewer; }

private:
    vtkActor* m_actor = nullptr;
    StlViewer* m_viewer = nullptr;
};

vtkStandardNewMacro(CFrontInteractorStyle);

// ---------------------------------------------------------------------------
// StlViewer implementation
// ---------------------------------------------------------------------------

StlViewer::StlViewer() {
    setupRenderer();
}

StlViewer::~StlViewer() = default;

void StlViewer::setupRenderer() {
    // Scene renderer (right portion of window)
    m_sceneRenderer = vtkSmartPointer<vtkRenderer>::New();
    m_sceneRenderer->SetBackground(0.12, 0.12, 0.14);
    m_sceneRenderer->SetBackground2(0.22, 0.22, 0.26);
    m_sceneRenderer->GradientBackgroundOn();
    m_sceneRenderer->SetViewport(SIDEBAR_WIDTH, 0.0, 1.0, 1.0);

    // Sidebar renderer (left portion)
    m_sidebarRenderer = vtkSmartPointer<vtkRenderer>::New();
    m_sidebarRenderer->SetBackground(0.08, 0.08, 0.10);
    m_sidebarRenderer->SetViewport(0.0, 0.0, SIDEBAR_WIDTH, 1.0);
    m_sidebarRenderer->InteractiveOff();

    // Render window
    m_renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    m_renderWindow->SetWindowName("CFront - CFD Viewer");
    m_renderWindow->SetMultiSamples(4);
    m_renderWindow->AddRenderer(m_sidebarRenderer);
    m_renderWindow->AddRenderer(m_sceneRenderer);
    m_renderWindow->SetFullScreen(true);

    // Interactor
    m_interactor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    m_interactor->SetRenderWindow(m_renderWindow);
}

void StlViewer::setupSidebar() {
    int* winSize = m_renderWindow->GetSize();
    double sidebarPx = winSize[0] * SIDEBAR_WIDTH;

    // --- App title ---
    m_titleText = vtkSmartPointer<vtkTextActor>::New();
    m_titleText->SetInput("CFront");
    m_titleText->GetTextProperty()->SetFontSize(36);
    m_titleText->GetTextProperty()->SetColor(0.85, 0.85, 0.90);
    m_titleText->GetTextProperty()->SetBold(true);
    m_titleText->GetTextProperty()->SetFontFamilyToCourier();
    m_titleText->SetPosition(24, winSize[1] - 55);
    m_sidebarRenderer->AddViewProp(m_titleText);

    // --- Subtitle ---
    auto subtitleText = vtkSmartPointer<vtkTextActor>::New();
    subtitleText->SetInput("CFD Model Viewer");
    subtitleText->GetTextProperty()->SetFontSize(18);
    subtitleText->GetTextProperty()->SetColor(0.50, 0.50, 0.55);
    subtitleText->GetTextProperty()->SetFontFamilyToCourier();
    subtitleText->SetPosition(24, winSize[1] - 82);
    m_sidebarRenderer->AddViewProp(subtitleText);

    // --- "Open STL" button background ---
    double btnX = 20;
    double btnY = winSize[1] - 150;
    double btnW = sidebarPx - 40;
    double btnH = 50;
    m_openButtonBg = makeRectActor2D(btnX, btnY, btnW, btnH, 0.20, 0.40, 0.70, 0.9);
    m_sidebarRenderer->AddViewProp(m_openButtonBg);

    // --- "Open STL" button label ---
    m_openButtonText = vtkSmartPointer<vtkTextActor>::New();
    m_openButtonText->SetInput("Open STL File");
    m_openButtonText->GetTextProperty()->SetFontSize(22);
    m_openButtonText->GetTextProperty()->SetColor(1.0, 1.0, 1.0);
    m_openButtonText->GetTextProperty()->SetBold(true);
    m_openButtonText->GetTextProperty()->SetFontFamilyToCourier();
    m_openButtonText->SetPosition(btnX + 12, btnY + 12);
    m_sidebarRenderer->AddViewProp(m_openButtonText);

    // --- Separator line ---
    auto sep = makeRectActor2D(20, winSize[1] - 170, sidebarPx - 40, 1, 0.25, 0.25, 0.28);
    m_sidebarRenderer->AddViewProp(sep);

    // --- Controls help at bottom of sidebar ---
    m_controlsText = vtkSmartPointer<vtkTextActor>::New();
    m_controlsText->SetInput(
        "Controls\n"
        "---------------------\n"
        "LMB       Rotate\n"
        "MMB       Pan\n"
        "Scroll    Zoom\n"
        "W         Wireframe\n"
        "R         Reset view\n"
        "O         Open file\n"
        "Q/Esc     Quit"
    );
    m_controlsText->GetTextProperty()->SetFontSize(18);
    m_controlsText->GetTextProperty()->SetColor(0.45, 0.45, 0.50);
    m_controlsText->GetTextProperty()->SetFontFamilyToCourier();
    m_controlsText->SetPosition(24, 30);
    m_sidebarRenderer->AddViewProp(m_controlsText);

    // --- File info overlay on scene renderer (top-right of main viewport) ---
    m_fileInfoText = vtkSmartPointer<vtkTextActor>::New();
    m_fileInfoText->SetInput("");
    m_fileInfoText->GetTextProperty()->SetFontSize(18);
    m_fileInfoText->GetTextProperty()->SetColor(0.75, 0.75, 0.80);
    m_fileInfoText->GetTextProperty()->SetFontFamilyToCourier();
    m_fileInfoText->GetTextProperty()->SetJustificationToRight();
    // Position near top-right of the scene viewport area
    int sceneWidth = winSize[0] - static_cast<int>(sidebarPx);
    m_fileInfoText->SetPosition(sceneWidth - 20, winSize[1] - 30);
    m_sceneRenderer->AddViewProp(m_fileInfoText);

    // Show initial state
    updateModelInfo();
}

void StlViewer::setupAxesWidget() {
    m_axesActor = vtkSmartPointer<vtkAxesActor>::New();
    m_axesActor->SetTotalLength(1.0, 1.0, 1.0);
    m_axesActor->SetShaftTypeToCylinder();
    m_axesActor->SetCylinderRadius(0.02);

    m_axesWidget = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
    m_axesWidget->SetOrientationMarker(m_axesActor);
    m_axesWidget->SetInteractor(m_interactor);
    // Position in bottom-left of the scene viewport (not the sidebar)
    m_axesWidget->SetViewport(SIDEBAR_WIDTH, 0.0, SIDEBAR_WIDTH + 0.08, 0.10);
    m_axesWidget->EnabledOn();
    m_axesWidget->InteractiveOff();
}

void StlViewer::clearModel() {
    if (m_modelActor) {
        m_sceneRenderer->RemoveActor(m_modelActor);
        m_modelActor = nullptr;
    }
    m_polyData = nullptr;
    m_hasModel = false;
    m_loadedFilename.clear();
}

bool StlViewer::loadSTL(const std::string& filepath) {
    // Validate file exists
    if (!std::filesystem::exists(filepath)) {
        std::cerr << "[CFront] Error: file not found: " << filepath << std::endl;
        return false;
    }

    // Validate extension
    auto ext = std::filesystem::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext != ".stl") {
        std::cerr << "[CFront] Warning: file does not have .stl extension: " << filepath << std::endl;
    }

    std::cout << "[CFront] Loading STL: " << filepath << std::endl;

    // Read STL file
    auto reader = vtkSmartPointer<vtkSTLReader>::New();
    reader->SetFileName(filepath.c_str());
    reader->Update();

    auto newPolyData = reader->GetOutput();
    if (!newPolyData || newPolyData->GetNumberOfPoints() == 0) {
        std::cerr << "[CFront] Error: failed to read STL or file is empty." << std::endl;
        return false;
    }

    // Clear old model if any
    clearModel();

    m_polyData = newPolyData;
    m_loadedFilename = std::filesystem::path(filepath).filename().string();

    std::cout << "[CFront] Loaded " << m_polyData->GetNumberOfPoints() << " points, "
              << m_polyData->GetNumberOfCells() << " triangles." << std::endl;

    // Compute normals for smooth shading
    auto normals = vtkSmartPointer<vtkPolyDataNormals>::New();
    normals->SetInputData(m_polyData);
    normals->ComputePointNormalsOn();
    normals->ComputeCellNormalsOn();
    normals->SplittingOn();
    normals->SetFeatureAngle(30.0);
    normals->Update();

    // Create mapper
    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(normals->GetOutputPort());

    // Create actor
    m_modelActor = vtkSmartPointer<vtkActor>::New();
    m_modelActor->SetMapper(mapper);
    applyColorMap();

    m_sceneRenderer->AddActor(m_modelActor);
    m_hasModel = true;

    // Update the interactor style's model actor reference
    auto style = dynamic_cast<CFrontInteractorStyle*>(m_interactor->GetInteractorStyle());
    if (style) {
        style->SetModelActor(m_modelActor);
    }

    // Update sidebar info
    updateModelInfo();
    resetCamera();

    // Re-render if window is already active
    if (m_renderWindow->GetMapped()) {
        m_renderWindow->Render();
    }

    return true;
}

void StlViewer::updateModelInfo() {
    if (!m_fileInfoText) return;

    if (m_hasModel && m_polyData) {
        std::ostringstream oss;
        oss << m_loadedFilename
            << "   |   " << m_polyData->GetNumberOfPoints() << " vertices"
            << "   |   " << m_polyData->GetNumberOfCells() << " triangles";

        double bounds[6];
        m_polyData->GetBounds(bounds);
        oss << "   |   Bounds: "
            << std::fixed << std::setprecision(1)
            << "[" << bounds[0] << ", " << bounds[1] << "] x "
            << "[" << bounds[2] << ", " << bounds[3] << "] x "
            << "[" << bounds[4] << ", " << bounds[5] << "]";

        m_fileInfoText->SetInput(oss.str().c_str());
        m_fileInfoText->GetTextProperty()->SetColor(0.70, 0.70, 0.75);
    } else {
        m_fileInfoText->SetInput("");
    }
}

void StlViewer::applyColorMap() {
    if (!m_modelActor) return;

    auto prop = m_modelActor->GetProperty();
    prop->SetColor(0.45, 0.55, 0.70);
    prop->SetSpecular(0.4);
    prop->SetSpecularPower(40.0);
    prop->SetDiffuse(0.7);
    prop->SetAmbient(0.15);
    prop->SetInterpolationToPhong();
}

void StlViewer::resetCamera() {
    m_sceneRenderer->ResetCamera();

    auto camera = m_sceneRenderer->GetActiveCamera();
    double* focalPt = camera->GetFocalPoint();
    double dist = camera->GetDistance();

    camera->SetPosition(
        focalPt[0] + dist * 0.6,
        focalPt[1] + dist * 0.4,
        focalPt[2] + dist * 0.7
    );
    camera->SetViewUp(0.0, 1.0, 0.0);
    m_sceneRenderer->ResetCameraClippingRange();
}

void StlViewer::openFileDialog() {
    std::cout << "[CFront] Opening file dialog..." << std::endl;

    // Use macOS osascript for a native file dialog
    std::string cmd =
        "osascript -e 'POSIX path of (choose file of type {\"public.standard-tesselation-format\", \"com.3d-stl\"} "
        "with prompt \"Select an STL file\" "
        "default location (path to desktop folder))'  2>/dev/null";

    // If the UTI types don't work, fall back to extension-based filtering
    std::string result = execCommand(cmd);

    if (result.empty()) {
        // Try fallback without UTI types
        cmd = "osascript -e 'POSIX path of (choose file "
              "with prompt \"Select an STL file\" "
              "default location (path to desktop folder))' 2>/dev/null";
        result = execCommand(cmd);
    }

    if (result.empty()) {
        std::cout << "[CFront] File dialog cancelled." << std::endl;
        return;
    }

    std::cout << "[CFront] Selected: " << result << std::endl;
    loadSTL(result);
}

void StlViewer::setupInteraction() {
    auto style = vtkSmartPointer<CFrontInteractorStyle>::New();
    style->SetViewer(this);
    if (m_modelActor) {
        style->SetModelActor(m_modelActor);
    }
    m_interactor->SetInteractorStyle(style);
    m_interactor->SetDesiredUpdateRate(60.0);
}

void StlViewer::run() {
    // Set up interaction
    setupInteraction();
    setupAxesWidget();

    // Initial render to get window size, then build sidebar
    m_renderWindow->Render();
    setupSidebar();

    // Add lighting to scene renderer
    auto keyLight = vtkSmartPointer<vtkLight>::New();
    keyLight->SetPosition(1.0, 1.0, 1.0);
    keyLight->SetFocalPoint(0, 0, 0);
    keyLight->SetIntensity(0.8);
    keyLight->SetColor(1.0, 1.0, 1.0);
    m_sceneRenderer->AddLight(keyLight);

    auto fillLight = vtkSmartPointer<vtkLight>::New();
    fillLight->SetPosition(-1.0, 0.5, -0.5);
    fillLight->SetFocalPoint(0, 0, 0);
    fillLight->SetIntensity(0.3);
    fillLight->SetColor(0.9, 0.9, 1.0);
    m_sceneRenderer->AddLight(fillLight);

    std::cout << "[CFront] Starting interactive viewer (fullscreen)..." << std::endl;
    std::cout << "  Left mouse button:   Rotate" << std::endl;
    std::cout << "  Middle mouse button: Pan" << std::endl;
    std::cout << "  Scroll wheel:        Zoom" << std::endl;
    std::cout << "  W:                   Toggle wireframe" << std::endl;
    std::cout << "  R:                   Reset camera" << std::endl;
    std::cout << "  O:                   Open STL file" << std::endl;
    std::cout << "  Q / Escape:          Quit" << std::endl;

    m_renderWindow->Render();
    m_interactor->Start();
}
