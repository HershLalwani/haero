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
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPolyData.h>
#include <vtkCommand.h>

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
// Custom interactor style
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

        double sidebarPixelWidth = winSize[0] * StlViewer::SIDEBAR_WIDTH;
        if (clickPos[0] < sidebarPixelWidth) {
            // Replicate the same layout math from layoutUI() to find button bounds
            int winH = winSize[1];
            double scale = static_cast<double>(winH) / 1440.0;
            if (scale < 0.5) scale = 0.5;

            double margin = 24.0 * scale;
            int titleFontSize = static_cast<int>(36 * scale);
            if (titleFontSize < 18) titleFontSize = 18;
            int subtitleFontSize = static_cast<int>(18 * scale);
            if (subtitleFontSize < 10) subtitleFontSize = 10;

            double subtitleY = winH - margin - titleFontSize - subtitleFontSize - 6 * scale;
            double btnH = 50.0 * scale;
            if (btnH < 30) btnH = 30;
            double btnMargin = 20.0 * scale;
            double btnY = subtitleY - btnH - 18 * scale;

            double btnLeft = btnMargin;
            double btnRight = sidebarPixelWidth - btnMargin;
            double btnBot = btnY;
            double btnTop = btnY + btnH;

            if (clickPos[0] >= btnLeft && clickPos[0] <= btnRight &&
                clickPos[1] >= btnBot  && clickPos[1] <= btnTop) {
                if (m_viewer) {
                    m_viewer->openFileDialog();
                }
                return;
            }
            return;
        }

        vtkInteractorStyleTrackballCamera::OnLeftButtonDown();
    }

    void OnMiddleButtonDown() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        if (clickPos[0] < winSize[0] * StlViewer::SIDEBAR_WIDTH) return;
        vtkInteractorStyleTrackballCamera::OnMiddleButtonDown();
    }

    void OnRightButtonDown() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        if (clickPos[0] < winSize[0] * StlViewer::SIDEBAR_WIDTH) return;
        vtkInteractorStyleTrackballCamera::OnRightButtonDown();
    }

    void OnMouseWheelForward() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        if (clickPos[0] < winSize[0] * StlViewer::SIDEBAR_WIDTH) return;
        vtkInteractorStyleTrackballCamera::OnMouseWheelForward();
    }

    void OnMouseWheelBackward() override {
        int* clickPos = this->Interactor->GetEventPosition();
        int* winSize = this->Interactor->GetRenderWindow()->GetSize();
        if (clickPos[0] < winSize[0] * StlViewer::SIDEBAR_WIDTH) return;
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
// Resize callback (static, forwarded to StlViewer::layoutUI)
// ---------------------------------------------------------------------------
static void onWindowResize(vtkObject* caller, unsigned long /*eventId*/,
                           void* clientData, void* /*callData*/) {
    auto* viewer = static_cast<StlViewer*>(clientData);
    viewer->layoutUI();
}

// ---------------------------------------------------------------------------
// StlViewer implementation
// ---------------------------------------------------------------------------

StlViewer::StlViewer() {
    setupRenderer();
}

StlViewer::~StlViewer() = default;

// ---------------------------------------------------------------------------
// Update the four points of an existing rect actor in-place
// ---------------------------------------------------------------------------
void StlViewer::updateRectPoints(vtkActor2D* actor,
                                 double x, double y, double w, double h) {
    auto* mapper = dynamic_cast<vtkPolyDataMapper2D*>(actor->GetMapper());
    if (!mapper) return;
    auto* pd = dynamic_cast<vtkPolyData*>(mapper->GetInput());
    if (!pd) return;
    auto* pts = pd->GetPoints();
    if (!pts || pts->GetNumberOfPoints() < 4) return;

    pts->SetPoint(0, x,     y,     0);
    pts->SetPoint(1, x + w, y,     0);
    pts->SetPoint(2, x + w, y + h, 0);
    pts->SetPoint(3, x,     y + h, 0);
    pts->Modified();
}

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

    // Get screen resolution
    std::string res = execCommand(
        "osascript -e 'tell application \"Finder\" to get bounds of window of desktop' 2>/dev/null"
    );
    int screenW = 2560, screenH = 1440;
    if (!res.empty()) {
        if (sscanf(res.c_str(), "%*d, %*d, %d, %d", &screenW, &screenH) != 2) {
            screenW = 2560;
            screenH = 1440;
        }
    }

    // Render window -- maximized regular window (not exclusive fullscreen)
    m_renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    m_renderWindow->SetWindowName("CFront - CFD Viewer");
    m_renderWindow->SetMultiSamples(4);
    m_renderWindow->AddRenderer(m_sidebarRenderer);
    m_renderWindow->AddRenderer(m_sceneRenderer);
    m_renderWindow->SetSize(screenW, screenH);
    m_renderWindow->SetPosition(0, 0);
    m_renderWindow->BordersOff();

    // Interactor
    m_interactor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    m_interactor->SetRenderWindow(m_renderWindow);
}

// ---------------------------------------------------------------------------
// setupSidebar: create all actors once, add to renderers, then layoutUI()
// ---------------------------------------------------------------------------
void StlViewer::setupSidebar() {
    // --- Title ---
    m_titleText = vtkSmartPointer<vtkTextActor>::New();
    m_titleText->SetInput("CFront");
    m_titleText->GetTextProperty()->SetColor(0.85, 0.85, 0.90);
    m_titleText->GetTextProperty()->SetBold(true);
    m_titleText->GetTextProperty()->SetFontFamilyToCourier();
    m_sidebarRenderer->AddViewProp(m_titleText);

    // --- Subtitle ---
    m_subtitleText = vtkSmartPointer<vtkTextActor>::New();
    m_subtitleText->SetInput("CFD Model Viewer");
    m_subtitleText->GetTextProperty()->SetColor(0.50, 0.50, 0.55);
    m_subtitleText->GetTextProperty()->SetFontFamilyToCourier();
    m_sidebarRenderer->AddViewProp(m_subtitleText);

    // --- Button background (initial dummy rect, layoutUI will fix it) ---
    m_openButtonBg = makeRectActor2D(0, 0, 1, 1, 0.20, 0.40, 0.70, 0.9);
    m_sidebarRenderer->AddViewProp(m_openButtonBg);

    // --- Button label ---
    m_openButtonText = vtkSmartPointer<vtkTextActor>::New();
    m_openButtonText->SetInput("Open STL File");
    m_openButtonText->GetTextProperty()->SetColor(1.0, 1.0, 1.0);
    m_openButtonText->GetTextProperty()->SetBold(true);
    m_openButtonText->GetTextProperty()->SetFontFamilyToCourier();
    m_sidebarRenderer->AddViewProp(m_openButtonText);

    // --- Separator ---
    m_separatorLine = makeRectActor2D(0, 0, 1, 1, 0.25, 0.25, 0.28);
    m_sidebarRenderer->AddViewProp(m_separatorLine);

    // --- Controls ---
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
    m_controlsText->GetTextProperty()->SetColor(0.45, 0.45, 0.50);
    m_controlsText->GetTextProperty()->SetFontFamilyToCourier();
    m_sidebarRenderer->AddViewProp(m_controlsText);

    // --- File info overlay (on scene renderer) ---
    m_fileInfoText = vtkSmartPointer<vtkTextActor>::New();
    m_fileInfoText->SetInput("");
    m_fileInfoText->GetTextProperty()->SetColor(0.75, 0.75, 0.80);
    m_fileInfoText->GetTextProperty()->SetFontFamilyToCourier();
    m_fileInfoText->GetTextProperty()->SetJustificationToRight();
    m_sceneRenderer->AddViewProp(m_fileInfoText);

    m_sidebarBuilt = true;

    // Register resize callback
    m_resizeCallback = vtkSmartPointer<vtkCallbackCommand>::New();
    m_resizeCallback->SetCallback(onWindowResize);
    m_resizeCallback->SetClientData(this);
    m_renderWindow->AddObserver(vtkCommand::WindowResizeEvent, m_resizeCallback);

    // Initial layout + info
    layoutUI();
    updateModelInfo();
}

// ---------------------------------------------------------------------------
// layoutUI: reposition everything based on current window dimensions
// ---------------------------------------------------------------------------
void StlViewer::layoutUI() {
    if (!m_sidebarBuilt) return;

    int* winSize = m_renderWindow->GetSize();
    int winW = winSize[0];
    int winH = winSize[1];
    double sidebarPx = winW * SIDEBAR_WIDTH;

    // Scale factor relative to a 1440p reference height
    double scale = static_cast<double>(winH) / 1440.0;
    if (scale < 0.5) scale = 0.5;

    // Margins scale with window
    double margin = 24.0 * scale;

    // --- Font sizes (scale proportionally) ---
    int titleFontSize    = static_cast<int>(36 * scale);
    int subtitleFontSize = static_cast<int>(18 * scale);
    int buttonFontSize   = static_cast<int>(22 * scale);
    int controlsFontSize = static_cast<int>(18 * scale);
    int infoFontSize     = static_cast<int>(18 * scale);

    // Clamp minimums
    if (titleFontSize < 18)    titleFontSize = 18;
    if (subtitleFontSize < 10) subtitleFontSize = 10;
    if (buttonFontSize < 12)   buttonFontSize = 12;
    if (controlsFontSize < 10) controlsFontSize = 10;
    if (infoFontSize < 10)     infoFontSize = 10;

    // --- Title ---
    m_titleText->GetTextProperty()->SetFontSize(titleFontSize);
    m_titleText->SetPosition(margin, winH - margin - titleFontSize);

    // --- Subtitle ---
    double subtitleY = winH - margin - titleFontSize - subtitleFontSize - 6 * scale;
    m_subtitleText->GetTextProperty()->SetFontSize(subtitleFontSize);
    m_subtitleText->SetPosition(margin, subtitleY);

    // --- Button ---
    double btnMargin = 20.0 * scale;
    double btnH = 50.0 * scale;
    if (btnH < 30) btnH = 30;
    double btnY = subtitleY - btnH - 18 * scale;
    double btnX = btnMargin;
    double btnW = sidebarPx - 2 * btnMargin;

    updateRectPoints(m_openButtonBg, btnX, btnY, btnW, btnH);

    m_openButtonText->GetTextProperty()->SetFontSize(buttonFontSize);
    m_openButtonText->SetPosition(btnX + 12 * scale, btnY + (btnH - buttonFontSize) / 2.0);

    // --- Separator ---
    double sepY = btnY - 14 * scale;
    updateRectPoints(m_separatorLine, btnMargin, sepY, sidebarPx - 2 * btnMargin, 1);

    // --- Controls (bottom of sidebar) ---
    m_controlsText->GetTextProperty()->SetFontSize(controlsFontSize);
    m_controlsText->SetPosition(margin, margin);

    // --- File info (top-right of scene viewport) ---
    m_fileInfoText->GetTextProperty()->SetFontSize(infoFontSize);
    int sceneWidth = winW - static_cast<int>(sidebarPx);
    m_fileInfoText->SetPosition(sceneWidth - 20 * scale, winH - 30 * scale);
}

void StlViewer::setupAxesWidget() {
    m_axesActor = vtkSmartPointer<vtkAxesActor>::New();
    m_axesActor->SetTotalLength(1.0, 1.0, 1.0);
    m_axesActor->SetShaftTypeToCylinder();
    m_axesActor->SetCylinderRadius(0.02);

    m_axesWidget = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
    m_axesWidget->SetOrientationMarker(m_axesActor);
    m_axesWidget->SetInteractor(m_interactor);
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
    if (!std::filesystem::exists(filepath)) {
        std::cerr << "[CFront] Error: file not found: " << filepath << std::endl;
        return false;
    }

    auto ext = std::filesystem::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext != ".stl") {
        std::cerr << "[CFront] Warning: file does not have .stl extension: " << filepath << std::endl;
    }

    std::cout << "[CFront] Loading STL: " << filepath << std::endl;

    auto reader = vtkSmartPointer<vtkSTLReader>::New();
    reader->SetFileName(filepath.c_str());
    reader->Update();

    auto newPolyData = reader->GetOutput();
    if (!newPolyData || newPolyData->GetNumberOfPoints() == 0) {
        std::cerr << "[CFront] Error: failed to read STL or file is empty." << std::endl;
        return false;
    }

    clearModel();

    m_polyData = newPolyData;
    m_loadedFilename = std::filesystem::path(filepath).filename().string();

    std::cout << "[CFront] Loaded " << m_polyData->GetNumberOfPoints() << " points, "
              << m_polyData->GetNumberOfCells() << " triangles." << std::endl;

    auto normals = vtkSmartPointer<vtkPolyDataNormals>::New();
    normals->SetInputData(m_polyData);
    normals->ComputePointNormalsOn();
    normals->ComputeCellNormalsOn();
    normals->SplittingOn();
    normals->SetFeatureAngle(30.0);
    normals->Update();

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(normals->GetOutputPort());

    m_modelActor = vtkSmartPointer<vtkActor>::New();
    m_modelActor->SetMapper(mapper);
    applyColorMap();

    m_sceneRenderer->AddActor(m_modelActor);
    m_hasModel = true;

    auto style = dynamic_cast<CFrontInteractorStyle*>(m_interactor->GetInteractorStyle());
    if (style) {
        style->SetModelActor(m_modelActor);
    }

    updateModelInfo();
    resetCamera();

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

    std::string cmd =
        "osascript -e 'POSIX path of (choose file of type {\"public.standard-tesselation-format\", \"com.3d-stl\"} "
        "with prompt \"Select an STL file\" "
        "default location (path to desktop folder))'  2>/dev/null";

    std::string result = execCommand(cmd);

    if (result.empty()) {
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
    setupInteraction();
    setupAxesWidget();

    // Initial render to get window size, then build sidebar
    m_renderWindow->Render();
    setupSidebar();

    // Lighting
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

    std::cout << "[CFront] Starting interactive viewer..." << std::endl;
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
