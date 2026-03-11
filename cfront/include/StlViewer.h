#pragma once

#include <string>
#include <functional>
#include <vtkSmartPointer.h>

class vtkRenderer;
class vtkRenderWindow;
class vtkRenderWindowInteractor;
class vtkActor;
class vtkActor2D;
class vtkPolyData;
class vtkAxesActor;
class vtkOrientationMarkerWidget;
class vtkTextActor;

/// StlViewer: loads an STL CAD model and displays it in an interactive
/// VTK render window with rotation, pan, and zoom.
/// Features a sidebar with an "Open STL" button and opens fullscreen.
class StlViewer {
public:
    StlViewer();
    ~StlViewer();

    /// Load an STL file (binary or ASCII) from disk.
    /// Can be called at any time to replace the current model.
    /// Returns true on success.
    bool loadSTL(const std::string& filepath);

    /// Launch the interactive render window (blocking). Starts fullscreen.
    /// If no STL was loaded, shows an empty viewport with the sidebar.
    void run();

    /// Open a native file dialog and load the selected STL.
    void openFileDialog();

    /// Sidebar width in normalized viewport coordinates.
    static constexpr double SIDEBAR_WIDTH = 0.18;

private:
    void setupRenderer();
    void setupSidebar();
    void setupAxesWidget();
    void setupInteraction();
    void resetCamera();
    void applyColorMap();
    void clearModel();
    void updateModelInfo();

    // Renderers
    vtkSmartPointer<vtkRenderer>                 m_sceneRenderer;
    vtkSmartPointer<vtkRenderer>                 m_sidebarRenderer;
    vtkSmartPointer<vtkRenderWindow>             m_renderWindow;
    vtkSmartPointer<vtkRenderWindowInteractor>   m_interactor;

    // Model
    vtkSmartPointer<vtkActor>                    m_modelActor;
    vtkSmartPointer<vtkPolyData>                 m_polyData;

    // Axes
    vtkSmartPointer<vtkAxesActor>                m_axesActor;
    vtkSmartPointer<vtkOrientationMarkerWidget>  m_axesWidget;

    // Sidebar UI elements
    vtkSmartPointer<vtkTextActor>                m_titleText;
    vtkSmartPointer<vtkTextActor>                m_openButtonText;
    vtkSmartPointer<vtkActor2D>                  m_openButtonBg;
    vtkSmartPointer<vtkTextActor>                m_controlsText;

    // Scene overlay (main viewport)
    vtkSmartPointer<vtkTextActor>                m_fileInfoText;
    vtkSmartPointer<vtkActor2D>                  m_fileInfoBg;

    // Loaded file info
    std::string m_loadedFilename;
    bool m_hasModel = false;
};
