#include "StlViewer.h"

#include <iostream>
#include <string>

static void printUsage(const char* programName) {
    std::cout << "CFront - CFD Model Viewer" << std::endl;
    std::cout << "Usage: " << programName << " [model.stl]" << std::endl;
    std::cout << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  -h, --help    Show this help message" << std::endl;
    std::cout << std::endl;
    std::cout << "Loads an STL CAD model and displays it in an interactive 3D viewer." << std::endl;
    std::cout << "If no file is specified, opens with an empty viewport." << std::endl;
    std::cout << "Use the sidebar button or press O to open a file." << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc >= 2) {
        std::string arg = argv[1];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    StlViewer viewer;

    // Load file from command line if provided
    if (argc >= 2) {
        std::string filepath = argv[1];
        if (!viewer.loadSTL(filepath)) {
            std::cerr << "[CFront] Warning: failed to load " << filepath
                      << ". Starting with empty viewport." << std::endl;
        }
    }

    viewer.run();
    return 0;
}
