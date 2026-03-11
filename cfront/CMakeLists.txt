cmake_minimum_required(VERSION 3.20)
project(cfront VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find VTK
find_package(VTK REQUIRED COMPONENTS
    CommonCore
    CommonColor
    CommonDataModel
    CommonTransforms
    FiltersCore
    FiltersGeneral
    FiltersSources
    IOGeometry
    InteractionStyle
    InteractionWidgets
    RenderingCore
    RenderingOpenGL2
    RenderingFreeType
    RenderingAnnotation
)

message(STATUS "VTK version: ${VTK_VERSION}")
message(STATUS "VTK libraries: ${VTK_LIBRARIES}")

# Application sources
add_executable(cfront
    src/main.cpp
    src/StlViewer.cpp
)

target_include_directories(cfront PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(cfront PRIVATE ${VTK_LIBRARIES})

# VTK module autoinit (required for VTK 9+)
vtk_module_autoinit(
    TARGETS cfront
    MODULES ${VTK_LIBRARIES}
)
