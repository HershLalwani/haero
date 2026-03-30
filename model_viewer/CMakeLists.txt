cmake_minimum_required(VERSION 3.20)
project(ModelViewer CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
    raylib
    URL https://github.com/raysan5/raylib/archive/refs/tags/5.0.tar.gz
)
FetchContent_MakeAvailable(raylib)

FetchContent_Declare(
    httplib
    URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.15.3.tar.gz
)
FetchContent_MakeAvailable(httplib)

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(nlohmann_json)

add_executable(ModelViewer main.cpp)
target_link_libraries(ModelViewer PRIVATE raylib httplib nlohmann_json::nlohmann_json)

if(APPLE)
    target_link_libraries(ModelViewer PRIVATE "-framework IOKit" "-framework Cocoa" "-framework OpenGL")
endif()
