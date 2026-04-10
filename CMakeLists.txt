cmake_minimum_required(VERSION 3.14)
project(ONNXBField LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Homebrew on Apple Silicon usually installs to /opt/homebrew.
set(ONNX_RUNTIME_ROOT "/opt/homebrew/opt/onnxruntime" CACHE PATH "Path to ONNX Runtime root")

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS
        "${ONNX_RUNTIME_ROOT}/include/onnxruntime"
        "${ONNX_RUNTIME_ROOT}/include"
        "/usr/local/opt/onnxruntime/include/onnxruntime"
        "/usr/local/opt/onnxruntime/include"
)

find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS
        "${ONNX_RUNTIME_ROOT}/lib"
        "/usr/local/opt/onnxruntime/lib"
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found. Set ONNX_RUNTIME_ROOT to your install path.")
endif()

add_library(bfield_nn
    src/BFieldPINN.cpp
    src/BFieldNN.cpp
)

target_include_directories(bfield_nn
    PUBLIC
        src
        ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(bfield_nn
    PUBLIC
        ${ONNXRUNTIME_LIBRARY}
)

add_executable(test_bfield
    test.cpp
)

target_link_libraries(test_bfield
    PRIVATE
        bfield_nn
)
