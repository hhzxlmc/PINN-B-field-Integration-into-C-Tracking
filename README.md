# PINN ONNX Interface for C++ Tracking

This folder provides a minimal C++ interface to use the PINN-interpolated magnetic field with ONNX Runtime.
The design is intended for tracking frameworks that already expose a function like B(position).

## Goal

- Replace or wrap an existing magnetic-field provider with a neural-network-backed implementation.
- Keep the call pattern unchanged at the tracking layer: input is position, output is Bx, By, Bz.
- Enable straightforward benchmarking against the current field implementation.

## Included Files

- CMakeLists.txt
- test.cpp
- src/BFieldPINN.h
- src/BFieldPINN.cpp
- src/BFieldNN.h
- src/BFieldNN.cpp
- onnx_models/PINN/pinn_part01.onnx ... pinn_part10.onnx

## Interface Summary

- BFieldPINN: low-level ONNX Runtime inference over partitioned PINN models.
- BFieldNN: lightweight wrapper exposing getB(position) and optional GPU switch.

For integration, your tracking code can call BFieldNN::getB(const Vector3& pos) where your previous magnetic-field class returned B as a function of position.

## Build Requirements

- CMake 3.14 or newer
- C++17 compiler
- ONNX Runtime (headers and library)

Homebrew default locations on macOS:

- /opt/homebrew/opt/onnxruntime (Apple Silicon)
- /usr/local/opt/onnxruntime (Intel)

If your path differs, update ONNX_RUNTIME_ROOT in CMakeLists.txt.

## Build and Run

From this PINN directory:

cmake -S . -B build
cmake --build build -j4
./build/test_bfield

## Integration Notes for Tracking Code

- If your current class already provides B(position), replacement is conceptually direct.
- Keep a wrapper class to minimize changes in upstream tracking modules.
- Start with CPU inference for validation, then evaluate acceleration options if needed.
- Measure latency and throughput in realistic event loops before production deployment.

## Benchmark Recommendation

At minimum, compare:

- Average time per field query
- Tail latency (p95 or p99)
- Total tracking runtime impact
- Numerical agreement versus baseline field map in representative regions
