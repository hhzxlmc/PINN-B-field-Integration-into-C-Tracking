// BFieldPINN.h
#pragma once
#include <string>
#include <vector>
#include <memory>
#include <array>
#include <onnxruntime_cxx_api.h>

#ifndef VECTOR3_DEFINED
#define VECTOR3_DEFINED
struct Vector3 { double x, y, z; };
#endif

class BFieldPINN {
public:
    BFieldPINN(const std::string& model_dir = "./onnx_models/PINN");
    ~BFieldPINN();

    std::array<double, 3> getB(const Vector3& pos) const;
    void setUseGPU(bool use_gpu);

private:
    struct PartModel {
        std::unique_ptr<Ort::Session> session;
    };
    std::vector<PartModel> models_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    bool use_gpu_ = false;

    int getPartID(const Vector3& pos) const;
};