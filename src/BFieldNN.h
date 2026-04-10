#pragma once

#include "BFieldPINN.h"
#include <array>
#include <memory>
#include <string>

class BFieldNN {
public:
    explicit BFieldNN(const std::string& model_dir = "./onnx_models/PINN");
    ~BFieldNN();

    std::array<double, 3> getB(const Vector3& pos) const;
    void setUseGPU(bool use_gpu);

private:
    std::unique_ptr<BFieldPINN> pinn_;
};
