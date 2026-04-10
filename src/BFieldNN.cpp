#include "BFieldNN.h"

BFieldNN::BFieldNN(const std::string& model_dir)
    : pinn_(std::make_unique<BFieldPINN>(model_dir)) {}

BFieldNN::~BFieldNN() = default;

std::array<double, 3> BFieldNN::getB(const Vector3& pos) const {
    return pinn_->getB(pos);
}

void BFieldNN::setUseGPU(bool use_gpu) {
    pinn_->setUseGPU(use_gpu);
}
