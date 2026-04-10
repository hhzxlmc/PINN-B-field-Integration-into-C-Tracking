// BFieldPINN.cpp
#include "BFieldPINN.h"
#include <fstream>
#include <iostream>

BFieldPINN::BFieldPINN(const std::string& model_dir) : env_(ORT_LOGGING_LEVEL_WARNING, "BFieldPINN") {
    session_options_.SetIntraOpNumThreads(4);
    session_options_.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

    for (int i = 1; i <= 10; ++i) {
        std::string path = model_dir + "/pinn_part" + (i < 10 ? "0" : "") + std::to_string(i) + ".onnx";
        if (!std::ifstream(path).good()) continue;
        PartModel pm;
        pm.session = std::make_unique<Ort::Session>(env_, path.c_str(), session_options_);
        models_.push_back(std::move(pm));
        std::cout << "Loaded PINN Part " << i << "\n";
    }
}

BFieldPINN::~BFieldPINN() = default;

void BFieldPINN::setUseGPU(bool use_gpu) { use_gpu_ = use_gpu; }

int BFieldPINN::getPartID(const Vector3& pos) const {
    // 简单按 Z 方向均匀划分（可根据您的实际 part 分割逻辑修改）
    return std::max(1, std::min(10, static_cast<int>(pos.z / 10.0) + 1)); // 示例逻辑
}

std::array<double, 3> BFieldPINN::getB(const Vector3& pos) const {
    int part = getPartID(pos) - 1;
    if (part < 0 || part >= models_.size()) return {0.0, 0.0, 0.0};

    std::array<float, 3> input = {float(pos.x), float(pos.y), float(pos.z)};
    std::array<int64_t, 2> shape = {1, 3};

    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault),
        input.data(), 3, shape.data(), 2);

    const char* input_names[] = {"position"};
    const char* output_names[] = {"B_field"};

    auto outputs = models_[part].session->Run(Ort::RunOptions{nullptr}, input_names, &in_tensor, 1,
                                              output_names, 1);

    if (outputs.empty() || !outputs[0].IsTensor()) return {0.0, 0.0, 0.0};

    auto* out_data = outputs[0].GetTensorMutableData<float>();
    auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    size_t out_count = out_info.GetElementCount();
    if (!out_data || out_count < 3) return {0.0, 0.0, 0.0};

    return {out_data[0], out_data[1], out_data[2]};
}