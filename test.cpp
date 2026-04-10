// test_bfield.cpp
#include "BFieldNN.h"
#include <iostream>
#include <iomanip>
#include <vector>

int main() {
    std::cout << "=== Testing PINN B-Field Model ===\n\n";

    BFieldNN bfield("./onnx_models/PINN");

    std::cout << std::fixed << std::setprecision(6);

    std::vector<Vector3> test_positions = {
        {5.0, 3.0, 12.5},
        {0.0, 0.0, 0.0},
        {10.0, -5.0, 25.0},
        {-7.5, 2.2, 60.0},
        {1.2, -3.4, 95.0}
    };

    for (size_t i = 0; i < test_positions.size(); ++i) {
        const auto& pos = test_positions[i];
        auto B = bfield.getB(pos);

        std::cout << "Test " << (i + 1) << "\n";
        std::cout << "Position: (" << pos.x << ", " << pos.y << ", " << pos.z << ")\n";
        std::cout << "B-field -> B = (" << B[0] << ", " << B[1] << ", " << B[2] << ")\n\n";
    }

    return 0;
}