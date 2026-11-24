#pragma once

#include "mlir/Pass/Pass.h"
#include <memory>
#include <string>

namespace mlir::npu {
std::unique_ptr<Pass> createNPUQuantizePass(std::string calibPath = "");
std::unique_ptr<Pass> createNPUTilingPass(std::string configPath = "",
                                          std::string mode = "optimized");
std::unique_ptr<Pass> createNPULowerToCmdPass(std::string configPath = "",
                                              bool doubleBuffer = false);
void registerNPUPasses();
} // namespace mlir::npu
