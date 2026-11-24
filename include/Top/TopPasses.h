#pragma once

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::top {
std::unique_ptr<Pass> createTopFusionPass();
std::unique_ptr<Pass> createTopToNPUPass();
void registerTopPasses();
} // namespace mlir::top
