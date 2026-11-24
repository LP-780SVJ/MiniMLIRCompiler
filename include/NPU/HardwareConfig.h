#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <string>

namespace mlir::npu {

struct HardwareConfig {
  std::string target = "virtual-npu-v1";
  double clockMHz = 500.0;
  int64_t fp32MacsPerCycle = 256;
  int64_t int8MacsPerCycle = 1024;
  int64_t vecLanesPerCycle = 64;
  int64_t computeSetupCycles = 16;
  int64_t nativeTileM = 64;
  int64_t nativeTileN = 64;
  int64_t nativeTileK = 64;
  int64_t sramBytes = 131072;
  int64_t alignmentBytes = 64;
  double dramBandwidthGBps = 16.0;
  int64_t dmaSetupCycles = 32;
};

llvm::Expected<HardwareConfig> loadHardwareConfig(llvm::StringRef path);

inline int64_t alignUp(int64_t size, int64_t align) {
  return (size + align - 1) / align * align;
}

} // namespace mlir::npu
