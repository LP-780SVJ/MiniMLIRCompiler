#include "NPU/HardwareConfig.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir::npu;

llvm::Expected<HardwareConfig>
mlir::npu::loadHardwareConfig(llvm::StringRef path) {
  HardwareConfig cfg;
  if (path.empty())
    return cfg; // Use built-in virtual-npu-v1 defaults.

  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf)
    return llvm::createStringError(buf.getError(), "cannot read %s",
                                   path.str().c_str());

  auto parsed = llvm::json::parse((*buf)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError("hardware config must be a JSON object");

  if (auto s = root->getString("target"))
    cfg.target = s->str();
  if (auto v = root->getNumber("clock_mhz"))
    cfg.clockMHz = *v;

  if (auto *comp = root->getObject("compute")) {
    if (auto v = comp->getInteger("fp32_macs_per_cycle"))
      cfg.fp32MacsPerCycle = *v;
    if (auto v = comp->getInteger("int8_macs_per_cycle"))
      cfg.int8MacsPerCycle = *v;
    if (auto v = comp->getInteger("vec_lanes_per_cycle"))
      cfg.vecLanesPerCycle = *v;
    if (auto v = comp->getInteger("setup_cycles"))
      cfg.computeSetupCycles = *v;
    if (auto *tile = comp->getObject("native_tile")) {
      if (auto v = tile->getInteger("m"))
        cfg.nativeTileM = *v;
      if (auto v = tile->getInteger("n"))
        cfg.nativeTileN = *v;
      if (auto v = tile->getInteger("k"))
        cfg.nativeTileK = *v;
    }
  }

  if (auto *mem = root->getObject("memory")) {
    if (auto v = mem->getInteger("sram_bytes"))
      cfg.sramBytes = *v;
    if (auto v = mem->getInteger("alignment_bytes"))
      cfg.alignmentBytes = *v;
    if (auto v = mem->getNumber("dram_bandwidth_gbps"))
      cfg.dramBandwidthGBps = *v;
    if (auto v = mem->getInteger("dma_setup_cycles"))
      cfg.dmaSetupCycles = *v;
  }

  return cfg;
}
