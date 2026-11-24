#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "Top/TopDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <cstring>
#include <string>

using namespace mlir;
using namespace mlir::npu;
namespace cl = llvm::cl;
namespace json = llvm::json;

namespace {

cl::opt<std::string> inputPath("input", cl::desc("Lowered Command MLIR file"),
                               cl::Required);
cl::opt<std::string> outDir("out-dir", cl::desc("Output directory"),
                            cl::Required);

static bool writeBinary(StringRef path, StringRef data) {
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec) {
    llvm::errs() << "error: cannot write " << path << ": " << ec.message()
                 << "\n";
    return false;
  }
  os << data;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "MiniNPUCompiler code generator\n");

  DialectRegistry registry;
  registry.insert<NPUDialect, top::TopDialect, arith::ArithDialect,
                  func::FuncDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();

  auto module = parseSourceFile<ModuleOp>(inputPath, &ctx);
  if (!module) {
    llvm::errs() << "error: failed to parse " << inputPath << "\n";
    return 1;
  }

  func::FuncOp mainFunc;
  for (auto f : module->getOps<func::FuncOp>()) {
    mainFunc = f;
    break;
  }
  if (!mainFunc) {
    llvm::errs() << "error: no func.func found\n";
    return 1;
  }

  auto dramAttr = mainFunc->getAttrOfType<ArrayAttr>("npu.dram_tensors");
  if (!dramAttr) {
    llvm::errs() << "error: missing npu.dram_tensors (run --npu-lower-to-cmd first)\n";
    return 1;
  }

  // 1. Serialize DRAM tensor table & identify inputs / outputs.
  json::Array tensorsJson, inputsJson, outputsJson;
  llvm::DenseMap<int64_t, int64_t> dramBaseById;
  for (Attribute attr : dramAttr) {
    auto dict = cast<DictionaryAttr>(attr);
    int64_t id = cast<IntegerAttr>(dict.get("id")).getInt();
    StringRef name = cast<StringAttr>(dict.get("name")).getValue();
    StringRef kind = cast<StringAttr>(dict.get("kind")).getValue();
    int64_t rows = cast<IntegerAttr>(dict.get("rows")).getInt();
    int64_t cols = cast<IntegerAttr>(dict.get("cols")).getInt();
    int64_t elemBytes = cast<IntegerAttr>(dict.get("elem_bytes")).getInt();
    int64_t base = cast<IntegerAttr>(dict.get("base")).getInt();
    int64_t sizeBytes = cast<IntegerAttr>(dict.get("size_bytes")).getInt();
    dramBaseById[id] = base;

    tensorsJson.push_back(json::Object{
        {"id", id},
        {"name", name.str()},
        {"kind", kind.str()},
        {"rows", rows},
        {"cols", cols},
        {"dtype", elemBytes == 4 ? "float32" : "int8"},
        {"elem_bytes", elemBytes},
        {"base", base},
        {"size_bytes", sizeBytes},
    });
    if (kind == "input")
      inputsJson.push_back(json::Object{{"name", name.str()}, {"tensor_id", id}});
    else if (kind == "output")
      outputsJson.push_back(json::Object{{"name", name.str()}, {"tensor_id", id}});
  }

  // 2. Pack constant weights/biases into flat weights.bin.
  std::string weightsBytes;
  json::Array weightsJson;
  for (Operation &op : mainFunc.front()) {
    auto cst = dyn_cast<arith::ConstantOp>(&op);
    if (!cst)
      continue;
    auto tidAttr = cst->getAttrOfType<IntegerAttr>("npu.tensor_id");
    if (!tidAttr)
      continue;
    int64_t tid = tidAttr.getInt();
    int64_t fileOff = static_cast<int64_t>(weightsBytes.size());

    if (auto fpAttr = dyn_cast<DenseFPElementsAttr>(cst.getValue())) {
      for (const APFloat &v : fpAttr.getValues<APFloat>()) {
        float f = v.convertToFloat();
        char buf[4];
        std::memcpy(buf, &f, 4);
        weightsBytes.append(buf, 4);
      }
    } else if (auto intAttr = dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
      for (const APInt &v : intAttr.getValues<APInt>()) {
        int8_t b = static_cast<int8_t>(v.getSExtValue());
        weightsBytes.push_back(static_cast<char>(b));
      }
    }
    int64_t sizeBytes = static_cast<int64_t>(weightsBytes.size()) - fileOff;
    weightsJson.push_back(json::Object{
        {"tensor_id", tid},
        {"dram_base", dramBaseById[tid]},
        {"file_offset", fileOff},
        {"size_bytes", sizeBytes},
    });
  }

  // 3. Emit flat instruction stream directly from NPU Command Ops.
  json::Array instrsJson;
  for (Operation &op : mainFunc.front()) {
    if (auto z = dyn_cast<ZeroOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "ZERO"},
          {"sram_addr", z.getSramAddr()},
          {"rows", z.getRows()},
          {"cols", z.getCols()},
          {"elem_bytes", z.getElemBytes()},
      });
    } else if (auto ld = dyn_cast<DMALoadOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "DMA_LOAD"},
          {"tensor_id", ld.getTensorId()},
          {"dram_offset", ld.getDramOffset()},
          {"sram_addr", ld.getSramAddr()},
          {"rows", ld.getRows()},
          {"cols", ld.getCols()},
          {"src_stride_bytes", ld.getSrcStrideBytes()},
          {"elem_bytes", ld.getElemBytes()},
          {"async", ld.getAsyncFlag()},
          {"event_id", static_cast<int64_t>(ld.getEventId())},
      });
    } else if (auto st = dyn_cast<DMAStoreOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "DMA_STORE"},
          {"tensor_id", st.getTensorId()},
          {"dram_offset", st.getDramOffset()},
          {"sram_addr", st.getSramAddr()},
          {"rows", st.getRows()},
          {"cols", st.getCols()},
          {"dst_stride_bytes", st.getDstStrideBytes()},
          {"elem_bytes", st.getElemBytes()},
          {"async", st.getAsyncFlag()},
          {"event_id", static_cast<int64_t>(st.getEventId())},
      });
    } else if (auto mm = dyn_cast<MatMulTileOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "MATMUL_TILE"},
          {"a_sram", mm.getASram()},
          {"b_sram", mm.getBSram()},
          {"c_sram", mm.getCSram()},
          {"m", mm.getM()},
          {"n", mm.getN()},
          {"k", mm.getK()},
          {"is_int8", mm.getIsInt8()},
          {"a_scale", static_cast<double>(mm.getAScale().convertToFloat())},
          {"b_scale", static_cast<double>(mm.getBScale().convertToFloat())},
          {"out_scale", static_cast<double>(mm.getOutScale().convertToFloat())},
          {"bias_sram", static_cast<int64_t>(mm.getBiasSram())},
          {"has_relu", mm.getHasRelu()},
          {"is_last_k", mm.getIsLastK()},
          {"out_sram", mm.getOutSram()},
          {"out_is_int8", mm.getOutIsInt8()},
      });
    } else if (auto v = dyn_cast<VecOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "VEC_OP"},
          {"op_kind", v.getOpKind().str()},
          {"a_sram", v.getASram()},
          {"b_sram", static_cast<int64_t>(v.getBSram())},
          {"out_sram", v.getOutSram()},
          {"rows", v.getRows()},
          {"cols", v.getCols()},
          {"is_bias_1d", v.getIsBias_1d()},
          {"has_relu", v.getHasRelu()},
          {"is_int8", v.getIsInt8()},
          {"a_scale", static_cast<double>(v.getAScale().convertToFloat())},
          {"b_scale", static_cast<double>(v.getBScale().convertToFloat())},
          {"out_scale", static_cast<double>(v.getOutScale().convertToFloat())},
      });
    } else if (auto w = dyn_cast<WaitOp>(&op)) {
      instrsJson.push_back(json::Object{
          {"opcode", "WAIT"},
          {"event_id", w.getEventId()},
      });
    }
  }

  std::string targetName = "virtual-npu-v1";
  if (auto t = mainFunc->getAttrOfType<StringAttr>("npu.target"))
    targetName = t.getValue().str();
  int64_t dramTotal = 0;
  if (auto d = mainFunc->getAttrOfType<IntegerAttr>("npu.dram_total_bytes"))
    dramTotal = d.getInt();
  int64_t sramPeak = 0;
  if (auto s = mainFunc->getAttrOfType<IntegerAttr>("npu.sram_peak_bytes"))
    sramPeak = s.getInt();

  json::Object program{
      {"target", targetName},
      {"dram_total_bytes", dramTotal},
      {"sram_peak_bytes", sramPeak},
      {"tensors", std::move(tensorsJson)},
      {"inputs", std::move(inputsJson)},
      {"outputs", std::move(outputsJson)},
      {"weights", std::move(weightsJson)},
      {"instructions", std::move(instrsJson)},
  };

  if (auto ec = llvm::sys::fs::create_directories(outDir)) {
    llvm::errs() << "error: cannot create " << outDir << ": " << ec.message()
                 << "\n";
    return 1;
  }

  SmallString<256> progPath(outDir), weightPath(outDir);
  llvm::sys::path::append(progPath, "program.json");
  llvm::sys::path::append(weightPath, "weights.bin");

  std::string progStr;
  llvm::raw_string_ostream progOs(progStr);
  progOs << llvm::formatv("{0:2}\n", json::Value(std::move(program)));

  if (!writeBinary(progPath, progStr) || !writeBinary(weightPath, weightsBytes))
    return 1;
  return 0;
}
