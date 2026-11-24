add_llvm_executable(mini-npu-codegen mini-npu-codegen.cpp)
llvm_update_compile_flags(mini-npu-codegen)
target_link_libraries(mini-npu-codegen PRIVATE
  MLIRNPUDialect
  MLIRTopDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRParser
  LLVMSupport
)
mlir_check_all_link_libraries(mini-npu-codegen)
