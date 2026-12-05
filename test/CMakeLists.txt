set(MINI_ONNX_PYTHON "" CACHE FILEPATH "Python interpreter with numpy and onnx")

# 1. MLIR Dialect & Verifier tests
add_test(NAME ir-top-parse-valid
  COMMAND $<TARGET_FILE:mini-opt> ${CMAKE_CURRENT_SOURCE_DIR}/ir/fusion.mlir -o /dev/null)

add_test(NAME ir-top-reject-invalid-shape
  COMMAND $<TARGET_FILE:mini-opt> --verify-diagnostics
    ${CMAKE_CURRENT_SOURCE_DIR}/ir/invalid_shape.mlir -o /dev/null)

# 2. Compiler Pass IR transformation & E2E Benchmark regression tests
find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
if(MINI_ONNX_PYTHON)
  set(TEST_PYTHON "${MINI_ONNX_PYTHON}")
elseif(Python3_Interpreter_FOUND)
  set(TEST_PYTHON "${Python3_EXECUTABLE}")
endif()

if(TEST_PYTHON)
  add_test(NAME ir-passes-unit
    COMMAND "${TEST_PYTHON}" -B ${CMAKE_CURRENT_SOURCE_DIR}/ir/test_passes.py
      $<TARGET_FILE:mini-opt>)

  add_test(NAME e2e-deepresmlp-benchmark
    COMMAND "${TEST_PYTHON}" -B ${CMAKE_CURRENT_SOURCE_DIR}/e2e/test_benchmark.py
      $<TARGET_FILE:mini-opt> $<TARGET_FILE:mini-npu-codegen>)
  add_test(NAME e2e-minimobilenet-benchmark
    COMMAND "${TEST_PYTHON}" -B ${CMAKE_CURRENT_SOURCE_DIR}/e2e/test_mobilenet_benchmark.py
      $<TARGET_FILE:mini-opt> $<TARGET_FILE:mini-npu-codegen>)
  add_test(NAME e2e-conv-vgg11-benchmark
    COMMAND "${TEST_PYTHON}" -B ${CMAKE_CURRENT_SOURCE_DIR}/e2e/test_conv_benchmark.py
      $<TARGET_FILE:mini-opt> $<TARGET_FILE:mini-npu-codegen>)
  if(DEFINED ENV{PYTHONPATH})
    set_tests_properties(e2e-deepresmlp-benchmark e2e-minimobilenet-benchmark e2e-conv-vgg11-benchmark PROPERTIES
      ENVIRONMENT "PYTHONPATH=$ENV{PYTHONPATH}")
  endif()
endif()
