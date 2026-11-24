#include "Top/TopDialect.h"
#include "Top/TopOps.h"

#include "Top/TopOpsDialect.cpp.inc"

void mlir::top::TopDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Top/TopOps.cpp.inc"
      >();
}
