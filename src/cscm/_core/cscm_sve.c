/* cscm_sve.c: ARM64 SVE / SVE2 server unity translation unit (AWS Graviton 3/4, NVIDIA Grace). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#ifndef CSCM_BUILD_SVE
#define CSCM_BUILD_SVE 1
#endif
#define CSCM_MOD_NAME "_cscm_sve"
#define CSCM_INIT_FN  PyInit__cscm_sve

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
