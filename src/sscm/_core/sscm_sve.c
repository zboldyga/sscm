/* sscm_sve.c: ARM64 SVE / SVE2 server unity translation unit (AWS Graviton 3/4, NVIDIA Grace). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#ifndef SSCM_BUILD_SVE
#define SSCM_BUILD_SVE 1
#endif
#define SSCM_MOD_NAME "_sscm_sve"
#define SSCM_INIT_FN  PyInit__sscm_sve

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
