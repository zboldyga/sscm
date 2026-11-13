/* cscm_v4.c: x86-64-v4 (AVX-512F/BW/VL/DQ + AVX2/BMI2) unity translation unit. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define CSCM_MOD_NAME "_cscm_v4"
#define CSCM_INIT_FN  PyInit__cscm_v4

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
