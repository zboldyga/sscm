/* sscm_v3.c: x86-64-v3 (AVX2 + BMI1/BMI2 + POPCNT + LZCNT) unity translation unit. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define SSCM_MOD_NAME "_sscm_v3"
#define SSCM_INIT_FN  PyInit__sscm_v3

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
