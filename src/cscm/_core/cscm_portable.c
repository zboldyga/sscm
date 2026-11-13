/* cscm_portable.c: Portable C11 unity translation unit (+ baseline ARM64 NEON on aarch64). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define CSCM_MOD_NAME "_cscm"
#define CSCM_INIT_FN  PyInit__cscm

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
