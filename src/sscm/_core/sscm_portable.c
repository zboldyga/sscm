/* sscm_portable.c: Portable C11 unity translation unit (+ baseline ARM64 NEON on aarch64). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define SSCM_MOD_NAME "_sscm"
#define SSCM_INIT_FN  PyInit__sscm

#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
