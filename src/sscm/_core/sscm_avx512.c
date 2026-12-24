/* sscm_avx512.c: AVX-512F/BW/VL/DQ + AVX2/BMI2 unity translation unit. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#ifndef SSCM_BUILD_AVX512
#define SSCM_BUILD_AVX512 1
#endif
#define SSCM_MOD_NAME "_sscm_avx512"
#define SSCM_INIT_FN  PyInit__sscm_avx512

#if defined(__x86_64__) || defined(_M_X64)
#include "validate.c"
#include "encode.c"
#include "ops_impl.h"
#include "module.c"
#else
#include "port.h"
EXPORT PyMODINIT_FUNC PyInit__sscm_avx512(void) {
    PyErr_SetString(PyExc_ImportError, "_sscm_avx512 requires x86_64");
    return NULL;
}
#endif
