"""Verification suite for SSCM's unified Python + C documentation system."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tomllib

import numpy as np
import pytest
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
GEN_SCRIPT = DOCS_DIR / "scripts" / "gen_ref_pages.py"


def _load_gen_ref_module():
    spec = importlib.util.spec_from_file_location("_sscm_gen_ref_pages", str(GEN_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GEN = _load_gen_ref_module()
SSCM = GEN.ensure_sscm_importable()


def _find_c_compiler() -> list[str] | None:
    if sys.platform == "win32":
        cl = shutil.which("cl")
        return [cl] if cl else None
    cc_raw = os.environ.get("SSCM_CC") or os.environ.get("CC") or sysconfig.get_config_var("CC") or ""
    parts = shlex.split(cc_raw) if cc_raw else []
    if parts and shutil.which(parts[0]) is not None:
        return parts
    for cand in ("clang", "gcc", "cc"):
        if shutil.which(cand):
            return [cand]
    return None


def test_get_include_and_packaging_metadata() -> None:
    assert "get_include" in SSCM.__all__
    inc_dir = SSCM.get_include()
    assert isinstance(inc_dir, str)
    inc_path = Path(inc_dir)
    assert inc_path.is_dir()
    assert (inc_path / "c_api.h").is_file()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert "docs" in opt_deps
    docs_deps_joined = " ".join(opt_deps["docs"])
    for pkg in ("mkdocs", "mkdocs-material", "mkdocstrings", "mkdocs-gen-files"):
        assert pkg in docs_deps_joined

    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["sscm"]
    assert "_core/c_api.h" in pkg_data


def test_python_api_directives_100_percent_coverage_and_resolution() -> None:
    directives = GEN.extract_python_directives()
    assert len(directives) > 0

    qualnames = [q for _, _, q in directives]
    assert len(qualnames) == len(set(qualnames)), f"Duplicate ::: directives found: {qualnames}"

    for _, _, qualname in directives:
        resolved = GEN.resolve_python_qualname(qualname)
        assert resolved is not None or hasattr(SSCM, qualname.split(".", 1)[1])

    expected = GEN.expected_public_python_symbols(SSCM)
    documented = set(qualnames)
    assert documented == expected, (
        f"Missing={sorted(expected - documented)}, Stale={sorted(documented - expected)}"
    )
    assert GEN.verify_python_api_coverage() == []


def test_c_api_header_docblocks_and_declaration_immutability() -> None:
    model = GEN.parse_c_api_header()
    assert model.file_doc
    assert [m.name for m in model.macros] == ["SSCM_C_API_CAPSULE_NAME", "SSCM_C_API_VERSION"]
    for mac in model.macros:
        assert mac.doc, f"Macro {mac.name} missing /** ... */ docblock"

    assert [td.name for td in model.typedefs] == [
        "sscm_view_handle",
        "sscm_row_cursor",
        "sscm_ext_item_fn",
        "sscm_c_api_item_fn",
        "sscm_c_api_v1",
    ]
    for td in model.typedefs:
        assert td.doc, f"Typedef {td.name} missing /** ... */ docblock"

    assert model.struct_name == "sscm_c_api_v1"
    assert [m.name for m in model.members] == [
        "api_version",
        "unwrap_view",
        "parallel_for",
        "should_stop",
        "set_error",
        "decode_row_f64",
        "row_buf_cap",
    ]
    for mem in model.members:
        assert mem.doc, f"sscm_c_api_v1.{mem.name} missing /** ... */ docblock"

    # Verify stripping /** ... */ docblocks yields the exact untouched ABI v1 declarations
    raw_c_api = (Path(SSCM.get_include()) / "c_api.h").read_text(encoding="utf-8")
    stripped = re.sub(r"/\*\*.*?\*/", "", raw_c_api, flags=re.DOTALL)
    norm_tokens = " ".join(stripped.split())
    expected_declarations = (
        "#ifndef SSCM_C_API_H #define SSCM_C_API_H "
        "#ifndef Py_PYTHON_H struct _object; typedef struct _object PyObject; #endif "
        "#include <stddef.h> #include <stdint.h> "
        '#define SSCM_C_API_CAPSULE_NAME "sscm._C_API" '
        "#define SSCM_C_API_VERSION 1u "
        "typedef struct sscm_view_handle sscm_view_handle; "
        "typedef struct sscm_row_cursor sscm_row_cursor; "
        "typedef void (*sscm_ext_item_fn)( void *ctx, int64_t item, int slot, "
        "sscm_row_cursor *cursor, void *extra_scratch ); "
        "typedef sscm_ext_item_fn sscm_c_api_item_fn; "
        "typedef struct { "
        "uint32_t api_version; /* SSCM_C_API_VERSION == 1 */ "
        "int (*unwrap_view)( PyObject *view_obj, const sscm_view_handle **out_handle, "
        "int64_t *out_n_rows, int64_t *out_n_cols, int *out_max_slots, int *out_has_dup_cols ); "
        "int (*parallel_for)( const sscm_view_handle *handle, int64_t n_items, int nthreads, "
        "size_t extra_scratch_bytes, sscm_ext_item_fn fn, void *ctx ); "
        "int (*should_stop)(sscm_row_cursor *cursor); "
        "void (*set_error)(sscm_row_cursor *cursor, int err_code); "
        "size_t (*decode_row_f64)( sscm_row_cursor *cursor, int64_t ro, "
        "int32_t *out_cols, double *out_vals ); "
        "size_t (*row_buf_cap)(const sscm_view_handle *handle); "
        "} sscm_c_api_v1; "
        "#endif /* SSCM_C_API_H */"
    )
    assert norm_tokens == expected_declarations

    rendered = GEN.render_c_api_page()
    assert GEN.C_API_MARKER not in rendered
    for mem in model.members:
        assert f"`sscm_c_api_v1.{mem.name}`" in rendered


def test_c_api_header_compiles_and_executes_downstream_extension(tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX C compiler smoke test skipped on Windows")
    cc = _find_c_compiler()
    if cc is None:
        pytest.skip("No C compiler available")

    inc_dir = SSCM.get_include()

    # 1. Headless C11 compilation without <Python.h>
    headless_c = tmp_path / "headless_check.c"
    headless_o = tmp_path / "headless_check.o"
    headless_c.write_text(
        '#include <c_api.h>\n'
        "uint32_t check_ver(const sscm_c_api_v1 *api) {\n"
        "    return api ? api->api_version : SSCM_C_API_VERSION;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [*cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{inc_dir}", "-c", str(headless_c), "-o", str(headless_o)],
        check=True,
    )

    # 2. Live downstream Python C extension exercising the documented c_api.md pattern
    py_inc = sysconfig.get_path("include")
    if not py_inc:
        pytest.skip("Python headers unavailable")

    ext_c = tmp_path / "_doc_capi_smoke.c"
    ext_sfx = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    ext_so = tmp_path / f"_doc_capi_smoke{ext_sfx}"
    ext_c.write_text(
        "#define PY_SSIZE_T_CLEAN\n"
        "#include <Python.h>\n"
        "#include <c_api.h>\n\n"
        "typedef struct {\n"
        "    const sscm_c_api_v1 *api;\n"
        "    size_t row_cap;\n"
        "    double *out_sums;\n"
        "} smoke_ctx;\n\n"
        "static void smoke_worker(void *vctx, int64_t row, int slot, sscm_row_cursor *cur, void *scratch) {\n"
        "    (void)slot;\n"
        "    smoke_ctx *ctx = (smoke_ctx *)vctx;\n"
        "    if (ctx->api->should_stop(cur)) return;\n"
        "    double *vals = (double *)scratch;\n"
        "    int32_t *cols = (int32_t *)(vals + ctx->row_cap);\n"
        "    size_t nnz = ctx->api->decode_row_f64(cur, row, cols, vals);\n"
        "    if (nnz == (size_t)-1) return;\n"
        "    double s = 0.0;\n"
        "    for (size_t j = 0; j < nnz; j++) s += vals[j];\n"
        "    ctx->out_sums[row] = s;\n"
        "}\n\n"
        "static PyObject *py_row_sums(PyObject *self, PyObject *args) {\n"
        "    (void)self;\n"
        "    PyObject *view_obj = NULL, *out_obj = NULL;\n"
        "    if (!PyArg_ParseTuple(args, \"OO\", &view_obj, &out_obj)) return NULL;\n"
        "    const sscm_c_api_v1 *api = (const sscm_c_api_v1 *)PyCapsule_Import(SSCM_C_API_CAPSULE_NAME, 0);\n"
        "    if (!api) {\n"
        "        PyErr_Clear();\n"
        "        PyObject *lib = PyImport_ImportModule(\"sscm._lib\");\n"
        "        if (!lib) return NULL;\n"
        "        PyObject *cap = PyObject_GetAttrString(lib, \"C_API\");\n"
        "        Py_DECREF(lib);\n"
        "        if (!cap) return NULL;\n"
        "        api = (const sscm_c_api_v1 *)PyCapsule_GetPointer(cap, SSCM_C_API_CAPSULE_NAME);\n"
        "        Py_DECREF(cap);\n"
        "        if (!api) return NULL;\n"
        "    }\n"
        "    if (api->api_version != SSCM_C_API_VERSION) {\n"
        "        PyErr_SetString(PyExc_RuntimeError, \"version mismatch\");\n"
        "        return NULL;\n"
        "    }\n"
        "    const sscm_view_handle *h = NULL;\n"
        "    int64_t nr = 0, nc = 0;\n"
        "    int max_slots = 0, dup = 0;\n"
        "    if (api->unwrap_view(view_obj, &h, &nr, &nc, &max_slots, &dup) != 0) return NULL;\n"
        "    Py_buffer buf;\n"
        "    if (PyObject_GetBuffer(out_obj, &buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) return NULL;\n"
        "    size_t cap = api->row_buf_cap(h);\n"
        "    size_t scratch_bytes = cap * (sizeof(double) + sizeof(int32_t));\n"
        "    smoke_ctx ctx = {api, cap, (double *)buf.buf};\n"
        "    int rc = 0;\n"
        "    Py_BEGIN_ALLOW_THREADS\n"
        "    rc = api->parallel_for(h, nr, 2, scratch_bytes, smoke_worker, &ctx);\n"
        "    Py_END_ALLOW_THREADS\n"
        "    PyBuffer_Release(&buf);\n"
        "    if (rc != 0) {\n"
        "        PyErr_Format(PyExc_RuntimeError, \"parallel_for failed: %d\", rc);\n"
        "        return NULL;\n"
        "    }\n"
        "    Py_RETURN_NONE;\n"
        "}\n\n"
        "static PyMethodDef methods[] = {\n"
        "    {\"row_sums\", py_row_sums, METH_VARARGS, NULL},\n"
        "    {NULL, NULL, 0, NULL}\n"
        "};\n\n"
        "static struct PyModuleDef moddef = {\n"
        "    PyModuleDef_HEAD_INIT, \"_doc_capi_smoke\", NULL, 0, methods, NULL, NULL, NULL, NULL\n"
        "};\n"
        "PyMODINIT_FUNC PyInit__doc_capi_smoke(void) { return PyModuleDef_Init(&moddef); }\n",
        encoding="utf-8",
    )

    link_flags = ["-shared", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    subprocess.run(
        [*cc, "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror", f"-I{py_inc}", f"-I{inc_dir}", *link_flags, str(ext_c), "-o", str(ext_so)],
        check=True,
    )

    spec = importlib.util.spec_from_file_location("_doc_capi_smoke", str(ext_so))
    assert spec is not None and spec.loader is not None
    smoke_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke_mod)

    rng = np.random.default_rng(42)
    raw = sp.random(48, 64, density=0.2, format="csr", dtype=np.int32, random_state=rng)
    raw.data = np.abs(raw.data) % 15 + 1
    X = np.log1p(SSCM.SSCMMatrix(raw).astype(np.float64) * 1.5)
    cv = X.core_view(force_f64=True)
    assert cv is not None
    got = np.zeros(48, dtype=np.float64)
    smoke_mod.row_sums(cv, got)
    np.testing.assert_allclose(got, X.sum(axis=1), rtol=1e-12, atol=1e-12)


def test_headless_c11_core_modules_100_percent_coverage() -> None:
    core_dir = REPO_ROOT / "src" / "sscm" / "_core"
    disk_files = {p.name for p in core_dir.iterdir() if p.is_file() and p.suffix in {".h", ".c"}}
    parsed = GEN.parse_core_modules()
    assert set(parsed.keys()) == disk_files

    rendered = GEN.render_core_modules_page()
    assert GEN.CORE_MODULES_MARKER not in rendered
    for fn in sorted(disk_files):
        assert parsed[fn].summary, f"Empty summary parsed for {fn}"
        assert f"`{fn}`" in rendered

    for required_struct in (
        "sscm_layout",
        "sscm_store",
        "sscm_view",
        "sscm_rec",
        "sscm_vh",
        "sscm_row_cursor",
        "sscm_svec",
        "sscm_lfor64",
        "sscm_pfor64",
        "sscm_scratch",
    ):
        assert f"### `{required_struct}`" in rendered


def test_spec_single_source_of_truth_and_dtypes_guide_completeness() -> None:
    assert not (DOCS_DIR / "spec" / "format.md").exists(), (
        "spec/format.md must be generated virtually from spec/FORMAT.md without copy-paste"
    )
    assert GEN.render_spec_format_page() == (REPO_ROOT / "spec" / "FORMAT.md").read_text(encoding="utf-8")

    dtypes_doc = (DOCS_DIR / "concepts" / "dtypes-and-numerics.md").read_text(encoding="utf-8")
    for key_term in (
        "uint32",
        "4,294,967,295",
        "NonCountInputError",
        "OverflowError",
        "16,777,216",
        "sscm.read",
        "sscm.write",
        "uint64",
        "2^53",
        "DeviceSSCMMatrix.sum",
        "2^-1024",
        "LowRankOffset",
        "GroupOffset",
        "guarantees_finite_values",
    ):
        assert key_term in dtypes_doc, f"Missing expected concept term {key_term!r} in dtypes-and-numerics.md"


def test_mkdocs_nav_links_and_cli_check_script() -> None:
    stats = GEN.run_all_checks()
    assert stats["python_symbols"] >= 57
    assert stats["c_api_members"] == 7
    assert stats["core_files"] >= 25
    assert stats["nav_pages"] == 11

    proc = subprocess.run(
        [sys.executable, str(GEN_SCRIPT), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK: SSCM unified docs verified" in proc.stdout


def test_documented_dtype_promotion_and_disk_io_examples(tmp_path: Path) -> None:
    """Execute the `docs/concepts/dtypes-and-numerics.md` promotion and HDF5/Zarr persistence examples in CI."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == SSCM.__version__ == "0.1.0"
    assert "Development Status :: 4 - Beta" in pyproject["project"]["classifiers"]

    X = SSCM.SSCMMatrix(np.array([[0, 1, 3], [2, 0, 5]], dtype=np.uint32))
    X_f32 = X.astype(np.float32)
    assert X_f32.store is X.store
    assert np.log1p(X).dtype == np.dtype("float64")
    assert np.log1p(X_f32).dtype == np.dtype("float32")
    assert (X_f32 * 2).dtype == np.dtype("float32")
    assert (2 * X_f32).dtype == np.dtype("float32")
    assert (X_f32 / 2).dtype == np.dtype("float32")
    assert (X_f32 * 0.5).dtype == np.dtype("float64")
    assert (X_f32 * np.float32(0.5)).dtype == np.dtype("float32")
    assert (X_f32 - 1.0).dtype == np.dtype("float64")

    Y = np.log1p(X.astype(np.float32) * np.float32(0.5))
    assert Y.dtype == np.dtype("float32")
    for ext in ("h5ad", "zarr"):
        p = tmp_path / f"view.{ext}"
        SSCM.write(p, Y, overwrite=True)
        y_elem = SSCM.read(p, elem="X")
        y_adata = SSCM.read(p)
        assert y_elem.dtype == np.dtype("float32")
        assert y_adata.X.dtype == np.dtype("float32")
        np.testing.assert_array_equal(y_elem.toarray(), Y.toarray(), strict=True)


def test_mkdocs_strict_build_when_installed(tmp_path: Path) -> None:
    has_spec = importlib.util.find_spec("mkdocs") is not None
    mkdocs_bin = shutil.which("mkdocs")
    if not has_spec and mkdocs_bin is None:
        pytest.skip("mkdocs is not installed in this environment")

    site_dir = tmp_path / "site"
    cmd = (
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(site_dir)]
        if has_spec
        else [str(mkdocs_bin), "build", "--strict", "-d", str(site_dir)]
    )
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    assert (site_dir / "index.html").is_file()
