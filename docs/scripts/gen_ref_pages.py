"""Zero-drift documentation generator and standalone verifier for SSCM.

Operates in two modes:
1. Inside `mkdocs build --strict` / `mkdocs serve` via `mkdocs-gen-files` (`__name__ == "<run_path>"`):
   - Emits `spec/format.md` virtually from `spec/FORMAT.md` (single source of truth).
   - Emits `api/c/c_api.md` virtually by injecting auto-extracted C declarations and `/** ... */`
     docblocks from `src/sscm/_core/c_api.h` into `docs/api/c/c_api.md`.
   - Emits `api/c/core_modules.md` virtually by injecting the auto-extracted 27-module C11 inventory,
     core struct definitions, and primary entrypoints from `src/sscm/_core/*.{h,c}` into
     `docs/api/c/core_modules.md`.
   - Verifies C docblock coverage, module coverage, `mkdocs.yml` nav completeness, and Markdown links.
2. Standalone CLI (`python docs/scripts/gen_ref_pages.py --check`) or imported by `tests/test_docs.py`:
   - Uses ONLY Python standard-library modules (zero third-party doc dependencies required).
   - Ensures `sscm` is importable (compiling a cached temporary `_sscm` extension in the OS temp
     directory when running in an unbuilt source checkout, leaving zero artifacts in the workspace).
   - Verifies 100% Python `::: <qualname>` resolution and 100% `__all__` coverage across
     `sscm`, `sscm.io`, `sscm.linalg`, and `sscm.cuda`, plus C header coverage, C11 module coverage,
     `mkdocs.yml` nav coverage, and relative Markdown link + heading anchor integrity.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from typing import Any, NamedTuple

SCRIPT_PATH = Path(__file__).resolve()
DOCS_DIR = SCRIPT_PATH.parent.parent
REPO_ROOT = DOCS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
CORE_DIR = SRC_DIR / "sscm" / "_core"
C_API_HEADER = CORE_DIR / "c_api.h"
SPEC_FORMAT_PATH = REPO_ROOT / "spec" / "FORMAT.md"
MKDOCS_YML_PATH = REPO_ROOT / "mkdocs.yml"
README_PATH = REPO_ROOT / "README.md"

C_API_MARKER = "<!-- AUTO_C_API_REFERENCE -->"
CORE_MODULES_MARKER = "<!-- AUTO_CORE_MODULES_REFERENCE -->"

VIRTUAL_NAV_FILES = frozenset({"spec/format.md", "api/c/c_api.md", "api/c/core_modules.md"})

CORE_LAYER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Portability, Bit I/O, Hashing & Arena Thread Pool",
        ("port.h", "bitio.h", "xxhash64.h", "pool.h"),
    ),
    (
        "Binary Format Structures, Succinct Metadata Codecs & Validator",
        ("format.h", "aux_codec.h", "svec.h", "validate.c"),
    ),
    (
        "Tile Grid Encoder & Multi-ISA Bitstream Decoder",
        ("encode.c", "decode.h"),
    ),
    (
        "Cross-ISA Vector Math & Two-Layer Pipeline Evaluator",
        ("vmath.h", "val_eval.h"),
    ),
    (
        "Parallel Reductions, SpMM/rSpMM/SpGEMM, Conversions & Cursors",
        (
            "ops_impl.h",
            "ops_reduce.h",
            "ops_spmm.h",
            "ops_spmm_tmpl.h",
            "ops_convert.h",
            "ops_row_tiles.h",
            "ops_cursor.h",
        ),
    ),
    (
        "Public C ABI, Python Stable-ABI Bindings & Multi-ISA Unity Units",
        ("c_api.h", "module.c", "sscm_portable.c", "sscm_avx2.c", "sscm_avx512.c", "sscm_sve.c"),
    ),
)

FEATURED_CORE_STRUCTS: tuple[tuple[str, str, str], ...] = (
    ("format.h", "sscm_layout", "Tile Grid geometry, column cuts, header bit-widths, and column permutations."),
    ("format.h", "sscm_store", "Zero-copy validated handle over framed `SSCMDAT\\x01` and `SSCMAUX\\x01` streams."),
    ("format.h", "sscm_view", "Layer-1 zero-preserving transform tape, row/col indexers, and post-axis scales."),
    ("decode.h", "sscm_rec", "Parsed Zone-0 horizontal grid-row tile directory header (`tile_mask`, tags, bit spans)."),
    ("decode.h", "sscm_vh", "Parsed Zone-1 tile value-block header (`all_ones`, `k` bit-planes, dual-mode overflow)."),
    ("ops_cursor.h", "sscm_row_cursor", "Thread-local row-decoding cursor backing `sscm_c_api_v1` (`c_api.h`)."),
    ("format.h", "sscm_svec", "Zero-copy descriptor for `SSCMSV01` multi-level SWAR-popcount DAC row vectors."),
    ("format.h", "sscm_lfor64", "Section 0 `LFOR-64` linear frame-of-reference `grid_row_byte_off` directory."),
    ("format.h", "sscm_pfor64", "Sections 1/2/3/5 `PFOR-64` patched frame-of-reference metadata codec."),
    ("format.h", "sscm_scratch", "64-byte-aligned per-worker tile decode workspace carved from `sscm_arena`."),
)


# ===========================================================================
# 1. Temp-Dir C Extension Bootstrapper (Zero Workspace Artifacts, No rm/unlink)
# ===========================================================================


class _TempPortableExtensionFinder(importlib.abc.MetaPathFinder):
    """Redirect `sscm._sscm` imports to a temporary compiled shared library outside the repo."""

    def __init__(self, so_path: Path) -> None:
        self.so_path = so_path

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        _ = path, target
        if fullname == "sscm._sscm":
            return importlib.util.spec_from_file_location(fullname, str(self.so_path))
        return None


def _compile_temp_portable_so() -> Path:
    """Compile `src/sscm/_core/sscm_portable.c` into `/tmp/_test_docs_sscm_*/` if not cached."""
    h = hashlib.sha256()
    h.update(sys.version.encode("utf-8"))
    for p in sorted(CORE_DIR.iterdir()):
        if p.is_file() and p.suffix in {".h", ".c"}:
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    digest = h.hexdigest()[:16]

    uid = getattr(os, "getuid", lambda: 0)()
    out_dir = Path(tempfile.gettempdir()) / f"_test_docs_sscm_{uid}"
    out_dir.mkdir(parents=True, exist_ok=True)

    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    if sys.platform == "win32":
        ext_sfx = ".pyd"
    elif not free_threaded:
        ext_sfx = ".abi3.so"
    else:
        ext_sfx = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    so_path = out_dir / f"_sscm_{digest}{ext_sfx}"
    if so_path.is_file():
        return so_path

    py_inc = sysconfig.get_path("include")
    if not py_inc:
        raise RuntimeError("sysconfig.get_path('include') returned no Python include directory")

    src_c = CORE_DIR / "sscm_portable.c"
    tmp_so = out_dir / f"_sscm_{digest}.pid{os.getpid()}{ext_sfx}"

    if sys.platform == "win32":
        cl = shutil.which("cl")
        if not cl:
            raise RuntimeError("MSVC cl.exe not found to compile temporary sscm._sscm extension")
        py_lib_dir = Path(sys.base_prefix) / "libs"
        cmd = [
            cl,
            "/nologo",
            "/O2",
            "/std:c17",
            "/fp:precise",
            "/LD",
            *([] if free_threaded else ["/DPy_LIMITED_API=0x030B0000"]),
            f"/I{py_inc}",
            f"/I{CORE_DIR}",
            str(src_c),
            "/link",
            f"/LIBPATH:{py_lib_dir}",
            f"/OUT:{tmp_so}",
        ]
    else:
        cc_raw = os.environ.get("SSCM_CC") or os.environ.get("CC") or sysconfig.get_config_var("CC") or ""
        cc_parts = shlex.split(cc_raw) if cc_raw else []
        if not cc_parts or shutil.which(cc_parts[0]) is None:
            for cand in ("clang", "gcc", "cc"):
                if shutil.which(cand):
                    cc_parts = [cand]
                    break
            else:
                raise RuntimeError("No C compiler (clang/gcc/cc) found to compile temporary sscm._sscm")

        link_flags = ["-shared", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        abi_flags = [] if free_threaded else ["-DPy_LIMITED_API=0x030B0000"]
        cmd = [
            *cc_parts,
            "-O2",
            "-std=gnu11",
            "-pthread",
            "-fvisibility=hidden",
            "-ffp-contract=off",
            *abi_flags,
            f"-I{py_inc}",
            f"-I{CORE_DIR}",
            *link_flags,
            str(src_c),
            "-o",
            str(tmp_so),
            "-lm",
        ]

    subprocess.run(cmd, check=True)
    os.replace(tmp_so, so_path)
    return so_path


def ensure_sscm_importable() -> Any:
    """Import `sscm` (and submodules `io`, `linalg`, `cuda`), compiling a `/tmp` fallback `.so` if needed."""
    try:
        sscm = importlib.import_module("sscm")
    except ImportError:
        for mod_name in [k for k in sys.modules if k == "sscm" or k.startswith("sscm.")]:
            del sys.modules[mod_name]
        src_str = str(SRC_DIR)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
        try:
            sscm = importlib.import_module("sscm")
        except ImportError:
            for mod_name in [k for k in sys.modules if k == "sscm" or k.startswith("sscm.")]:
                del sys.modules[mod_name]
            so_path = _compile_temp_portable_so()
            if not any(isinstance(f, _TempPortableExtensionFinder) for f in sys.meta_path):
                sys.meta_path.insert(0, _TempPortableExtensionFinder(so_path))
            sscm = importlib.import_module("sscm")

    importlib.import_module("sscm.io")
    importlib.import_module("sscm.linalg")
    importlib.import_module("sscm.cuda")
    return sscm


# ===========================================================================
# 2. C ABI Header (`src/sscm/_core/c_api.h`) Docblock Parser & Renderer
# ===========================================================================


class CApiMacro(NamedTuple):
    name: str
    value: str
    declaration: str
    doc: str


class CApiTypedef(NamedTuple):
    name: str
    declaration: str
    doc: str


class CApiMember(NamedTuple):
    name: str
    declaration: str
    doc: str


class CApiHeaderModel(NamedTuple):
    file_doc: str
    macros: tuple[CApiMacro, ...]
    typedefs: tuple[CApiTypedef, ...]
    struct_name: str
    struct_doc: str
    struct_synopsis: str
    members: tuple[CApiMember, ...]


def _clean_docblock(raw_comment: str) -> str:
    """Strip `/**` ... `*/` delimiters and leading ` * ` prefixes."""
    inner = raw_comment.strip()
    if inner.startswith("/**"):
        inner = inner[3:]
    elif inner.startswith("/*"):
        inner = inner[2:]
    if inner.endswith("*/"):
        inner = inner[:-2]
    lines = []
    for line in inner.splitlines():
        s = line.strip()
        if s.startswith("*"):
            s = s[1:]
            if s.startswith(" "):
                s = s[1:]
        lines.append(s.rstrip())
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _format_doxygen_tags_to_md(doc: str) -> str:
    """Convert `@file`, `@brief`, and `@param` lines in a cleaned docblock to clean Markdown."""
    out: list[str] = []
    in_params = False
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("@file "):
            continue
        if stripped.startswith("@brief "):
            out.append(stripped[len("@brief ") :].strip())
            continue
        m_param = re.match(r"^@param\s+([A-Za-z_]\w*)\s+(.*)$", stripped)
        if m_param:
            if not in_params:
                if out and out[-1] != "":
                    out.append("")
                out.append("**Parameters:**")
                out.append("")
                in_params = True
            out.append(f"- `{m_param.group(1)}`: {m_param.group(2).strip()}")
            continue
        if in_params and stripped and not stripped.startswith("@") and line.startswith("  "):
            out[-1] = f"{out[-1]} {stripped}"
            continue
        in_params = False
        out.append(line)
    return "\n".join(out).strip()


def _extract_c_member_name(decl: str) -> str:
    clean = re.sub(r"/\*.*?\*/", "", decl, flags=re.DOTALL).strip()
    m_fn = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\(", clean)
    if m_fn:
        return m_fn.group(1)
    m_fld = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*;$", clean)
    if m_fld:
        return m_fld.group(1)
    raise ValueError(f"Unable to extract C struct member name from declaration: {decl!r}")


def _extract_c_typedef_name(decl: str) -> str:
    clean = re.sub(r"/\*.*?\*/", "", decl, flags=re.DOTALL).strip()
    m_fn = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\(", clean)
    if m_fn:
        return m_fn.group(1)
    m_td = re.search(r"([A-Za-z_]\w*)\s*;$", clean)
    if m_td:
        return m_td.group(1)
    raise ValueError(f"Unable to extract C typedef name from declaration: {decl!r}")


def _parse_struct_members(struct_body: str) -> list[CApiMember]:
    members: list[CApiMember] = []
    pos = 0
    n = len(struct_body)
    pending_doc = ""

    while pos < n:
        while pos < n and struct_body[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if struct_body.startswith("/**", pos):
            end_c = struct_body.find("*/", pos + 3)
            if end_c < 0:
                raise ValueError("Unterminated /** docblock in sscm_c_api_v1")
            pending_doc = _clean_docblock(struct_body[pos : end_c + 2])
            pos = end_c + 2
            continue
        if struct_body.startswith("/*", pos):
            end_c = struct_body.find("*/", pos + 2)
            if end_c < 0:
                raise ValueError("Unterminated /* comment in sscm_c_api_v1")
            pos = end_c + 2
            continue

        # Scan member declaration through its terminating ';' (ignoring ';' inside comments)
        start_decl = pos
        while pos < n and struct_body[pos] != ";":
            if struct_body.startswith("/*", pos):
                end_c = struct_body.find("*/", pos + 2)
                pos = n if end_c < 0 else end_c + 2
            else:
                pos += 1
        if pos >= n:
            break
        pos += 1  # include ';'
        # Also include same-line trailing /* ... */ comment if present
        line_tail_pos = pos
        while line_tail_pos < n and struct_body[line_tail_pos] in (" ", "\t"):
            line_tail_pos += 1
        if struct_body.startswith("/*", line_tail_pos):
            end_c = struct_body.find("*/", line_tail_pos + 2)
            if end_c >= 0:
                pos = end_c + 2

        raw_decl = textwrap_dedent(struct_body[start_decl:pos]).strip()
        name = _extract_c_member_name(raw_decl)
        members.append(CApiMember(name=name, declaration=raw_decl, doc=pending_doc))
        pending_doc = ""

    return members


def textwrap_dedent(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= 1:
        return text.strip()
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines[1:] if ln.strip()]
    min_indent = min(indents) if indents else 0
    out = [lines[0].strip()]
    for ln in lines[1:]:
        out.append(ln[min_indent:] if len(ln) >= min_indent else ln.lstrip())
    return "\n".join(out)


def parse_c_api_header(header_path: Path = C_API_HEADER) -> CApiHeaderModel:
    """Parse `src/sscm/_core/c_api.h` into macros, typedefs, and `sscm_c_api_v1` members + docblocks."""
    src = header_path.read_text(encoding="utf-8")
    # Strip `#ifndef Py_PYTHON_H ... #endif` forward-declaration guard
    src = re.sub(r"#ifndef\s+Py_PYTHON_H\b.*?#endif\b", "", src, flags=re.DOTALL)

    file_doc = ""
    pos = 0
    n = len(src)
    while pos < n and src[pos].isspace():
        pos += 1
    if src.startswith("/**", pos):
        end_c = src.find("*/", pos + 3)
        if end_c < 0:
            raise ValueError("Unterminated file-level /** docblock in c_api.h")
        cand = _clean_docblock(src[pos : end_c + 2])
        if "@file" in cand:
            file_doc = cand
            pos = end_c + 2

    macros: list[CApiMacro] = []
    typedefs: list[CApiTypedef] = []
    struct_name = ""
    struct_doc = ""
    struct_synopsis = ""
    members: list[CApiMember] = []
    pending_doc = ""

    while pos < n:
        while pos < n and src[pos].isspace():
            pos += 1
        if pos >= n:
            break

        if src.startswith("/**", pos):
            end_c = src.find("*/", pos + 3)
            if end_c < 0:
                raise ValueError("Unterminated /** docblock in c_api.h")
            pending_doc = _clean_docblock(src[pos : end_c + 2])
            pos = end_c + 2
            continue

        if src.startswith("/*", pos):
            end_c = src.find("*/", pos + 2)
            if end_c < 0:
                raise ValueError("Unterminated /* comment in c_api.h")
            pos = end_c + 2
            continue

        if src[pos] == "#":
            nl = src.find("\n", pos)
            line = src[pos:] if nl < 0 else src[pos:nl]
            pos = n if nl < 0 else nl + 1
            s_line = line.strip()
            if (
                s_line.startswith("#ifndef SSCM_C_API_H")
                or s_line.startswith("#define SSCM_C_API_H")
                or s_line.startswith("#endif")
                or s_line.startswith("#include")
            ):
                continue
            m_def = re.match(r"^#define\s+([A-Za-z_]\w*)\s+(.+)$", s_line)
            if m_def:
                macros.append(
                    CApiMacro(
                        name=m_def.group(1),
                        value=m_def.group(2).strip(),
                        declaration=s_line,
                        doc=pending_doc,
                    )
                )
                pending_doc = ""
            continue

        if src.startswith("typedef", pos):
            # Check if `typedef struct {`
            m_st = re.match(r"^typedef\s+struct\s*\{", src[pos:])
            if m_st:
                brace_open = src.find("{", pos)
                depth = 1
                cur = brace_open + 1
                while cur < n and depth > 0:
                    if src.startswith("/*", cur):
                        end_c = src.find("*/", cur + 2)
                        cur = n if end_c < 0 else end_c + 2
                        continue
                    if src[cur] == "{":
                        depth += 1
                    elif src[cur] == "}":
                        depth -= 1
                    cur += 1
                brace_close = cur - 1
                semi = src.find(";", cur)
                if semi < 0:
                    raise ValueError("Missing ';' after typedef struct in c_api.h")
                st_name = src[cur:semi].strip()
                body = src[brace_open + 1 : brace_close]
                parsed_members = _parse_struct_members(body)
                synopsis_lines = ["typedef struct {"]
                for mem in parsed_members:
                    indented = "\n".join("    " + ln for ln in mem.declaration.splitlines())
                    synopsis_lines.append(indented)
                synopsis_lines.append(f"}} {st_name};")

                struct_name = st_name
                struct_doc = pending_doc
                struct_synopsis = "\n".join(synopsis_lines)
                members = parsed_members
                typedefs.append(CApiTypedef(name=st_name, declaration=struct_synopsis, doc=pending_doc))
                pending_doc = ""
                pos = semi + 1
                continue

            semi = src.find(";", pos)
            if semi < 0:
                raise ValueError("Missing ';' in typedef in c_api.h")
            raw_td = src[pos : semi + 1].strip()
            td_name = _extract_c_typedef_name(raw_td)
            typedefs.append(CApiTypedef(name=td_name, declaration=raw_td, doc=pending_doc))
            pending_doc = ""
            pos = semi + 1
            continue

        # Advance past any other line
        nl = src.find("\n", pos)
        pos = n if nl < 0 else nl + 1

    return CApiHeaderModel(
        file_doc=file_doc,
        macros=tuple(macros),
        typedefs=tuple(typedefs),
        struct_name=struct_name,
        struct_doc=struct_doc,
        struct_synopsis=struct_synopsis,
        members=tuple(members),
    )


def render_c_api_reference_markdown(model: CApiHeaderModel) -> str:
    """Render auto-extracted `src/sscm/_core/c_api.h` declarations and docblocks as Markdown."""
    lines: list[str] = [
        "## Auto-Extracted `c_api.h` Reference",
        "",
    ]
    if model.file_doc:
        lines.append(_format_doxygen_tags_to_md(model.file_doc))
        lines.append("")

    lines.extend(["### Constants & Versioning Macros", ""])
    for mac in model.macros:
        lines.extend(
            [
                f"#### `{mac.name}`",
                "",
                "```c",
                mac.declaration,
                "```",
                "",
                _format_doxygen_tags_to_md(mac.doc),
                "",
            ]
        )

    lines.extend(["### Opaque Handles & Callback Typedefs", ""])
    for td in model.typedefs:
        if td.name == model.struct_name:
            continue
        lines.extend(
            [
                f"#### `{td.name}`",
                "",
                "```c",
                td.declaration,
                "```",
                "",
                _format_doxygen_tags_to_md(td.doc),
                "",
            ]
        )

    if model.struct_name:
        lines.extend(
            [
                f"### Dispatch Table `{model.struct_name}`",
                "",
                _format_doxygen_tags_to_md(model.struct_doc),
                "",
                "```c",
                model.struct_synopsis,
                "```",
                "",
                f"#### `{model.struct_name}` Members",
                "",
            ]
        )
        for mem in model.members:
            lines.extend(
                [
                    f"##### `{model.struct_name}.{mem.name}`",
                    "",
                    "```c",
                    mem.declaration,
                    "```",
                    "",
                    _format_doxygen_tags_to_md(mem.doc),
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"


def render_c_api_page() -> str:
    template = (DOCS_DIR / "api" / "c" / "c_api.md").read_text(encoding="utf-8")
    if C_API_MARKER not in template:
        raise RuntimeError(f"Missing {C_API_MARKER!r} placeholder in docs/api/c/c_api.md")
    ref_md = render_c_api_reference_markdown(parse_c_api_header())
    return template.replace(C_API_MARKER, ref_md.strip())


# ===========================================================================
# 3. Headless C11 Core (`src/sscm/_core/*.{h,c}`) Parser & Renderer
# ===========================================================================


class CoreModuleInfo(NamedTuple):
    filename: str
    summary: str
    includes: tuple[str, ...]
    structs: tuple[str, ...]
    entrypoints: tuple[str, ...]
    lines: int


def _strip_cprover_blocks(code: str) -> str:
    """Elide `#ifdef __CPROVER__ ... #endif` formal-model branches from displayed C structs."""
    out: list[str] = []
    skip_depth = 0
    nested_if = 0
    for line in code.splitlines():
        s = line.strip()
        if skip_depth == 0:
            if re.match(r"^#if(?:def)?\s+.*__CPROVER__", s):
                skip_depth = 1
                nested_if = 0
                continue
            out.append(line)
        else:
            if s.startswith("#if"):
                nested_if += 1
            elif s.startswith("#else") and nested_if == 0:
                skip_depth = 0
                # Keep `#else` branch until matching `#endif`? Wait: for structs, `__CPROVER__` has no `#else`.
            elif s.startswith("#endif"):
                if nested_if > 0:
                    nested_if -= 1
                else:
                    skip_depth = 0
    return "\n".join(out)


def _extract_leading_file_summary(src: str, filename: str) -> str:
    s = src.lstrip()
    if not s.startswith("/*"):
        return ""
    end_c = s.find("*/")
    if end_c < 0:
        return ""
    cleaned = _clean_docblock(s[: end_c + 2])
    cleaned = _format_doxygen_tags_to_md(cleaned)
    first_para: list[str] = []
    for line in cleaned.splitlines():
        if not line.strip():
            if first_para:
                break
            continue
        first_para.append(line.strip())
    summary = " ".join(first_para)
    prefix = f"{filename}:"
    if summary.startswith(prefix):
        summary = summary[len(prefix) :].strip()
    return summary


def _extract_named_struct_definition(src: str, struct_name: str) -> str:
    """Extract `typedef struct ... { ... } <struct_name>;` or `struct <struct_name> { ... };`."""
    # Case 1: `struct <struct_name> {`
    m_named = re.search(rf"\b(?:typedef\s+)?struct\s+{re.escape(struct_name)}\s*\{{", src)
    if m_named:
        start = m_named.start()
        brace_open = src.find("{", m_named.start())
        depth = 1
        cur = brace_open + 1
        n = len(src)
        while cur < n and depth > 0:
            if src.startswith("/*", cur):
                end_c = src.find("*/", cur + 2)
                cur = n if end_c < 0 else end_c + 2
                continue
            if src[cur] == "{":
                depth += 1
            elif src[cur] == "}":
                depth -= 1
            cur += 1
        semi = src.find(";", cur)
        if semi >= 0:
            return _strip_cprover_blocks(src[start : semi + 1].strip())

    # Case 2: `typedef struct { ... } <struct_name>;`
    for m_anon in re.finditer(r"\btypedef\s+struct(?:\s+[A-Za-z_]\w*)?\s*\{", src):
        start = m_anon.start()
        brace_open = src.find("{", start)
        depth = 1
        cur = brace_open + 1
        n = len(src)
        while cur < n and depth > 0:
            if src.startswith("/*", cur):
                end_c = src.find("*/", cur + 2)
                cur = n if end_c < 0 else end_c + 2
                continue
            if src[cur] == "{":
                depth += 1
            elif src[cur] == "}":
                depth -= 1
            cur += 1
        semi = src.find(";", cur)
        if semi >= 0 and src[cur:semi].strip() == struct_name:
            return _strip_cprover_blocks(src[start : semi + 1].strip())

    raise ValueError(f"Struct {struct_name!r} not found")


def _extract_module_structs(src: str) -> tuple[str, ...]:
    found: list[str] = []
    # Match `struct <name> {`
    for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", src):
        nm = m.group(1)
        if not nm.startswith("_") and "cbmc" not in nm.lower() and nm not in found:
            found.append(nm)
    # Match `} <name>;` closing typedef structs
    pos = 0
    n = len(src)
    while True:
        m = re.search(r"\btypedef\s+struct(?:\s+[A-Za-z_]\w*)?\s*\{", src[pos:])
        if not m:
            break
        brace_open = src.find("{", pos + m.start())
        depth = 1
        cur = brace_open + 1
        while cur < n and depth > 0:
            if src.startswith("/*", cur):
                end_c = src.find("*/", cur + 2)
                cur = n if end_c < 0 else end_c + 2
                continue
            if src[cur] == "{":
                depth += 1
            elif src[cur] == "}":
                depth -= 1
            cur += 1
        semi = src.find(";", cur)
        if semi < 0:
            break
        nm = src[cur:semi].strip()
        if re.fullmatch(r"[A-Za-z_]\w*", nm) and "cbmc" not in nm.lower() and nm not in found:
            found.append(nm)
        pos = semi + 1
    return tuple(found)


def _extract_module_entrypoints(src: str) -> tuple[str, ...]:
    clean = _strip_cprover_blocks(src)
    pattern = re.compile(
        r"^(?:EXPORT\s+PyMODINIT_FUNC|SSCM_API|SSCM_UNUSED\s+static(?:\s+inline)?|"
        r"SSCM_INLINE|SSCM_NOINLINE|VMATH_INLINE|static\s+inline|static)\s+"
        r"[A-Za-z0-9_*\s]+?\b"
        r"(sscm_[A-Za-z0-9_]+|vmath_[A-Za-z0-9_]+|PyInit__sscm[A-Za-z0-9_]*|cpu_[A-Za-z0-9_]+|popcount64|ctz64|clz64)"
        r"\s*\(",
        re.MULTILINE,
    )
    seen: list[str] = []
    for m in pattern.finditer(clean):
        fn = m.group(1)
        low = fn.lower()
        if "cbmc" in low or low.endswith(("_item", "_worker", "_cold")):
            continue
        if fn not in seen:
            seen.append(fn)
    # Also capture template-macro entrypoints like `SSCM_SFX(sscm_matmul_fast_tile)` / `SSCM_TR_SFX(...)`
    for m_sfx in re.finditer(r"SSCM_(?:TR_)?SFX\((sscm_[A-Za-z0-9_]+)\)", clean):
        fn = m_sfx.group(1)
        if fn not in seen:
            seen.append(fn)
    if "SSCM_INIT_FN(" in clean and not seen:
        m_init = re.search(r"#define\s+SSCM_INIT_FN\s+([A-Za-z0-9_]+)", clean)
        if m_init:
            seen.append(m_init.group(1))
    return tuple(seen[:8])


def parse_core_modules(core_dir: Path = CORE_DIR) -> dict[str, CoreModuleInfo]:
    """Parse all `.h` and `.c` files in `src/sscm/_core/`."""
    modules: dict[str, CoreModuleInfo] = {}
    for p in sorted(core_dir.iterdir()):
        if not (p.is_file() and p.suffix in {".h", ".c"}):
            continue
        src = p.read_text(encoding="utf-8")
        summary = _extract_leading_file_summary(src, p.name)
        includes = tuple(dict.fromkeys(re.findall(r'^#include\s+"([^"]+)"', src, flags=re.MULTILINE)))
        structs = _extract_module_structs(src)
        entrypoints = _extract_module_entrypoints(src)
        modules[p.name] = CoreModuleInfo(
            filename=p.name,
            summary=summary,
            includes=includes,
            structs=structs,
            entrypoints=entrypoints,
            lines=len(src.splitlines()),
        )
    return modules


def render_core_modules_reference_markdown(
    modules: dict[str, CoreModuleInfo] | None = None,
    core_dir: Path = CORE_DIR,
) -> str:
    """Render the auto-extracted C11 module hierarchy and core struct definitions."""
    if modules is None:
        modules = parse_core_modules(core_dir)

    lines: list[str] = [
        f"## Auto-Extracted C11 Module Hierarchy (`{len(modules)}` files)",
        "",
    ]

    assigned: set[str] = set()
    groups = list(CORE_LAYER_GROUPS)
    known = {fn for _, fns in groups for fn in fns}
    unassigned = tuple(sorted(fn for fn in modules if fn not in known))
    if unassigned:
        groups.append(("Additional Core Modules", unassigned))

    for group_title, filenames in groups:
        present = [fn for fn in filenames if fn in modules]
        if not present:
            continue
        lines.extend(
            [
                f"### {group_title}",
                "",
                "| File | Role & Architectural Summary | Key Structs / Primary Entrypoints |",
                "|---|---|---|",
            ]
        )
        for fn in present:
            assigned.add(fn)
            info = modules[fn]
            inc_note = (
                f" *(includes: {', '.join(f'`{inc}`' for inc in info.includes)})*" if info.includes else ""
            )
            sym_tokens = [*(f"`{st}`" for st in info.structs[:4]), *(f"`{ep}()`" for ep in info.entrypoints[:4])]
            syms_cell = ", ".join(sym_tokens) if sym_tokens else "*(macro / header declarations)*"
            summary_cell = info.summary.replace("|", "\\|") + inc_note
            lines.append(f"| `{info.filename}` (`{info.lines}` LOC) | {summary_cell} | {syms_cell} |")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Core C11 Data Structures",
            "",
            "Extracted directly from `src/sscm/_core/` (with `__CPROVER__` formal-verification fields elided):",
            "",
        ]
    )

    for header_name, struct_name, desc in FEATURED_CORE_STRUCTS:
        raw_src = (core_dir / header_name).read_text(encoding="utf-8")
        c_def = _extract_named_struct_definition(raw_src, struct_name)
        alias_note = ""
        if struct_name == "sscm_rec":
            alias_note = " *(Zone-0 tile directory header; paired with `sscm_vh` tile value header below)*"
        lines.extend(
            [
                f"### `{struct_name}`",
                "",
                f"*Defined in `src/sscm/_core/{header_name}`* — {desc}{alias_note}",
                "",
                "```c",
                c_def,
                "```",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def render_core_modules_page() -> str:
    template = (DOCS_DIR / "api" / "c" / "core_modules.md").read_text(encoding="utf-8")
    if CORE_MODULES_MARKER not in template:
        raise RuntimeError(f"Missing {CORE_MODULES_MARKER!r} placeholder in docs/api/c/core_modules.md")
    ref_md = render_core_modules_reference_markdown()
    return template.replace(CORE_MODULES_MARKER, ref_md.strip())


def render_spec_format_page() -> str:
    return SPEC_FORMAT_PATH.read_text(encoding="utf-8")


# ===========================================================================
# 4. Python Directive Scanner, `mkdocs.yml` Nav Parser & Markdown Link Checker
# ===========================================================================


def extract_python_directives(py_docs_dir: Path | None = None) -> list[tuple[Path, int, str]]:
    """Return `(md_path, lineno, qualname)` for every `::: <qualname>` outside fenced code blocks."""
    target_dir = (DOCS_DIR / "api" / "python") if py_docs_dir is None else py_docs_dir
    found: list[tuple[Path, int, str]] = []
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    dir_re = re.compile(r"^:::\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$")

    for md_path in sorted(target_dir.glob("*.md")):
        in_fence = False
        fence_char = ""
        fence_len = 0
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            m_f = fence_re.match(line)
            if m_f:
                tok = m_f.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = tok[0]
                    fence_len = len(tok)
                elif tok[0] == fence_char and len(tok) >= fence_len:
                    in_fence = False
                continue
            if in_fence:
                continue
            m_d = dir_re.match(line)
            if m_d:
                found.append((md_path, lineno, m_d.group(1)))
    return found


def expected_public_python_symbols(sscm_mod: Any) -> set[str]:
    """Return the exact union of qualified public symbols across `sscm`, `sscm.io`, `sscm.linalg`, and `sscm.cuda`."""
    expected: set[str] = set()
    for mod_qual in ("sscm", "sscm.io", "sscm.linalg", "sscm.cuda"):
        mod = importlib.import_module(mod_qual) if mod_qual != "sscm" else sscm_mod
        all_names = getattr(mod, "__all__", None)
        if not isinstance(all_names, (list, tuple)):
            raise RuntimeError(f"Module {mod_qual!r} is missing a list/tuple __all__")
        for sym in all_names:
            expected.add(f"{mod_qual}.{sym}")
    return expected


def resolve_python_qualname(qualname: str) -> Any:
    """Resolve `sscm.<...>` via `importlib` + `getattr`."""
    parts = qualname.split(".")
    if not parts or parts[0] != "sscm":
        raise ValueError(f"Directive {qualname!r} is outside the 'sscm' namespace")
    obj: Any = importlib.import_module("sscm")
    cur_prefix = "sscm"
    for part in parts[1:]:
        next_prefix = f"{cur_prefix}.{part}"
        try:
            obj = getattr(obj, part)
        except AttributeError:
            obj = importlib.import_module(next_prefix)
        cur_prefix = next_prefix
    return obj


def parse_mkdocs_nav_files(mkdocs_yml: Path = MKDOCS_YML_PATH) -> list[str]:
    """Extract all Markdown target paths under `nav:` in `mkdocs.yml` using only Python stdlib."""
    text = mkdocs_yml.read_text(encoding="utf-8")
    lines = text.splitlines()
    in_nav = False
    nav_files: list[str] = []

    for line in lines:
        raw = line.split("#", 1)[0].rstrip()
        if not raw.strip():
            continue
        if not in_nav:
            if re.match(r"^nav\s*:\s*$", raw):
                in_nav = True
            continue
        if not line[0].isspace():
            break
        m_md = re.search(r":\s*([A-Za-z0-9_./-]+\.md)\s*$", raw)
        if m_md:
            nav_files.append(m_md.group(1))
        else:
            m_bare = re.match(r"^\s*-\s*([A-Za-z0-9_./-]+\.md)\s*$", raw)
            if m_bare:
                nav_files.append(m_bare.group(1))

    return nav_files


def _slugify_heading(heading_text: str) -> str:
    """Match Python-Markdown `toc` default slugification."""
    val = re.sub(r"[^\w\s-]", "", heading_text.lower()).strip()
    return re.sub(r"[-\s]+", "-", val)


def _collect_page_anchors(markdown_text: str) -> set[str]:
    """Collect valid `#anchor` targets (Markdown headings + `mkdocstrings` `::: qualname` IDs)."""
    anchors: set[str] = set()
    slug_counts: dict[str, int] = {}
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    dir_re = re.compile(r"^:::\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$")

    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in markdown_text.splitlines():
        m_f = fence_re.match(line)
        if m_f:
            tok = m_f.group(1)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
            elif tok[0] == fence_char and len(tok) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue

        m_d = dir_re.match(line)
        if m_d:
            qual = m_d.group(1)
            anchors.add(qual)
            anchors.add(qual.split(".")[-1].lower())
            continue

        m_h = heading_re.match(line)
        if m_h:
            raw_title = re.sub(r"\s+#+\s*$", "", m_h.group(2))
            # Strip Markdown link syntax `[label](url)` -> `label`
            raw_title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw_title)
            base_slug = _slugify_heading(raw_title)
            if not base_slug:
                continue
            cnt = slug_counts.get(base_slug, 0)
            slug_counts[base_slug] = cnt + 1
            slug = base_slug if cnt == 0 else f"{base_slug}_{cnt}"
            anchors.add(slug)

    return anchors


def _iter_markdown_links(markdown_text: str) -> list[tuple[int, str]]:
    """Return `(lineno, target)` for Markdown links `[label](target)` outside code fences and inline code."""
    links: list[tuple[int, str]] = []
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    in_fence = False
    fence_char = ""
    fence_len = 0

    for lineno, line in enumerate(markdown_text.splitlines(), start=1):
        m_f = fence_re.match(line)
        if m_f:
            tok = m_f.group(1)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
            elif tok[0] == fence_char and len(tok) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        # Strip inline code spans (`...`)
        scrubbed = re.sub(r"`+[^`]*`+", "", line)
        for m_l in link_re.finditer(scrubbed):
            target = m_l.group(1).strip()
            if " " in target and not target.startswith("<"):
                target = target.split()[0]
            target = target.strip("<>")
            links.append((lineno, target))
    return links


def check_markdown_links() -> list[str]:
    """Verify every relative Markdown link and `#anchor` across `docs/**/*.md`, virtual pages, and `README.md`."""
    errors: list[str] = []

    virtual_contents: dict[str, str] = {
        "spec/format.md": render_spec_format_page(),
        "api/c/c_api.md": render_c_api_page(),
        "api/c/core_modules.md": render_core_modules_page(),
    }

    docs_pages: dict[str, str] = {}
    for md_file in sorted(DOCS_DIR.rglob("*.md")):
        rel = md_file.relative_to(DOCS_DIR).as_posix()
        docs_pages[rel] = virtual_contents.get(rel, md_file.read_text(encoding="utf-8"))
    for v_rel, v_txt in virtual_contents.items():
        docs_pages[v_rel] = v_txt

    anchors_cache: dict[str, set[str]] = {rel: _collect_page_anchors(txt) for rel, txt in docs_pages.items()}

    # 1. Check all links inside docs pages (virtual + static)
    for rel, content in sorted(docs_pages.items()):
        cur_dir = (DOCS_DIR / rel).parent
        for lineno, target in _iter_markdown_links(content):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, sep, frag = target.partition("#")
            if not path_part:
                target_rel = rel
            else:
                resolved = Path(os.path.normpath(cur_dir / path_part))
                try:
                    target_rel = resolved.relative_to(DOCS_DIR).as_posix()
                except ValueError:
                    if not resolved.exists():
                        errors.append(f"docs/{rel}:{lineno}: broken relative link {target!r}")
                    continue
                if target_rel not in docs_pages and not resolved.exists():
                    errors.append(f"docs/{rel}:{lineno}: broken docs link {target!r} (-> {target_rel!r})")
                    continue
            if sep and frag and target_rel in anchors_cache and frag not in anchors_cache[target_rel]:
                errors.append(
                    f"docs/{rel}:{lineno}: broken anchor '#{frag}' in {target!r} "
                    f"(target {target_rel!r} has anchors {sorted(anchors_cache[target_rel])[:8]}...)"
                )

    # 2. Check all relative links inside README.md
    readme_txt = README_PATH.read_text(encoding="utf-8")
    readme_anchors = _collect_page_anchors(readme_txt)
    for lineno, target in _iter_markdown_links(readme_txt):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path_part, sep, frag = target.partition("#")
        if not path_part:
            if sep and frag and frag not in readme_anchors:
                errors.append(f"README.md:{lineno}: broken anchor '#{frag}'")
            continue
        resolved = Path(os.path.normpath(REPO_ROOT / path_part))
        if not resolved.exists():
            errors.append(f"README.md:{lineno}: broken relative link {target!r} (-> {resolved})")
            continue
        if sep and frag and resolved.suffix.lower() == ".md":
            try:
                rel_in_docs = resolved.relative_to(DOCS_DIR).as_posix()
                tgt_anchors = anchors_cache.get(rel_in_docs) or _collect_page_anchors(
                    resolved.read_text(encoding="utf-8")
                )
            except ValueError:
                tgt_anchors = _collect_page_anchors(resolved.read_text(encoding="utf-8"))
            if frag not in tgt_anchors:
                errors.append(f"README.md:{lineno}: broken anchor '#{frag}' in {target!r}")

    return errors


# ===========================================================================
# 5. End-to-End Verification Suite (`--check` & MkDocs Pre-Flight)
# ===========================================================================


def verify_static_and_c_contracts() -> list[str]:
    """Run all stdlib-only checks that do not require importing `sscm` (`c_api.h`, `_core`, `nav`, links)."""
    errors: list[str] = []

    # 1. C ABI header (`src/sscm/_core/c_api.h`) coverage
    c_model = parse_c_api_header()
    if not c_model.file_doc:
        errors.append("src/sscm/_core/c_api.h: missing file-level /** ... */ docblock")
    if not c_model.macros:
        errors.append("src/sscm/_core/c_api.h: zero #define macros extracted")
    for mac in c_model.macros:
        if not mac.doc:
            errors.append(f"src/sscm/_core/c_api.h: macro {mac.name!r} is missing a /** ... */ docblock")
    if not c_model.typedefs:
        errors.append("src/sscm/_core/c_api.h: zero typedefs extracted")
    for td in c_model.typedefs:
        if not td.doc:
            errors.append(f"src/sscm/_core/c_api.h: typedef {td.name!r} is missing a /** ... */ docblock")
    if c_model.struct_name != "sscm_c_api_v1":
        errors.append(f"src/sscm/_core/c_api.h: expected sscm_c_api_v1 struct, got {c_model.struct_name!r}")
    if not c_model.members:
        errors.append("src/sscm/_core/c_api.h: zero members extracted from sscm_c_api_v1")
    for mem in c_model.members:
        if not mem.doc:
            errors.append(
                f"src/sscm/_core/c_api.h: sscm_c_api_v1.{mem.name} is missing a /** ... */ docblock"
            )

    # 2. Headless C11 core module (`src/sscm/_core/*.{h,c}`) coverage
    actual_core_files = {p.name for p in CORE_DIR.iterdir() if p.is_file() and p.suffix in {".h", ".c"}}
    parsed_modules = parse_core_modules()
    if set(parsed_modules.keys()) != actual_core_files:
        missing_c = sorted(actual_core_files - set(parsed_modules.keys()))
        errors.append(f"src/sscm/_core/: unindexed C/header files: {missing_c}")
    rendered_core_md = render_core_modules_page()
    for fn, info in sorted(parsed_modules.items()):
        if not info.summary:
            errors.append(f"src/sscm/_core/{fn}: missing leading /* ... */ module description comment")
        if f"`{fn}`" not in rendered_core_md:
            errors.append(f"api/c/core_modules.md: missing reference entry for src/sscm/_core/{fn}")
    for _, struct_name, _ in FEATURED_CORE_STRUCTS:
        if f"### `{struct_name}`" not in rendered_core_md:
            errors.append(f"api/c/core_modules.md: missing extracted struct section for {struct_name!r}")

    # 3. `mkdocs.yml` configuration & nav completeness
    mkdocs_txt = MKDOCS_YML_PATH.read_text(encoding="utf-8")
    if not re.search(r"^strict\s*:\s*true\b", mkdocs_txt, flags=re.MULTILINE):
        errors.append("mkdocs.yml: 'strict: true' must be enabled")
    if not re.search(r"name\s*:\s*material\b", mkdocs_txt):
        errors.append("mkdocs.yml: theme.name must be 'material'")

    nav_files = parse_mkdocs_nav_files()
    if not nav_files:
        errors.append("mkdocs.yml: failed to parse any .md files from nav")
    nav_set = set(nav_files)
    for nav_rel in nav_files:
        if nav_rel not in VIRTUAL_NAV_FILES and not (DOCS_DIR / nav_rel).is_file():
            errors.append(f"mkdocs.yml: nav target {nav_rel!r} does not exist in docs/ or virtual generator")

    static_md_files = {p.relative_to(DOCS_DIR).as_posix() for p in DOCS_DIR.rglob("*.md")}
    unlisted_md = sorted(static_md_files - nav_set)
    if unlisted_md:
        errors.append(f"docs/: Markdown files present in docs/ but omitted from mkdocs.yml nav: {unlisted_md}")

    # 4. Relative Markdown links and heading anchors across docs/**/*.md, virtual pages, and README.md
    errors.extend(check_markdown_links())
    return errors


def verify_python_api_coverage() -> list[str]:
    """Import `sscm` and verify 100% `::: <qualname>` resolution and 100% `__all__` parity."""
    errors: list[str] = []
    sscm_mod = ensure_sscm_importable()

    directives = extract_python_directives()
    if not directives:
        errors.append("docs/api/python/: zero '::: <qualname>' directives found")
        return errors

    seen: dict[str, tuple[Path, int]] = {}
    documented: set[str] = set()
    for md_path, lineno, qualname in directives:
        rel = md_path.relative_to(REPO_ROOT).as_posix()
        if qualname in seen:
            prev_p, prev_l = seen[qualname]
            prev_rel = prev_p.relative_to(REPO_ROOT).as_posix()
            errors.append(
                f"{rel}:{lineno}: duplicate directive '::: {qualname}' (already in {prev_rel}:{prev_l})"
            )
        else:
            seen[qualname] = (md_path, lineno)
        documented.add(qualname)
        try:
            resolve_python_qualname(qualname)
        except Exception as exc:
            errors.append(f"{rel}:{lineno}: directive '::: {qualname}' failed to resolve: {exc}")

    expected = expected_public_python_symbols(sscm_mod)
    missing = sorted(expected - documented)
    stale = sorted(documented - expected)
    if missing:
        errors.append(f"docs/api/python/*.md: missing public __all__ symbols: {missing}")
    if stale:
        errors.append(f"docs/api/python/*.md: non-__all__ or stale directives present: {stale}")

    return errors


def run_all_checks() -> dict[str, int]:
    """Run the complete Python + C + Nav + Markdown link verification suite, raising `RuntimeError` on failure."""
    errors = verify_static_and_c_contracts()
    errors.extend(verify_python_api_coverage())
    if errors:
        joined = "\n  - ".join(errors)
        raise RuntimeError(f"SSCM documentation verification failed ({len(errors)} error(s)):\n  - {joined}")

    c_model = parse_c_api_header()
    core_mods = parse_core_modules()
    directives = extract_python_directives()
    nav_files = parse_mkdocs_nav_files()
    return {
        "python_symbols": len(directives),
        "c_api_macros": len(c_model.macros),
        "c_api_typedefs": len(c_model.typedefs),
        "c_api_members": len(c_model.members),
        "core_files": len(core_mods),
        "nav_pages": len(nav_files),
    }


# ===========================================================================
# 6. `mkdocs-gen-files` Hook & CLI Entrypoint
# ===========================================================================


def generate_mkdocs_files() -> None:
    """Emit virtual pages during `mkdocs build` / `mkdocs serve` and run pre-flight checks."""
    import mkdocs_gen_files

    static_errors = verify_static_and_c_contracts()
    if static_errors:
        joined = "\n  - ".join(static_errors)
        raise RuntimeError(f"SSCM documentation pre-flight check failed:\n  - {joined}")

    with mkdocs_gen_files.open("spec/format.md", "w") as f_spec:
        f_spec.write(render_spec_format_page())
    mkdocs_gen_files.set_edit_path("spec/format.md", "../spec/FORMAT.md")

    with mkdocs_gen_files.open("api/c/c_api.md", "w") as f_capi:
        f_capi.write(render_c_api_page())
    mkdocs_gen_files.set_edit_path("api/c/c_api.md", "api/c/c_api.md")

    with mkdocs_gen_files.open("api/c/core_modules.md", "w") as f_core:
        f_core.write(render_core_modules_page())
    mkdocs_gen_files.set_edit_path("api/c/core_modules.md", "api/c/core_modules.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or inspect SSCM unified Python + C documentation.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify 100%% Python/C symbol coverage, docblocks, mkdocs nav, and Markdown links.",
    )
    parser.add_argument(
        "--dump-c-api",
        action="store_true",
        help="Print rendered api/c/c_api.md to stdout.",
    )
    parser.add_argument(
        "--dump-core-modules",
        action="store_true",
        help="Print rendered api/c/core_modules.md to stdout.",
    )
    args = parser.parse_args(argv)

    if args.dump_c_api:
        sys.stdout.write(render_c_api_page())
        return 0
    if args.dump_core_modules:
        sys.stdout.write(render_core_modules_page())
        return 0

    if not args.check:
        parser.print_help()
        return 1

    stats = run_all_checks()
    print(
        "OK: SSCM unified docs verified "
        f"(python_symbols={stats['python_symbols']}, "
        f"c_api_typedefs={stats['c_api_typedefs']}, "
        f"c_api_members={stats['c_api_members']}, "
        f"core_files={stats['core_files']}, "
        f"nav_pages={stats['nav_pages']})."
    )
    return 0


if __name__ == "<run_path>":
    generate_mkdocs_files()
elif __name__ == "__main__":
    raise SystemExit(main())
