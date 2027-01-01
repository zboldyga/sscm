# Versioning & Release Process

Internal checklist for versioning, building, publishing to PyPI, and archiving releases on Zenodo.

---

## 1. Three Decoupled Version Numbers

Do not conflate package releases with binary format or C ABI versions:

| Version | Current | Where Defined | When to Increment |
|---|---|---|---|
| **Python package (`sscm`)** | `0.1.0` | `pyproject.toml` (`version`), `src/sscm/__init__.py` (`__version__`), `tests/test_docs.py` | Every PyPI / GitHub release (`0.1.x` bug fixes, `0.x.0` features, `1.0.0` stable API). |
| **Binary wire format** | `1.0` | `src/sscm/_core/format.h` (`SSCM_VERSION_MAJOR`/`MINOR`), `spec/FORMAT.md`, `src/sscm/io.py` (`ENCODING_VERSION = "1.0.0"`) | **Only** when the on-disk `SSCMDAT\x01` / `SSCMAUX\x01` layout changes (`MINOR` for backward-compatible additions; `MAJOR` for breaking wire changes). |
| **Downstream C ABI** | `1` | `src/sscm/_core/c_api.h` (`SSCM_C_API_VERSION`) | **Only** if `sscm_c_api_v1` struct layout changes incompatibly. |

> **Caution:** Do **not** global-replace `"0.1.0"` across `src/sscm/_unified_io.py` or `tests/test_ingest_stream.py`—those `"0.1.0"` strings refer to AnnData's container `encoding-version` specification, not `sscm`'s package version.

---

## 2. Pre-Release Checklist

1. **Sync companion package dependency pins** (before first `0.1.0` public release or major bumps):
   - Ensure `sscm-scverse`, `sscm-methods`, and `sscm-torch` specify compatible `sscm>=0.1.0` bounds in their `pyproject.toml` files (and remove any `Private :: Do Not Upload` classifier if publishing to PyPI).
2. **Bump package version** (when releasing a new version `<X.Y.Z>`):
   - `pyproject.toml` → `version = "<X.Y.Z>"`
   - `src/sscm/__init__.py` → `__version__ = "<X.Y.Z>"`
   - `tests/test_docs.py` → version assertion in `test_documented_dtype_promotion_and_disk_io_examples`
3. **Run local verification gates:**
   ```bash
   python docs/scripts/gen_ref_pages.py --check
   pytest -q tests
   ```
4. **Confirm CI is green on `main`** (`.github/workflows/ci.yml` across Linux x86_64/ARM64, macOS ARM64, Windows MSVC/clang-cl, MPFR/float32 audit, and CBMC gates; `.github/workflows/docs.yml`).

---

## 3. One-Time Zenodo DOI + GitHub Setup (`sscm`)

Zenodo's GitHub webhook only detects **public** repositories, so complete steps 1–3 **before** publishing the `v0.1.0` GitHub Release:

1. **Make `zboldyga/sscm` public on GitHub:** `Settings → General → Danger Zone → Change repository visibility → Make public`.
2. **Connect Zenodo to GitHub:** Sign in at [zenodo.org](https://zenodo.org) with GitHub, open <https://zenodo.org/account/settings/github/>, click **Sync now**, and flip the toggle for **`zboldyga/sscm`** to **ON**.
3. *(Optional)* Add `.zenodo.json` or `CITATION.cff` at the repository root if custom author metadata (e.g., ORCID, affiliation) should override Zenodo's default GitHub metadata scrape.
4. **Mint the DOI via GitHub Release (Section 5):** Publishing the `v0.1.0` GitHub Release automatically triggers Zenodo to archive the tagged source snapshot and mint two permanent DOIs:
   - **Concept DOI** ("Cite all versions"): always resolves to the latest release—use this DOI/badge in `README.md` and manuscripts.
   - **Version DOI**: permanently identifies exact release `v0.1.0`.

Every subsequent GitHub Release (`v0.1.1`, `v0.2.0`, …) is archived on Zenodo automatically under the same Concept DOI.

---

## 4. Publishing to PyPI (`pypi.org`)

Because `sscm` compiles native C extensions (`Py_LIMITED_API` `cp311-abi3`, meaning **one wheel per OS/CPU architecture supports Python 3.11+**), PyPI releases should upload **both** the source distribution (`.tar.gz`) and prebuilt platform wheels (`.whl`) via `cibuildwheel` (already configured in `pyproject.toml`).

### GitHub Actions (`.github/workflows/release.yml`) + PyPI Trusted Publishing

1. Log in to [pypi.org](https://pypi.org) → `Publishing` (<https://pypi.org/manage/account/publishing/>) and register a **Pending Trusted Publisher**:
   - PyPI Project Name: `sscm`
   - Owner: `zboldyga`
   - Repository: `sscm`
   - Workflow filename: `release.yml`
   - Environment name: `pypi`
2. `.github/workflows/release.yml` automatically builds and runs `pytest` inside `cp311-abi3` wheels across:
   - **Linux `x86_64` (`manylinux`):** Ubuntu, Debian, Fedora, RHEL/Rocky/AlmaLinux, Arch, openSUSE, Amazon Linux (`Portable` + `AVX2` + `AVX-512` runtime dispatch)
   - **Linux `aarch64` / `ARM64` (`manylinux`):** ARM servers, AWS Graviton, NVIDIA Grace (`ARM64 NEON` + `SVE` runtime dispatch)
   - **macOS `arm64`:** Apple Silicon M1–M4 (`ARM64 NEON`)
   - **macOS `x86_64`:** Intel macOS (`Portable` + `AVX2` + `AVX-512`)
   - **Windows `x86_64` (`win_amd64`):** Windows 10/11 & Server (`Portable` + `AVX2` + `AVX-512`)
   - **Source distribution (`.tar.gz` sdist)**
3. **Dry-run before tagging:** Trigger `Release Wheels & Publish to PyPI` manually via **Actions → Run workflow** (`workflow_dispatch`) to verify all five platform wheels and the sdist build and pass tests cleanly (the `publish_pypi` job runs **only** when a GitHub Release is published).

### Manual Local Build / TestPyPI Smoke Check

To inspect the sdist and local wheel (and validate metadata with `twine`) before tagging:

```bash
python -m pip install --upgrade build twine
python -m build
twine check dist/*
```

*(Note: uploading `dist/*` from a single machine only uploads the `.tar.gz` sdist and that machine's OS/CPU wheel; use CI `cibuildwheel` for full cross-platform wheels. Pure-Python companion packages `sscm-scverse` and `sscm-torch` produce a universal `py3-none-any.whl` from a single `python -m build`, while `sscm-methods` uses `cp311-abi3` binary wheels like `sscm`.)*

---

## 5. Cutting a Release (`vX.Y.Z`)

1. Commit and push the version bump to `main` and wait for CI to pass.
2. Tag and push (or create the tag directly inside GitHub's **Releases → Draft a new release** UI):
   ```bash
   git tag -a v0.1.0 -m "sscm v0.1.0"
   git push origin v0.1.0
   ```
3. On GitHub, publish the **`v0.1.0`** Release from tag `v0.1.0`:
   - Triggers **Zenodo** to archive the snapshot and mint the DOI.
   - Triggers the **PyPI release workflow** (once `release.yml` is enabled) to build and publish all platform wheels + sdist to `pypi.org`.
4. Copy the minted Zenodo **Concept DOI** into `README.md` on `main` after the first release (`v0.1.0`).
5. Verify from a clean environment outside the repository directory:
   ```bash
   python -m venv /tmp/sscm-release-check
   /tmp/sscm-release-check/bin/pip install "sscm[io]==0.1.0"
   /tmp/sscm-release-check/bin/python -c "import sscm; print(sscm.__version__, sscm.active_isa())"
   ```
