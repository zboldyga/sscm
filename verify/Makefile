# verify/Makefile: Cross-Platform Formal Verification & Multi-ISA Equivalence Build System
#
# Portable across macOS (Apple Silicon & Intel) and Linux (`verify/Dockerfile` on arm64 & amd64).
# Can be invoked either as `make -C verify <target>` or `make -f verify/Makefile <target>`.

SHELL := /bin/bash

MAKEFILE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO_ROOT    := $(abspath $(MAKEFILE_DIR)/..)
VERIFY_DIR   := $(REPO_ROOT)/verify
BUILD_DIR    ?= /tmp/sscm_verify_build

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_M),arm64)
  HOST_ARCH := aarch64
else ifeq ($(UNAME_M),aarch64)
  HOST_ARCH := aarch64
else ifeq ($(UNAME_M),x86_64)
  HOST_ARCH := x86_64
else ifeq ($(UNAME_M),amd64)
  HOST_ARCH := x86_64
else
  HOST_ARCH := $(UNAME_M)
endif

# Auto-detect LLVM/Clang 19+ or host compiler binaries.
CLANG     ?= $(shell command -v clang-19 2>/dev/null || command -v clang 2>/dev/null || echo cc)
CLANGXX   ?= $(shell command -v clang++-19 2>/dev/null || command -v clang++ 2>/dev/null || echo c++)
LLVM_LINK ?= $(shell command -v llvm-link-19 2>/dev/null || command -v llvm-link 2>/dev/null || echo llvm-link)
OPT       ?= $(shell command -v opt-19 2>/dev/null || command -v opt 2>/dev/null || echo opt)
ALIVE_TV  ?= $(shell command -v alive-tv 2>/dev/null || echo alive-tv)
CBMC      ?= $(shell command -v cbmc 2>/dev/null || echo cbmc)
PYTHON    ?= $(shell for p in /opt/homebrew/anaconda3/bin/python python3 python; do if command -v $$p >/dev/null 2>&1 && $$p -c "import pytest" >/dev/null 2>&1; then command -v $$p; break; fi; done || command -v python3 2>/dev/null || echo python3)
PYTEST    ?= "$(PYTHON)" -m pytest

QEMU_X86_64  ?= qemu-x86_64
QEMU_AARCH64 ?= qemu-aarch64
CROSS_X86_CC  ?= x86_64-linux-gnu-gcc
CROSS_X86_CXX ?= x86_64-linux-gnu-g++
CROSS_ARM_CC  ?= aarch64-linux-gnu-gcc
CROSS_ARM_CXX ?= aarch64-linux-gnu-g++

# Common compiler flags (-ffp-contract=off preserves 0-ULP cross-ISA IEEE-754 parity).
COMMON_INC    := -I"$(REPO_ROOT)" -I"$(VERIFY_DIR)"
CFLAGS_BASE   := -O2 -g -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-unused-function $(COMMON_INC)
CXXFLAGS_BASE := -O2 -g -std=c++20 -ffp-contract=off -Wall -Wextra -Wno-unused-function $(COMMON_INC)
LDFLAGS_BASE  := -pthread -lm

X86_AVX2_FLAGS   := -mavx2 -mbmi -mbmi2 -mfma -mlzcnt -mpopcnt
X86_AVX512_FLAGS := $(X86_AVX2_FLAGS) -mavx512f -mavx512bw -mavx512dq -mavx512vl
ARM_SVE_FLAGS    := -march=armv8.2-a+sve+sve2-bitperm

ASAN_UBSAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer
ASAN_FLAGS       := -fsanitize=address -fno-omit-frame-pointer
TSAN_FLAGS       := -fsanitize=thread -fno-omit-frame-pointer

# Auto-detect Homebrew / MacPorts / system MPFR + GMP paths on macOS & Linux.
# When <mpfr.h> is absent (e.g. stock macOS), vmath_mpfr_accuracy.c uses its built-in 106-bit double-double oracle.
MPFR_CFLAGS :=
ifneq ($(wildcard /opt/homebrew/include/mpfr.h),)
  MPFR_CFLAGS += -I/opt/homebrew/include
  MPFR_LIBS   := -L/opt/homebrew/lib -lmpfr -lgmp -pthread -lm
else ifneq ($(wildcard /usr/local/include/mpfr.h),)
  MPFR_CFLAGS += -I/usr/local/include
  MPFR_LIBS   := -L/usr/local/lib -lmpfr -lgmp -pthread -lm
else ifneq ($(wildcard /usr/include/mpfr.h),)
  MPFR_LIBS   := -lmpfr -lgmp -pthread -lm
else
  MPFR_LIBS   := -pthread -lm
endif

MPFR_ARGS ?= --fast
DIFF_ARGS ?=

# Probe Linux aarch64 SVE compiler support for native `verify_aarch64`.
HOST_SVE_ENABLED := 0
ifeq ($(UNAME_S)-$(HOST_ARCH),Linux-aarch64)
  HOST_SVE_ENABLED := $(shell printf '#include <arm_sve.h>\nint f(void){return (int)svcntw();}\n' | $(CLANG) -x c $(ARM_SVE_FLAGS) -c - -o /dev/null 2>/dev/null && echo 1 || echo 0)
endif

ifeq ($(HOST_ARCH),x86_64)
  VERIFY_ARCH_TAG := verify_x86_64
  HOST_DRV_DEFS   :=
else
  VERIFY_ARCH_TAG := verify_aarch64
  ifeq ($(HOST_SVE_ENABLED),1)
    HOST_DRV_DEFS := -DSSCM_WITH_SVE=1
  else
    HOST_DRV_DEFS :=
  endif
endif

ISA_TU_SRC  := $(VERIFY_DIR)/common/isa_backend_tu.c
GPU_TU_SRC  := $(VERIFY_DIR)/common/gpu_emu_vtbl.cpp
CORPUS_SRC  := $(VERIFY_DIR)/diff_pbt/test_golden_corpus.cpp
MPFR_SRC    := $(VERIFY_DIR)/diff_pbt/vmath_mpfr_accuracy.c
DIFF_SRC    := $(VERIFY_DIR)/diff_pbt/fuzz_roundtrip_and_isa.cpp
OOM_SRC     := $(VERIFY_DIR)/diff_pbt/test_oom_determinism.cpp

# Helper macro: compile the per-architecture multi-ISA C11 + Warp32/Wave64 C++20 backend objects
# under $(1)=variant_dir and $(2)=extra_sanitizer_flags, returning the list of .o paths if $(ISA_TU_SRC) exists.
define build_host_backends
	mkdir -p "$(BUILD_DIR)/$(1)"
	@if [ -f "$(ISA_TU_SRC)" ]; then \
		"$(CLANG)" $(CFLAGS_BASE) $(2) -DSSCM_FORCE_SCALAR=1 -DSSCM_ISA_SCALAR=1 \
			-c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/$(1)/isa_scalar.o"; \
		if [ "$(HOST_ARCH)" = "x86_64" ]; then \
			"$(CLANG)" $(CFLAGS_BASE) $(2) $(X86_AVX2_FLAGS) -DSSCM_ISA_AVX2=1 \
				-c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/$(1)/isa_avx2.o"; \
			"$(CLANG)" $(CFLAGS_BASE) $(2) $(X86_AVX512_FLAGS) -DSSCM_ISA_AVX512=1 \
				-c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/$(1)/isa_avx512.o"; \
		else \
			"$(CLANG)" $(CFLAGS_BASE) $(2) -DSSCM_ISA_NEON=1 \
				-c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/$(1)/isa_neon.o"; \
			if [ "$(HOST_SVE_ENABLED)" = "1" ]; then \
				"$(CLANG)" $(CFLAGS_BASE) $(2) $(ARM_SVE_FLAGS) -DSSCM_WITH_SVE=1 -DSSCM_ISA_SVE=1 \
					-c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/$(1)/isa_sve.o"; \
			fi; \
		fi; \
	fi
	@if [ -f "$(GPU_TU_SRC)" ]; then \
		"$(CLANGXX)" $(CXXFLAGS_BASE) $(2) -DSSCM_GPU_WARP32=1 \
			-c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/$(1)/gpu_warp32.o"; \
		"$(CLANGXX)" $(CXXFLAGS_BASE) $(2) -DSSCM_EMU_WAVE64=1 -DSSCM_GPU_WAVE64=1 \
			-c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/$(1)/gpu_wave64.o"; \
	fi
endef

.PHONY: all help corpus mpfr mpfr-fast mpfr-exhaustive diff tsan oom layer2 \
        alive2-models alive2-emit alive2-pilot alive2 cbmc canaries canaries-fast \
        qemu-cross verify-pr verify-nightly

all: verify-pr

help:
	@echo "SSCM Formal Verification Makefile (host=$(UNAME_S)/$(HOST_ARCH), CLANG=$(CLANG))"
	@echo "Targets:"
	@echo "  corpus          Build & run $(VERIFY_ARCH_TAG) golden v1.0 wire-corpus harness"
	@echo "  mpfr            Build & run MPFR accuracy audit (MPFR_ARGS='--fast' or '--exhaustive-f32')"
	@echo "  diff            Build & run multi-ISA + 20-GPU-kernel differential harness (ASan + UBSan)"
	@echo "  tsan            Build & run multi-ISA + 20-GPU-kernel contention harness (TSan)"
	@echo "  oom             Build & run deterministic fail-at-k OOM harness (ASan)"
	@echo "  layer2          Run Layer-2 algebraic soundness & Phase-1 contract pytest suites"
	@echo "  alive2-models   Compile & validate intrinsic_models.ll on host hardware"
	@echo "  alive2-emit     Cross-compile & audit all Alive2 LLVM IR units (--emit-only)"
	@echo "  alive2-pilot    Run Phase-5 3-unit Alive2 SIMD refinement pilot"
	@echo "  alive2          Run full Phase-5 Alive2 SIMD & GPU-lane refinement suite"
	@echo "  cbmc            Run two-pass CBMC compositional & inductive proofs"
	@echo "  canaries        Run full 12-canary non-vacuity mutation gate"
	@echo "  qemu-cross      Cross-compile & run verify_x86_64 + verify_aarch64 (SVE 128/256/512) under QEMU"
	@echo "  verify-pr       Fast PR verification gate"
	@echo "  verify-nightly  Full nightly verification gate"

# -----------------------------------------------------------------------------
# 1. Golden v1.0 Corpus Conformance (`verify_aarch64` / `verify_x86_64`)
# -----------------------------------------------------------------------------

corpus:
	$(call build_host_backends,plain,)
	@OBJS=""; \
	if grep -qE 'isa_vtbl\.h|sscm_isa_scalar' "$(CORPUS_SRC)" 2>/dev/null; then \
		OBJS="$$(ls "$(BUILD_DIR)/plain/"*.o 2>/dev/null)"; \
	fi; \
	"$(CLANGXX)" $(CXXFLAGS_BASE) $(HOST_DRV_DEFS) "$(CORPUS_SRC)" $$OBJS $(LDFLAGS_BASE) \
		-o "$(BUILD_DIR)/plain/$(VERIFY_ARCH_TAG)_corpus"
	"$(BUILD_DIR)/plain/$(VERIFY_ARCH_TAG)_corpus" "$(VERIFY_DIR)/corpus_v1_0"

# -----------------------------------------------------------------------------
# 2. Independent MPFR Numerical Accuracy Suite
# -----------------------------------------------------------------------------

mpfr:
	mkdir -p "$(BUILD_DIR)/mpfr"
	"$(CLANG)" $(CFLAGS_BASE) $(MPFR_CFLAGS) "$(MPFR_SRC)" $(MPFR_LIBS) \
		-o "$(BUILD_DIR)/mpfr/vmath_mpfr_accuracy"
	"$(BUILD_DIR)/mpfr/vmath_mpfr_accuracy" $(MPFR_ARGS)

mpfr-fast:
	$(MAKE) -f "$(MAKEFILE_DIR)/Makefile" mpfr MPFR_ARGS="--fast"

mpfr-exhaustive:
	$(MAKE) -f "$(MAKEFILE_DIR)/Makefile" mpfr MPFR_ARGS="--exhaustive-f32"

# -----------------------------------------------------------------------------
# 3. Multi-ISA & 20-GPU-Kernel Differential Fuzzing (ASan+UBSan and TSan)
# -----------------------------------------------------------------------------

diff:
	$(call build_host_backends,asan,$(ASAN_UBSAN_FLAGS))
	@OBJS=""; \
	if grep -qE 'isa_vtbl\.h|sscm_isa_scalar' "$(DIFF_SRC)" 2>/dev/null; then \
		OBJS="$$(ls "$(BUILD_DIR)/asan/"*.o 2>/dev/null)"; \
	fi; \
	"$(CLANGXX)" $(CXXFLAGS_BASE) $(ASAN_UBSAN_FLAGS) $(HOST_DRV_DEFS) "$(DIFF_SRC)" $$OBJS $(LDFLAGS_BASE) \
		-o "$(BUILD_DIR)/asan/$(VERIFY_ARCH_TAG)_diff"
	"$(BUILD_DIR)/asan/$(VERIFY_ARCH_TAG)_diff" $(DIFF_ARGS)

tsan:
	$(call build_host_backends,tsan,$(TSAN_FLAGS))
	@OBJS=""; \
	if grep -qE 'isa_vtbl\.h|sscm_isa_scalar' "$(DIFF_SRC)" 2>/dev/null; then \
		OBJS="$$(ls "$(BUILD_DIR)/tsan/"*.o 2>/dev/null)"; \
	fi; \
	"$(CLANGXX)" $(CXXFLAGS_BASE) $(TSAN_FLAGS) $(HOST_DRV_DEFS) "$(DIFF_SRC)" $$OBJS $(LDFLAGS_BASE) \
		-o "$(BUILD_DIR)/tsan/$(VERIFY_ARCH_TAG)_tsan"
	"$(BUILD_DIR)/tsan/$(VERIFY_ARCH_TAG)_tsan" $(DIFF_ARGS)

# -----------------------------------------------------------------------------
# 4. Deterministic Fail-at-k OOM Suite (ASan) & Layer-2 Algebraic Pytest Suite
# -----------------------------------------------------------------------------

oom:
	mkdir -p "$(BUILD_DIR)/oom"
	@OBJS=""; \
	if grep -qE 'isa_vtbl\.h|sscm_isa_scalar' "$(OOM_SRC)" 2>/dev/null; then \
		$(MAKE) -f "$(MAKEFILE_DIR)/Makefile" _oom_backends; \
		OBJS="$$(ls "$(BUILD_DIR)/oom_bk/"*.o 2>/dev/null)"; \
	fi; \
	"$(CLANGXX)" $(CXXFLAGS_BASE) $(ASAN_FLAGS) $(HOST_DRV_DEFS) "$(OOM_SRC)" $$OBJS $(LDFLAGS_BASE) \
		-o "$(BUILD_DIR)/oom/test_oom_determinism"
	"$(BUILD_DIR)/oom/test_oom_determinism"

_oom_backends:
	$(call build_host_backends,oom_bk,$(ASAN_FLAGS))

layer2:
	cd "$(REPO_ROOT)" && $(PYTEST) -q verify/diff_pbt/test_layer2_algebraic_soundness.py tests/test_verification_contracts.py

# -----------------------------------------------------------------------------
# 5. Pillar 1 (`Alive2`), Pillar 2 (`CBMC`), and Pillar 3 (`Canaries`)
# -----------------------------------------------------------------------------

alive2-models:
	mkdir -p "$(BUILD_DIR)/alive2"
	"$(CLANG)" -Wno-override-module -Wall -Wextra -Werror \
		-c "$(VERIFY_DIR)/alive2/intrinsic_models.ll" -o "$(BUILD_DIR)/alive2/intrinsic_models.o"
	"$(CLANG)" -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
		"$(VERIFY_DIR)/alive2/validate_intrinsic_models.c" "$(BUILD_DIR)/alive2/intrinsic_models.o" \
		-lm -o "$(BUILD_DIR)/alive2/validate_intrinsic_models"
	"$(BUILD_DIR)/alive2/validate_intrinsic_models"

alive2-emit:
	cd "$(REPO_ROOT)" && CLANG="$(CLANG)" CLANGXX="$(CLANGXX)" LLVM_LINK="$(LLVM_LINK)" OPT="$(OPT)" \
		"$(PYTHON)" verify/alive2/run_alive2.py --emit-only

alive2-pilot:
	cd "$(REPO_ROOT)" && CLANG="$(CLANG)" CLANGXX="$(CLANGXX)" LLVM_LINK="$(LLVM_LINK)" OPT="$(OPT)" ALIVE_TV="$(ALIVE_TV)" \
		"$(PYTHON)" verify/alive2/run_alive2.py --pilot

alive2:
	cd "$(REPO_ROOT)" && CLANG="$(CLANG)" CLANGXX="$(CLANGXX)" LLVM_LINK="$(LLVM_LINK)" OPT="$(OPT)" ALIVE_TV="$(ALIVE_TV)" \
		"$(PYTHON)" verify/alive2/run_alive2.py --all

cbmc:
	cd "$(REPO_ROOT)" && CBMC="$(CBMC)" "$(PYTHON)" verify/cbmc/run_cbmc.py --all

canaries-fast:
	cd "$(REPO_ROOT)" && CLANG="$(CLANG)" CLANGXX="$(CLANGXX)" ALIVE_TV="$(ALIVE_TV)" CBMC="$(CBMC)" \
		"$(PYTHON)" verify/run_canaries.py --mode fast

canaries:
	cd "$(REPO_ROOT)" && CLANG="$(CLANG)" CLANGXX="$(CLANGXX)" ALIVE_TV="$(ALIVE_TV)" CBMC="$(CBMC)" \
		"$(PYTHON)" verify/run_canaries.py --mode full

# -----------------------------------------------------------------------------
# 6. Cross-Architecture QEMU Execution & Digest Parity (`verify_x86_64` == `verify_aarch64` + SVE)
# -----------------------------------------------------------------------------

qemu-cross:
	mkdir -p "$(BUILD_DIR)/qemu_x86_64" "$(BUILD_DIR)/qemu_aarch64"
	@set -euo pipefail; \
	echo "[qemu-cross] Building verify_x86_64 (scalar + avx2 + avx512 + warp32 + wave64)..."; \
	if [ "$(HOST_ARCH)" = "x86_64" ]; then \
		XCC="$(CLANG)"; XCXX="$(CLANGXX)"; XRUN=""; \
	else \
		XCC="$(CROSS_X86_CC)"; XCXX="$(CROSS_X86_CXX)"; \
		XRUN="$(QEMU_X86_64) -L /usr/x86_64-linux-gnu -cpu max"; \
	fi; \
	"$$XCC" $(CFLAGS_BASE) -DSSCM_FORCE_SCALAR=1 -DSSCM_ISA_SCALAR=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_x86_64/isa_scalar.o"; \
	"$$XCC" $(CFLAGS_BASE) $(X86_AVX2_FLAGS) -DSSCM_ISA_AVX2=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_x86_64/isa_avx2.o"; \
	"$$XCC" $(CFLAGS_BASE) $(X86_AVX512_FLAGS) -DSSCM_ISA_AVX512=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_x86_64/isa_avx512.o"; \
	"$$XCXX" $(CXXFLAGS_BASE) -DSSCM_GPU_WARP32=1 -c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/qemu_x86_64/gpu_warp32.o"; \
	"$$XCXX" $(CXXFLAGS_BASE) -DSSCM_EMU_WAVE64=1 -DSSCM_GPU_WAVE64=1 -c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/qemu_x86_64/gpu_wave64.o"; \
	XOBJS="$(BUILD_DIR)/qemu_x86_64/isa_scalar.o $(BUILD_DIR)/qemu_x86_64/isa_avx2.o $(BUILD_DIR)/qemu_x86_64/isa_avx512.o $(BUILD_DIR)/qemu_x86_64/gpu_warp32.o $(BUILD_DIR)/qemu_x86_64/gpu_wave64.o"; \
	"$$XCXX" $(CXXFLAGS_BASE) "$(CORPUS_SRC)" $$XOBJS $(LDFLAGS_BASE) -o "$(BUILD_DIR)/qemu_x86_64/verify_x86_64"; \
	$$XRUN "$(BUILD_DIR)/qemu_x86_64/verify_x86_64" "$(VERIFY_DIR)/corpus_v1_0" --dump-digests "$(BUILD_DIR)/qemu_x86_64/only_digests.txt"; \
	test -s "$(BUILD_DIR)/qemu_x86_64/only_digests.txt"
	@set -euo pipefail; \
	echo "[qemu-cross] Building verify_aarch64 (scalar + neon + sve + warp32 + wave64)..."; \
	if [ "$(HOST_ARCH)" = "aarch64" ]; then \
		ACC="$(CLANG)"; ACXX="$(CLANGXX)"; ARUN_PREFIX="$(QEMU_AARCH64)"; \
	else \
		ACC="$(CROSS_ARM_CC)"; ACXX="$(CROSS_ARM_CXX)"; ARUN_PREFIX="$(QEMU_AARCH64) -L /usr/aarch64-linux-gnu"; \
	fi; \
	"$$ACC" $(CFLAGS_BASE) -DSSCM_FORCE_SCALAR=1 -DSSCM_ISA_SCALAR=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_aarch64/isa_scalar.o"; \
	"$$ACC" $(CFLAGS_BASE) -DSSCM_ISA_NEON=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_aarch64/isa_neon.o"; \
	"$$ACC" $(CFLAGS_BASE) $(ARM_SVE_FLAGS) -DSSCM_WITH_SVE=1 -DSSCM_ISA_SVE=1 -c "$(ISA_TU_SRC)" -o "$(BUILD_DIR)/qemu_aarch64/isa_sve.o"; \
	"$$ACXX" $(CXXFLAGS_BASE) -DSSCM_GPU_WARP32=1 -c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/qemu_aarch64/gpu_warp32.o"; \
	"$$ACXX" $(CXXFLAGS_BASE) -DSSCM_EMU_WAVE64=1 -DSSCM_GPU_WAVE64=1 -c "$(GPU_TU_SRC)" -o "$(BUILD_DIR)/qemu_aarch64/gpu_wave64.o"; \
	AOBJS="$(BUILD_DIR)/qemu_aarch64/isa_scalar.o $(BUILD_DIR)/qemu_aarch64/isa_neon.o $(BUILD_DIR)/qemu_aarch64/isa_sve.o $(BUILD_DIR)/qemu_aarch64/gpu_warp32.o $(BUILD_DIR)/qemu_aarch64/gpu_wave64.o"; \
	"$$ACXX" $(CXXFLAGS_BASE) -DSSCM_WITH_SVE=1 "$(CORPUS_SRC)" $$AOBJS $(LDFLAGS_BASE) -o "$(BUILD_DIR)/qemu_aarch64/verify_aarch64"; \
	for SVE_OPT in "sve128=on" "sve256=on" "sve512=on"; do \
		echo "[qemu-cross] Running verify_aarch64 under -cpu max,$$SVE_OPT..."; \
		$$ARUN_PREFIX -cpu "max,$$SVE_OPT" "$(BUILD_DIR)/qemu_aarch64/verify_aarch64" "$(VERIFY_DIR)/corpus_v1_0" \
			--dump-digests "$(BUILD_DIR)/qemu_aarch64/only_digests_$$SVE_OPT.txt"; \
		test -s "$(BUILD_DIR)/qemu_aarch64/only_digests_$$SVE_OPT.txt"; \
		diff -u "$(BUILD_DIR)/qemu_x86_64/only_digests.txt" "$(BUILD_DIR)/qemu_aarch64/only_digests_$$SVE_OPT.txt"; \
	done
	@echo "[qemu-cross] PASS: verify_x86_64 (AVX2/AVX-512) and verify_aarch64 (NEON + SVE 128/256/512) SHA-256 corpus digests match 100%!"

# -----------------------------------------------------------------------------
# 7. CI Aggregate Gates (`verify-pr` & `verify-nightly`)
# -----------------------------------------------------------------------------

verify-pr: corpus mpfr-fast diff layer2 alive2-pilot cbmc canaries-fast
	@echo "=== PASS: verify-pr ==="

verify-nightly: corpus mpfr-exhaustive diff tsan oom layer2 alive2 cbmc canaries
	@if [ "$(UNAME_S)" = "Linux" ] && command -v "$(QEMU_X86_64)" >/dev/null 2>&1 && command -v "$(QEMU_AARCH64)" >/dev/null 2>&1; then \
		$(MAKE) -f "$(MAKEFILE_DIR)/Makefile" qemu-cross; \
	fi
	@echo "=== PASS: verify-nightly ==="
