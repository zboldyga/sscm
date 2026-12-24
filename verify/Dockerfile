# verify/Dockerfile: Reproducible Multi-Architecture Formal Verification Image for SSCM v1.0
#
# Supports BOTH `linux/arm64` (Apple Silicon Docker Desktop & ARM64 CI) and `linux/amd64` (Linux x86-64 CI)
# natively without emulation overhead for solver workloads.
#
# Toolchain inventory (VERIFICATION_PLAN.md §3):
#   - Ubuntu 24.04 LTS + LLVM/Clang 19 (`clang-19`, `clang++-19`, `llvm-link-19`, `opt-19`, `lld-19`, sanitizers)
#   - Alive2 v19.0 (`alive-tv`) built from AliveToolkit/alive2 against LLVM 19.1.7 (EH + RTTI enabled) + Z3
#   - CBMC 6.11.0 (official Diffblue Ubuntu 24.04 amd64/arm64 package) + Bitwuzla 0.7.0 + Z3 SMT solvers
#   - GNU MPFR & GMP (`libmpfr-dev`, `libgmp-dev`) for 128-bit & exhaustive 2^32 float32 ULP audits
#   - QEMU user-mode emulation (`qemu-x86_64`, `qemu-aarch64` with SVE 128/256/512) + cross-arch GCC/G++ toolchains
#   - Python 3 verification environment (`numpy`, `scipy`, `mpmath`, `pytest`, `hypothesis`, `h5py`)

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        bison \
        build-essential \
        ca-certificates \
        clang-19 \
        cmake \
        curl \
        flex \
        g++ \
        gcc \
        git \
        jq \
        libclang-rt-19-dev \
        libedit-dev \
        libffi-dev \
        libgmp-dev \
        libmpfr-dev \
        libncurses-dev \
        libxml2-dev \
        libz3-dev \
        libzstd-dev \
        lld-19 \
        llvm-19 \
        llvm-19-dev \
        llvm-19-tools \
        m4 \
        make \
        meson \
        ninja-build \
        patch \
        pkg-config \
        python3 \
        python3-dev \
        python3-h5py \
        python3-hypothesis \
        python3-mpmath \
        python3-numpy \
        python3-pip \
        python3-pytest \
        python3-scipy \
        python3-venv \
        qemu-user \
        re2c \
        time \
        wget \
        xz-utils \
        z3 \
        zlib1g-dev \
    && ARCH="$(dpkg --print-architecture)" \
    && if [ "${ARCH}" = "arm64" ]; then \
        apt-get install -y --no-install-recommends \
            gcc-x86-64-linux-gnu \
            g++-x86-64-linux-gnu \
            libc6-dev-amd64-cross; \
    elif [ "${ARCH}" = "amd64" ]; then \
        apt-get install -y --no-install-recommends \
            gcc-aarch64-linux-gnu \
            g++-aarch64-linux-gnu \
            libc6-dev-arm64-cross; \
    fi \
    && apt-get clean

# Install CBMC 6.x from official Diffblue Ubuntu 24.04 .deb release (arm64 & amd64), with CMake source fallback.
ARG CBMC_VER=6.11.0
RUN set -eux; \
    ARCH="$(dpkg --print-architecture)"; \
    if [ "${ARCH}" = "arm64" ]; then \
        CBMC_DEB_URL="https://github.com/diffblue/cbmc/releases/download/cbmc-${CBMC_VER}/ubuntu-24.04-arm64-cbmc-${CBMC_VER}-Linux.deb"; \
    else \
        CBMC_DEB_URL="https://github.com/diffblue/cbmc/releases/download/cbmc-${CBMC_VER}/ubuntu-24.04-cbmc-${CBMC_VER}-Linux.deb"; \
    fi; \
    if curl -fsSL "${CBMC_DEB_URL}" -o /tmp/cbmc.deb && (apt-get update && apt-get install -y --no-install-recommends /tmp/cbmc.deb); then \
        apt-get clean; \
    else \
        git clone --depth 1 --branch "cbmc-${CBMC_VER}" https://github.com/diffblue/cbmc.git /opt/cbmc && \
        cmake -S /opt/cbmc -B /opt/cbmc/build -GNinja \
            -DCMAKE_BUILD_TYPE=Release \
            -DWITH_JBMC=OFF && \
        ninja -C /opt/cbmc/build cbmc && \
        install -m 0755 /opt/cbmc/build/bin/cbmc /usr/local/bin/cbmc; \
    fi

# Install Bitwuzla (from apt if available, otherwise 0.7.0 via Meson).
RUN set -eux; \
    if apt-cache show bitwuzla >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends bitwuzla && apt-get clean; \
    else \
        git clone --depth 1 --branch 0.7.0 https://github.com/bitwuzla/bitwuzla.git /opt/bitwuzla && \
        cd /opt/bitwuzla && \
        ./configure.py --prefix /usr/local && \
        ninja -C build install; \
    fi

# Build minimal LLVM 19.1.7 IR libraries with RTTI + C++ Exceptions enabled (`LLVM_ENABLE_EH=ON`,
# which stock Ubuntu `llvm-19-dev` disables) and link AliveToolkit/alive2 `v19.0` (`alive-tv`).
ARG LLVM_TAG=llvmorg-19.1.7
ARG ALIVE2_REF=v19.0
RUN set -eux; \
    git clone --depth 1 --branch "${LLVM_TAG}" --filter=blob:none --sparse \
        https://github.com/llvm/llvm-project.git /opt/llvm-project && \
    cd /opt/llvm-project && \
    git sparse-checkout set llvm cmake third-party && \
    cmake -S /opt/llvm-project/llvm -B /opt/llvm-build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=clang-19 \
        -DCMAKE_CXX_COMPILER=clang++-19 \
        -DLLVM_USE_LINKER=lld-19 \
        -DCMAKE_INSTALL_PREFIX=/opt/llvm19-eh \
        -DLLVM_TARGETS_TO_BUILD="X86;AArch64" \
        -DLLVM_ENABLE_RTTI=ON \
        -DLLVM_ENABLE_EH=ON \
        -DLLVM_ENABLE_ASSERTIONS=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLVM_INCLUDE_TOOLS=OFF \
        -DLLVM_INCLUDE_UTILS=OFF \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_DOCS=OFF && \
    ninja -C /opt/llvm-build install && \
    git clone --depth 1 --branch "${ALIVE2_REF}" https://github.com/AliveToolkit/alive2.git /opt/alive2 && \
    cmake -S /opt/alive2 -B /opt/alive2/build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=clang-19 \
        -DCMAKE_CXX_COMPILER=clang++-19 \
        -DBUILD_TV=ON \
        -DCMAKE_PREFIX_PATH="/opt/llvm19-eh" \
        -DLLVM_DIR="/opt/llvm19-eh/lib/cmake/llvm" && \
    ninja -C /opt/alive2/build alive-tv && \
    install -m 0755 /opt/alive2/build/alive-tv /usr/local/bin/alive-tv

# Raise Alive2's hardcoded 128-byte global constant initializer cutoff (`ir/instr.cpp:Store::toSMT`)
# to 16 KiB so 256B..2KiB SIMD byte-LUTs (`sscm_byte_pop_lut`, `sscm_byte_bit_lut`) are modeled bit-exactly
# without triggering `Large constant initializer removed` approximation.
RUN set -eux; \
    sed -i 's/Memory::getStoreByteSize(val->getType()) \/ (bits_byte \/ 8) > 128/Memory::getStoreByteSize(val->getType()) \/ (bits_byte \/ 8) > 16384/' /opt/alive2/ir/instr.cpp && \
    ninja -C /opt/alive2/build alive-tv && \
    install -m 0755 /opt/alive2/build/alive-tv /usr/local/bin/alive-tv

# Expose versionless LLVM 19 symlinks on PATH while also exporting explicit tool variables.
RUN ln -sf /usr/bin/clang-19 /usr/local/bin/clang && \
    ln -sf /usr/bin/clang++-19 /usr/local/bin/clang++ && \
    ln -sf /usr/bin/llvm-link-19 /usr/local/bin/llvm-link && \
    ln -sf /usr/bin/opt-19 /usr/local/bin/opt && \
    ln -sf /usr/bin/llvm-dis-19 /usr/local/bin/llvm-dis && \
    ln -sf /usr/bin/llvm-as-19 /usr/local/bin/llvm-as && \
    ln -sf /usr/bin/lld-19 /usr/local/bin/lld

ENV PATH="/usr/local/bin:/usr/lib/llvm-19/bin:${PATH}" \
    CLANG=clang-19 \
    CLANGXX=clang++-19 \
    LLVM_LINK=llvm-link-19 \
    OPT=opt-19 \
    ALIVE_TV=/usr/local/bin/alive-tv \
    CBMC=cbmc \
    PYTHON=python3

WORKDIR /workspace

# Smoke-check all core verification binaries & solver handshakes at image build time.
RUN set -eux; \
    clang-19 --version; \
    llvm-link-19 --version; \
    opt-19 --version; \
    alive-tv --help >/dev/null; \
    cbmc --version; \
    bitwuzla --version; \
    z3 --version; \
    python3 --version; \
    printf 'int main(void) { unsigned x = 7u; __CPROVER_assert((x & 1u) == 1u, "smoke"); return 0; }\n' > /tmp/cbmc_smoke.c; \
    cbmc --bitwuzla /tmp/cbmc_smoke.c

CMD ["make", "-C", "verify", "verify-pr"]
