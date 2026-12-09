#!/bin/bash
# Install SGLang for CI
# Uses uv for faster package installation

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RETRY="bash ${SCRIPT_DIR}/ci_retry.sh"
source "${SCRIPT_DIR}/ci_prepared_backend_env.sh"
if [ "$(id -u)" != 0 ] && command -v sudo &> /dev/null; then SUDO="sudo"; else SUDO=""; fi

# Activate venv if it exists
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# CPython dev headers: Triton (and torch's cpp_extension) compile against them
# at engine startup. Fail here, not 20 minutes later inside a JIT build. Engine
# lanes only -- CPU lanes (wheel builds) never need them.
bash "${SCRIPT_DIR}/ci_ensure_python_headers.sh"

# Install uv for faster package management (10-100x faster than pip)
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    $RETRY 3 5 bash -c 'set -o pipefail; curl -LsSf https://astral.sh/uv/install.sh | sh'
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "Using uv version: $(uv --version)"

# Install CUDA toolkit (nvcc) — required for SGLang JIT kernel compilation.
# SGLang >= 0.5.9 JIT-compiles CUDA kernels (RoPE, etc.) at runtime via tvm_ffi,
# which invokes nvcc. The CI runners have CUDA runtime (driver) but not the compiler.
# sglang 0.5.21 pins torch==2.13.0, whose default PyPI wheels are CUDA 13, so the
# compiler must be nvcc 13 to match the runtime headers (a 12.x nvcc is replaced).
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ] || ! "${CUDA_HOME}/bin/nvcc" --version | grep -q "release 13\."; then
    echo "Installing CUDA 13 toolkit (nvcc 13 not found at ${CUDA_HOME}/bin/nvcc)..."
    $RETRY 3 10 curl -fsSL -o /tmp/cuda-keyring.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
    $SUDO dpkg -i /tmp/cuda-keyring.deb
    rm /tmp/cuda-keyring.deb
    bash "${SCRIPT_DIR}/ci_apt_mirror.sh"
    $RETRY 3 10 $SUDO apt-get update -qq
    $RETRY 3 10 $SUDO apt-get install -y --no-install-recommends cuda-nvcc-13-0 cuda-cudart-dev-13-0
    # Ensure CUDA_HOME points to the installed toolkit
    if [ ! -d "${CUDA_HOME}/bin" ] && [ -d "/usr/local/cuda-13.0/bin" ]; then
        $SUDO ln -sfn /usr/local/cuda-13.0 "${CUDA_HOME}"
    fi
    echo "nvcc installed: $(${CUDA_HOME}/bin/nvcc --version | tail -1)"
else
    echo "nvcc 13 already available: $(${CUDA_HOME}/bin/nvcc --version | tail -1)"
fi

PREPARED_ENV=0
if smg_prepared_env_matches sglang "${VIRTUAL_ENV:-}"; then
    PREPARED_ENV=1
    echo "Using prepared SGLang dependencies"
else
    # Install SGLang with all dependencies
    echo "Installing SGLang..."
    $RETRY 3 10 uv pip install --prerelease=allow "sglang[all]==0.5.21"

    # Install flashinfer-jit-cache: sglang bundles flashinfer_python but only for attention ops.
    # Multi-GPU models need trtllm_comm kernels (fused allreduce + layernorm) which FlashInfer
    # JIT-compiles at runtime requiring nvcc. The jit-cache provides these pre-compiled.
    # Version must match flashinfer_python from sglang.
    FLASHINFER_VERSION=$(uv pip show flashinfer-python 2>/dev/null | grep "^Version:" | awk '{print $2}')
    CU_VERSION=$(python3 -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))" 2>/dev/null || echo "cu130")
    if [ -n "$FLASHINFER_VERSION" ]; then
        # flashinfer hosts one wheel index per CUDA tag and lags new CUDA minors
        # (a missing index 404s and uv reports it as "package not found"). CUDA
        # minor versions are ABI-compatible, so walk down to the nearest
        # published tag in this major.
        CUDA_TAG=${CU_VERSION#cu}
        CUDA_MAJOR_FLOOR=$((CUDA_TAG / 10 * 10))
        while [ "${CUDA_TAG}" -gt "${CUDA_MAJOR_FLOOR}" ] \
            && ! curl -sfo /dev/null "https://flashinfer.ai/whl/cu${CUDA_TAG}/flashinfer-jit-cache/"; do
            CUDA_TAG=$((CUDA_TAG - 1))
        done
        CU_VERSION="cu${CUDA_TAG}"
        echo "Installing flashinfer-jit-cache==${FLASHINFER_VERSION} (${CU_VERSION})..."
        $RETRY 3 10 uv pip install "flashinfer-jit-cache==${FLASHINFER_VERSION}" \
            --index-url "https://flashinfer.ai/whl/${CU_VERSION}"
    else
        echo "WARNING: flashinfer-python not found, skipping flashinfer-jit-cache install"
    fi

    # Install mooncake for SGLang PD disaggregation (KV transfer)
    # Mooncake's native transfer engine requires InfiniBand/RDMA libraries at runtime.
    # Package and nvrtc companion track upstream sglang v0.5.21 CI on the cu13
    # stack (cuda13 wheel variant + nvrtc, since torch 2.13 defaults to CUDA 13):
    # https://github.com/sgl-project/sglang/blob/v0.5.21/scripts/ci/cuda/ci_install_dependency.sh
    # Pinned to 0.3.14 (ahead of upstream's 0.3.12.post1) so TcpTransport uses
    # fixed pooled lanes by default under MC_FORCE_TCP=1; 0.3.12.post1 opened
    # short-lived sockets per transfer and exhausted Linux ephemeral ports in
    # TIME_WAIT during multi-topology PD suites.
    echo "Installing mooncake system dependencies..."
    bash "${SCRIPT_DIR}/ci_apt_mirror.sh"
    $RETRY 3 10 $SUDO apt-get update -qq
    $RETRY 3 10 $SUDO apt-get install -y --no-install-recommends libnuma-dev libibverbs-dev libibverbs1 ibverbs-providers ibverbs-utils
    echo "Installing mooncake..."
    $RETRY 3 10 uv pip install "mooncake-transfer-engine-cuda13==0.3.14" nvidia-cuda-nvrtc
fi

# NIXL for SGLang PD disaggregation over NIXL (--disaggregation-transfer-backend
# nixl), only on lanes that ask for it: Mooncake stays the default. Package,
# pin and install shape track upstream sglang v0.5.21 CI (nixl and the backend
# matching torch's CUDA, both --no-deps):
# https://github.com/sgl-project/sglang/blob/v0.5.21/scripts/ci/cuda/ci_install_dependency.sh
if [ "${E2E_KV_BACKEND:-}" = "nixl" ] || [ "${E2E_SGLANG_TRANSFER_BACKEND:-}" = "nixl" ] \
    || [ "${SMG_BUILD_PREPARED_ENV:-0}" = 1 ]; then
    if [ "$PREPARED_ENV" = 0 ]; then
        NIXL_VERSION="1.3.0"
        CUDA_MAJOR=$(python3 -c "import torch; print(torch.version.cuda.split('.')[0])")
        echo "Installing nixl==${NIXL_VERSION} (cu${CUDA_MAJOR}) for SGLang PD over NIXL..."
        $RETRY 3 10 uv pip install --no-deps "nixl==${NIXL_VERSION}" "nixl-cu${CUDA_MAJOR}==${NIXL_VERSION}"
    fi
    # Import canary: fail here (not mid-e2e) if the install is broken. The
    # bindings SGLang's NixlTransferEngine imports are checked, torch first so
    # its bundled CUDA libraries are loaded.
    python3 -c "import torch; from nixl._api import nixl_agent; from nixl._bindings import nixlRemoteDisconnectError"
    echo "nixl import canary OK"
fi

python3 -c "import torch, sglang, flashinfer"
# Bare pods adopting a carrier venv skip the apt install above; default SGLang
# PD lanes leave the transport unset and resolve to Mooncake, so repair missing
# host RDMA libraries whenever TransferEngine cannot load due to absent libibverbs.
if [ "$PREPARED_ENV" = 1 ] \
    && [ "${SMG_BUILD_PREPARED_ENV:-0}" != 1 ] \
    && ! python3 -c "import torch; from mooncake.engine import TransferEngine" 2>/dev/null \
    && ! ldconfig -p 2>/dev/null | grep -q 'libibverbs\.so\.1'; then
    echo "Installing missing mooncake RDMA runtime libraries..."
    bash "${SCRIPT_DIR}/ci_apt_mirror.sh"
    $RETRY 3 10 $SUDO apt-get update -qq
    $RETRY 3 10 $SUDO apt-get install -y --no-install-recommends libnuma-dev libibverbs-dev libibverbs1 ibverbs-providers ibverbs-utils
fi
# Probe only explicit Mooncake lanes; unset transport preserves baseline setup.
if [ "${E2E_KV_BACKEND:-${E2E_SGLANG_TRANSFER_BACKEND:-}}" = mooncake ] \
    || [ "${SMG_BUILD_PREPARED_ENV:-0}" = 1 ]; then
    # TransferEngine links the GPU driver's libcuda.so.1, absent on CPU builders.
    if [ "${SMG_BUILD_PREPARED_ENV:-0}" = 1 ]; then
        echo "Deferring Mooncake driver import to the GPU job"
    else
        python3 -c "import torch; from mooncake.engine import TransferEngine"
    fi
fi

if [ "${SMG_BUILD_PREPARED_ENV:-0}" = 1 ]; then
    smg_mark_prepared_env sglang
    exit 0
fi
# Install gRPC packages from source (not PyPI) so PR changes are always tested
echo "Installing smg-grpc-proto and smg-grpc-servicer from source..."
$RETRY 3 10 uv pip install -e crates/grpc_client/python/
$RETRY 3 10 uv pip install -e grpc_servicer/

echo "SGLang installation complete"
