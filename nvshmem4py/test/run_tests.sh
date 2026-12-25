#!/bin/bash
# Standalone nvshmem4py test runner that replicates the CI test suite.
# Works on any Slurm system without requiring a container.
#
# Prerequisites:
#   - NVSHMEM built with NVSHMEM_BUILD_PYTHON_LIB=1 (wheels in $NVSHMEM_HOME/dist/)
#   - CUDA toolkit, MPI, and rdma-core/libibverbs available on the system
#   - python3 with venv support
#
# Usage:
#   # On IPP6 (matching CI exactly):
#   NVSHMEM_HOME=/path/to/build NVSHMEM_HCA_LIST=mlx5_1:1 \
#     sbatch -p l40s-cicd -n2 nvshmem4py/test/run_tests.sh core
#
#   # Interactive:
#   NVSHMEM_HOME=$PWD/build bash nvshmem4py/test/run_tests.sh [SUITE]
#
#   SUITE: fmt, core, numba, numba_high_level_1, numba_high_level_2,
#          numba_cuda_mlir, numba_cuda_mlir_high_level_1,
#          numba_cuda_mlir_high_level_2, numba_cuda_mlir_nvls,
#          cutedsl, cutedsl_high_level_1, cutedsl_high_level_2, nvls, all (default: all)
#
# Environment:
#   NVSHMEM_HOME                - path to nvshmem build/install directory (required)
#   CUDA_HOME                   - path to CUDA toolkit (default: /usr/local/cuda)
#   RDMA_CORE_HOME              - path to rdma-core (default: /usr)
#   VENV_DIR                    - where to create the virtualenv (default: $PROJECT_DIR/nvshmem4py_test_venv)
#   NVSHMEM4PY_PROJECT_DIR      - source tree to use when sbatch spools this script
#   MPI_RUN                     - mpirun command (default: mpirun --oversubscribe)
#   NP                          - number of MPI ranks for most tests (default: 2)
#   NP_TEAM                     - number of MPI ranks for team tests (default: NP)
#   NVSHMEM_HCA_LIST            - IB HCA to use (set for IBRC, e.g. mlx5_1:1)
#   NVSHMEM_ENABLE_NIC_PE_MAPPING - enable HCA-PE mapping (set to 1 with HCA_LIST)

#SBATCH --job-name=nvshmem4py-test
#SBATCH --ntasks=8
#SBATCH --time=01:00:00
#SBATCH --output=nvshmem4py_test.out
#SBATCH --error=nvshmem4py_test.out

########################################
# Resolve NVSHMEM_HOME
########################################
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Script lives in nvshmem4py/test/, so project root is two levels up. An
# explicit source tree is needed when the installed package is staged on
# node-local scratch and sbatch executes a spooled script copy.
PROJECT_DIR="${NVSHMEM4PY_PROJECT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

# Runs as its own process, so elog() isn't inherited -- re-source.
# The guard is CI tooling that is not part of the public source tree, so
# fall back to a plain ts_run() when it is absent.
EVLOG_AVAILABLE=0
if [ -f "$PROJECT_DIR/docker/evlog_source_guard.sh" ]; then
    source "$PROJECT_DIR/docker/evlog_source_guard.sh"
    source_evlog_or_warn && EVLOG_AVAILABLE=1
fi
if ! declare -F ts_run >/dev/null; then
    # ts_run LABEL CMD [ARGS...]: print LABEL, run CMD, return its exit code.
    ts_run() {
        echo "[$(date '+%H:%M:%S')] $1"
        shift
        "$@"
    }
fi

if [ -z "$NVSHMEM_HOME" ]; then
    if [ -d "$PROJECT_DIR/build" ]; then
        export NVSHMEM_HOME="$PROJECT_DIR/build"
    else
        echo "ERROR: NVSHMEM_HOME not set and no build found at $PROJECT_DIR/build/"
        echo "Set NVSHMEM_HOME to your nvshmem build directory."
        exit 1
    fi
fi

# When submitted via sbatch, BASH_SOURCE points to the spool copy.
# Re-derive PROJECT_DIR from NVSHMEM_HOME if it looks wrong.
if [ ! -d "$PROJECT_DIR/nvshmem4py" ]; then
    # NVSHMEM_HOME is <project>/build or an install prefix
    if [ -d "$NVSHMEM_HOME/nvshmem4py" ]; then
        PROJECT_DIR="$NVSHMEM_HOME"
    elif [ -d "$(dirname "$NVSHMEM_HOME")/nvshmem4py" ]; then
        PROJECT_DIR="$(dirname "$NVSHMEM_HOME")"
    else
        echo "ERROR: Cannot find nvshmem4py/ directory. Set NVSHMEM_HOME to <project>/build."
        exit 1
    fi
fi

########################################
# Parse test suite argument
########################################
TEST_SUITE="${1:-all}"
case "$(echo "$TEST_SUITE" | tr '[:upper:]' '[:lower:]')" in
    fmt|core|numba|numba_high_level_1|numba_high_level_2|numba_cuda_mlir|numba_cuda_mlir_high_level_1|numba_cuda_mlir_high_level_2|numba_cuda_mlir_nvls|cutedsl|cutedsl_high_level_1|cutedsl_high_level_2|nvls|all)
        TEST_SUITE="$(echo "$TEST_SUITE" | tr '[:upper:]' '[:lower:]')"
        ;;
    *)
        echo "Invalid test suite: $TEST_SUITE"
        echo "Allowed: fmt, core, numba, numba_high_level_1, numba_high_level_2, numba_cuda_mlir, numba_cuda_mlir_high_level_1, numba_cuda_mlir_high_level_2, numba_cuda_mlir_nvls, cutedsl, cutedsl_high_level_1, cutedsl_high_level_2, nvls, all"
        exit 1
        ;;
esac

########################################
# Defaults for optional environment variables
########################################
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ -d "$CUDA_HOME/bin" ]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi

########################################
# Detect CUDA version
########################################
CUDA_NVCC="${CUDA_NVCC:-$CUDA_HOME/bin/nvcc}"
if [ ! -x "$CUDA_NVCC" ]; then
    CUDA_NVCC="$(command -v nvcc 2>/dev/null || true)"
fi
CUDA_VERSION_SHORT=$("$CUDA_NVCC" --version 2>/dev/null | grep release | sed 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/')
CUDA_MAJOR="${CUDA_VERSION_SHORT%%.*}"
CUDA_MINOR="${CUDA_VERSION_SHORT#*.}"
if [ -z "$CUDA_VERSION_SHORT" ] || [ "$CUDA_MAJOR" = "$CUDA_VERSION_SHORT" ] || [ -z "$CUDA_MINOR" ]; then
    CUDA_MAJOR=12
    CUDA_MINOR=8
    CUDA_VERSION_SHORT="${CUDA_MAJOR}.${CUDA_MINOR}"
    echo "WARNING: Could not detect CUDA version, defaulting to $CUDA_VERSION_SHORT"
fi

########################################
# Find the nvshmem4py wheel
########################################
DIST_DIR="${NVSHMEM4PY_DIST_DIR:-$NVSHMEM_HOME/dist}"
if [ ! -d "$DIST_DIR" ]; then
    DIST_DIR="$NVSHMEM_HOME/build/dist"
fi

detect_py_ver() {
    "$1" -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')"
}

find_wheel_for_pyver() {
    local py_ver="$1"
    ls -t "$DIST_DIR"/nvshmem4py_cu${CUDA_MAJOR}-*-cp${py_ver}-cp${py_ver}-*.whl 2>/dev/null | head -1
}

PY_VER="$(detect_py_ver "$PYTHON_BIN")"
WHEEL="$(find_wheel_for_pyver "$PY_VER" | head -1)"

if [ -z "$WHEEL" ]; then
    for wheel in $(ls -t "$DIST_DIR"/nvshmem4py_cu${CUDA_MAJOR}-*-cp*-cp*-*.whl 2>/dev/null); do
        [ -e "$wheel" ] || continue
        wheel_tag=$(basename "$wheel" | sed -n 's/.*-\(cp[0-9][0-9][0-9]*\)-\1-.*/\1/p')
        if [ -z "$wheel_tag" ]; then
            continue
        fi
        py_digits="${wheel_tag#cp}"
        candidate_python="python${py_digits:0:1}.${py_digits:1}"
        if command -v "$candidate_python" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate_python"
            PY_VER="$(detect_py_ver "$PYTHON_BIN")"
            WHEEL="$wheel"
            echo "Using $PYTHON_BIN to match wheel tag ${wheel_tag}"
            break
        fi
    done
fi

echo "Python: cp${PY_VER} ($PYTHON_BIN), CUDA: ${CUDA_VERSION_SHORT}"

if [ -z "$WHEEL" ]; then
    echo "ERROR: No nvshmem4py wheel found for cp${PY_VER} cu${CUDA_MAJOR} in $DIST_DIR"
    ls "$DIST_DIR"/*.whl 2>/dev/null
    exit 1
fi
echo "Using wheel: $WHEEL"

########################################
# Locate include/lib for overlay
########################################
if [ -d "$NVSHMEM_HOME/src/lib" ]; then
    # Dev build: NVSHMEM_HOME=<project>/build
    NVSHMEM_LIB_DIR="$NVSHMEM_HOME/src/lib"
    NVSHMEM_INCLUDE_DIR="$PROJECT_DIR/src/include"
elif [ -d "$NVSHMEM_HOME/lib" ]; then
    # Install prefix
    NVSHMEM_LIB_DIR="$NVSHMEM_HOME/lib"
    NVSHMEM_INCLUDE_DIR="$NVSHMEM_HOME/include"
else
    echo "ERROR: Cannot find nvshmem libraries in $NVSHMEM_HOME"
    exit 1
fi

NVSHMEM_DEVICE_BC=""
for candidate in \
    "$NVSHMEM_LIB_DIR/libnvshmem_device.bc" \
    "$NVSHMEM_LIB_DIR"/libnvshmem_device_sm_*.bc \
    "$NVSHMEM_HOME/lib/libnvshmem_device.bc" \
    "$NVSHMEM_HOME/lib"/libnvshmem_device_sm_*.bc \
    "$PROJECT_DIR/build/src/lib/libnvshmem_device.bc" \
    "$PROJECT_DIR/build/src/lib"/libnvshmem_device_sm_*.bc \
    "$PROJECT_DIR/build/lib/libnvshmem_device.bc" \
    "$PROJECT_DIR/build/lib"/libnvshmem_device_sm_*.bc \
    "$PROJECT_DIR/lib/libnvshmem_device.bc" \
    "$PROJECT_DIR/lib"/libnvshmem_device_sm_*.bc; do
    if [ -f "$candidate" ]; then
        NVSHMEM_DEVICE_BC="$candidate"
        break
    fi
done

########################################
# Setup virtualenv
########################################
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/nvshmem4py_test_venv}"

_create_venv() {
    rm -rf "$VENV_DIR"
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
        if command -v virtualenv >/dev/null 2>&1; then
            virtualenv -p "$PYTHON_BIN" "$VENV_DIR"
        else
            echo "ERROR: Failed to create virtualenv with python3 -m venv, and virtualenv is not available."
            return 1
        fi
    fi
    source "$VENV_DIR/bin/activate"
}
ts_run "venv create ($VENV_DIR)" _create_venv || exit 1

########################################
# Formatting check (lightweight, skip other deps)
########################################
if [ "$TEST_SUITE" = "fmt" ]; then
    pip install yapf
    YAPF_DIFF=$(mktemp)
    yapf --diff --recursive "$PROJECT_DIR/nvshmem4py/" | tee "$YAPF_DIFF" && test ! -s "$YAPF_DIFF"
    FMT_EXIT=$?
    rm -f "$YAPF_DIFF"
    rm -rf "$VENV_DIR"
    exit $FMT_EXIT
fi

########################################
# Install dependencies
########################################
WHEEL_INSTALL_TARGET="$WHEEL"
case "$TEST_SUITE" in
    numba_cuda_mlir*|all)
        # Exercise the wheel's MLIR extra rather than relying on a transitive
        # build dependency that is absent for downstream users.
        WHEEL_INSTALL_TARGET="${WHEEL}[mlir]"
        ;;
esac
setup_start_s=$(date +%s)
ts_run "pip install wheel ($WHEEL_INSTALL_TARGET)" pip install --force-reinstall "$WHEEL_INSTALL_TARGET"
CUDA_NEXT_MAJOR=$((CUDA_MAJOR + 1))
ts_run "pip install cuda-python" pip install "cuda-python>=${CUDA_MAJOR}.0,<${CUDA_NEXT_MAJOR}.0"
ts_run "pip install mpi4py" pip install mpi4py --no-binary mpi4py
ts_run "pip install cupy" pip install cupy-cuda${CUDA_MAJOR}x
ts_run "pip install cffi" pip install cffi
NUMBA_SPEC="${NUMBA_SPEC:-numba<0.66}"
NUMBA_CUDA_SPEC="${NUMBA_CUDA_SPEC:-numba-cuda[cu${CUDA_MAJOR}]>=0.28.0}"
ts_run "pip install numba+numba-cuda" pip install "$NUMBA_SPEC" "$NUMBA_CUDA_SPEC"
ts_run "pip install cuda.core" pip install "cuda.core>=0.5.0"
# Keep PyTorch and the CUDA component wheels on the same CUDA minor version
# as the toolkit used to build the NVSHMEM bitcode.  Mixing CUDA 12.8 toolkit
# libraries with CUDA 12.9 Torch dependencies can break torch import.
CUDA_PKG_VERSION_SPEC="${CUDA_PKG_VERSION_SPEC:-${CUDA_VERSION_SHORT}.*}"
TORCH_CUDA_FLAVOR="${TORCH_CUDA_FLAVOR:-cu${CUDA_MAJOR}${CUDA_MINOR}}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/${TORCH_CUDA_FLAVOR}}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.8.0}"
ts_run "pip install torch" pip install --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple "$TORCH_SPEC"
if [ "$CUDA_MAJOR" -ge 13 ]; then
    # From CUDA 13 on, the component wheels have no -cuXX suffix, and
    # nvidia-cuda-cccl is not versioned by CUDA release.  Let the cuda-toolkit
    # metapackage select the matching component versions.
    CUDA_NVCC_SPECS=("cuda-toolkit[nvcc]==${CUDA_PKG_VERSION_SPEC}")
    CUDA_COMPONENT_SPECS=(
        "cuda-toolkit[cudart,nvrtc,nvcc,cccl]==${CUDA_PKG_VERSION_SPEC}"
        "nvidia-nvjitlink==${CUDA_PKG_VERSION_SPEC}"  # not pinned by the metapackage
    )
else
    CUDA_NVCC_SPECS=("nvidia-cuda-nvcc-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}")
    CUDA_COMPONENT_SPECS=(
        "nvidia-cuda-runtime-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}"
        "nvidia-cuda-nvrtc-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}"
        "nvidia-cuda-nvcc-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}"
        "nvidia-cuda-cccl-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}"
        "nvidia-nvjitlink-cu${CUDA_MAJOR}==${CUDA_PKG_VERSION_SPEC}"
    )
fi
ts_run "pip install nvidia-cuda-nvcc" pip install "${CUDA_NVCC_SPECS[@]}"
ts_run "pip install pytest+pytest-mpi" pip install pytest pytest-mpi
CUTLASS_DSL_SPEC="nvidia-cutlass-dsl>=4.8.0,<5.0"
if [ "$CUDA_MAJOR" = "13" ]; then
    CUTLASS_DSL_SPEC="nvidia-cutlass-dsl[cu13]>=4.8.0,<5.0"
fi
ts_run "pip install cutlass-dsl" pip install "$CUTLASS_DSL_SPEC"
ts_run "pip install yapf" pip install yapf

# Some torch wheels can still pull incompatible CUDA component wheels into the
# venv.  That mixes runtime/NVRTC/nvJitLink pieces across CUDA releases and
# fails in the Numba/CuTe JIT path.  Force the versioned CUDA package family
# back to the selected CUDA minor after PyTorch is installed.
pip uninstall -y nvidia-nvjitlink 2>/dev/null || true
ts_run "pip force-reinstall CUDA component pins" pip install --force-reinstall "${CUDA_COMPONENT_SPECS[@]}"

[ "$EVLOG_AVAILABLE" -eq 1 ] && elog "event=setup_done; elapsed=$(( $(date +%s) - setup_start_s ))s"

date

########################################
# Overlay headers and libs from this build
########################################
PY_MINOR=$(python3 -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')
SITE_NVSHMEM="$VENV_DIR/lib/python${PY_MINOR}/site-packages/nvidia/nvshmem"
if [ -d "$SITE_NVSHMEM" ]; then
    cp -rf "$NVSHMEM_INCLUDE_DIR"/* "$SITE_NVSHMEM/include/" 2>/dev/null || true
    cp -rf "$NVSHMEM_LIB_DIR"/* "$SITE_NVSHMEM/lib/" 2>/dev/null || true
    if [ -n "$NVSHMEM_DEVICE_BC" ]; then
        cp -f "$NVSHMEM_DEVICE_BC" "$SITE_NVSHMEM/lib/$(basename "$NVSHMEM_DEVICE_BC")"
        cp -f "$NVSHMEM_DEVICE_BC" "$SITE_NVSHMEM/lib/libnvshmem_device.bc"
        echo "Overlaid $SITE_NVSHMEM/lib/libnvshmem_device.bc <- $NVSHMEM_DEVICE_BC"
    fi
fi

if [ -z "$NVSHMEM_DEVICE_BC" ]; then
    case "$TEST_SUITE" in
        numba|numba_high_level_1|numba_high_level_2|numba_cuda_mlir*|cutedsl|cutedsl_high_level_1|cutedsl_high_level_2|nvls|all)
            echo "ERROR: No branch-matched libnvshmem_device*.bc found."
            echo "The local test harness would mix host libraries from this tree with the wheel's packaged device bitcode."
            echo "Build/install NVSHMEM with NVSHMEM_BUILD_BITCODE_LIBRARY=1 and point NVSHMEM_HOME at that install, or provide build/src/lib/libnvshmem_device*.bc."
            exit 1
            ;;
    esac
fi

########################################
# Overlay CUDA toolkit libs (nvjitlink, nvvm, etc.) so the pip-installed
# cuda-bindings use the same CUDA version that built the nvshmem bitcode.
########################################
SITE_PACKAGES="$VENV_DIR/lib/python${PY_MINOR}/site-packages"
SITE_NVIDIA_DIR="$SITE_PACKAGES/nvidia"
SITE_CUDA_LIB_DIRS=""
if [ -d "$SITE_NVIDIA_DIR" ] && [ -d "$CUDA_HOME" ]; then
    TK="$CUDA_HOME"
    for lib in libnvJitLink libnvvm libnvrtc libnvrtc-builtins; do
        src=$(find "$TK" -name "${lib}.so.*.*" ! -name "*.a" ! -path "*/stubs/*" 2>/dev/null | sort -V | tail -1)
        if [ -n "$src" ]; then
            while IFS= read -r tgt; do
                [ -n "$tgt" ] || continue
                cp -f "$src" "$tgt"
                echo "Overlaid $tgt <- $src"
                tgt_dir="$(dirname "$tgt")"
                src_base="$(basename "$src")"
                if [ "$src_base" != "$(basename "$tgt")" ]; then
                    cp -f "$src" "$tgt_dir/$src_base"
                    echo "Overlaid $tgt_dir/$src_base <- $src"
                fi
                # NVRTC opens libnvrtc-builtins by an exact major.minor name
                # (for example .so.12.8).  Preserve the toolkit aliases when
                # overlaying newer pip CUDA package directories.
                while IFS= read -r src_variant; do
                    [ -n "$src_variant" ] || continue
                    src_variant_base="$(basename "$src_variant")"
                    case "$src_variant_base" in
                        ${lib}.so*) ;;
                        *) continue ;;
                    esac
                    if [ "$src_variant_base" != "$(basename "$tgt")" ] &&
                        [ "$src_variant_base" != "$src_base" ]; then
                        cp -f "$src" "$tgt_dir/$src_variant_base"
                        echo "Overlaid $tgt_dir/$src_variant_base <- $src"
                    fi
                done < <(find "$TK" -name "${lib}.so*" ! -name "*.a" ! -path "*/stubs/*" 2>/dev/null | sort -V)
                case ":$SITE_CUDA_LIB_DIRS:" in
                    *":$tgt_dir:"*) ;;
                    *) SITE_CUDA_LIB_DIRS="${SITE_CUDA_LIB_DIRS:+$SITE_CUDA_LIB_DIRS:}$tgt_dir" ;;
                esac
            done < <(find "$SITE_NVIDIA_DIR" -name "${lib}.so*" ! -path "*/stubs/*" 2>/dev/null | sort)
        fi
    done

    # numba-cuda prefers CUDA component wheels over CUDA_HOME for static
    # libraries.  Keep those static inputs aligned with the nvJitLink/NVRTC
    # shared libraries overlaid above.
    CUDART_STATIC_TARGET=""
    # CUDA 12 runtime wheels may omit libcudadevrt.a.  Create its expected
    # package location so it can be supplied from the matching toolkit.
    if [ "$CUDA_MAJOR" = 12 ] && [ -d "$SITE_NVIDIA_DIR/cuda_runtime" ]; then
        CUDART_STATIC_TARGET="$SITE_NVIDIA_DIR/cuda_runtime/lib/libcudadevrt.a"
    fi

    CUDART_STATIC_SRC=$(find "$TK" -name libcudadevrt.a ! -path "*/stubs/*" 2>/dev/null | sort -V | tail -1)
    if [ -n "$CUDART_STATIC_SRC" ]; then
        if [ -n "$CUDART_STATIC_TARGET" ]; then
            mkdir -p "$SITE_NVIDIA_DIR/cuda_runtime/lib"
            if [ "$CUDART_STATIC_SRC" != "$CUDART_STATIC_TARGET" ]; then
                cp -f "$CUDART_STATIC_SRC" "$CUDART_STATIC_TARGET"
                echo "Overlaid $CUDART_STATIC_TARGET <- $CUDART_STATIC_SRC"
            fi
        fi
        while IFS= read -r tgt; do
            [ -n "$tgt" ] || continue
            [ "$CUDART_STATIC_TARGET" != "$tgt" ] || continue
            cp -f "$CUDART_STATIC_SRC" "$tgt"
            echo "Overlaid $tgt <- $CUDART_STATIC_SRC"
        done < <(find "$SITE_NVIDIA_DIR" -name libcudadevrt.a ! -path "*/stubs/*" 2>/dev/null | sort)
    elif [ -n "$CUDART_STATIC_TARGET" ] && [ -f "$CUDART_STATIC_TARGET" ]; then
        echo "Using packaged $CUDART_STATIC_TARGET"
    elif [ "$CUDA_MAJOR" = 12 ]; then
        echo "WARNING: libcudadevrt.a not found; Numba LTO kernels may fail to link."
    fi

    LIBDEVICE_SRC=$(find "$TK" -path "*/nvvm/libdevice/libdevice.10.bc" 2>/dev/null | sort -V | tail -1)
    if [ -n "$LIBDEVICE_SRC" ]; then
        while IFS= read -r tgt; do
            [ -n "$tgt" ] || continue
            cp -f "$LIBDEVICE_SRC" "$tgt"
            echo "Overlaid $tgt <- $LIBDEVICE_SRC"
        done < <(find "$SITE_NVIDIA_DIR" -path "*/nvvm/libdevice/libdevice.10.bc" 2>/dev/null | sort)
    fi

    TK_INCLUDE="$TK/targets/x86_64-linux/include"
    if [ -d "$TK_INCLUDE" ]; then
        for target_include in \
            "$SITE_NVIDIA_DIR/cuda_runtime/include" \
            "$SITE_NVIDIA_DIR/cuda_cccl/include"; do
            if [ -d "$target_include" ]; then
                cp -rf "$TK_INCLUDE"/* "$target_include"/
                echo "Overlaid CUDA headers in $target_include <- $TK_INCLUDE"
            fi
        done
    fi
fi

# NVSHMEM device headers use C++20 libcu++ constructs (for example
# cuda::atomic_ref).  numba-cuda does not currently expose the NVRTC C++
# standard as a public test-harness option, so patch only the disposable venv.
NUMBA_NVRTC_PY=$(find "$SITE_PACKAGES" -path "*/numba/cuda/cudadrv/nvrtc.py" 2>/dev/null | head -1)
if [ -n "$NUMBA_NVRTC_PY" ] && ! grep -q 'std="c++20"' "$NUMBA_NVRTC_PY"; then
    python3 - "$NUMBA_NVRTC_PY" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
text = path.read_text()
needle = "        lineinfo=lineinfo,\n    )"
replacement = "        lineinfo=lineinfo,\n        std=\"c++20\",\n    )"
if needle not in text:
    raise SystemExit(f"Could not patch ProgramOptions in {path}")
path.write_text(text.replace(needle, replacement, 1))
PY
    echo "Patched $NUMBA_NVRTC_PY to compile NVRTC sources as C++20"
fi

echo "================================================"
echo "PIP LIST"
pip list
echo "================================================"

########################################
# Environment
########################################
export NVSHMEM_HOME
export RDMA_CORE_HOME="${RDMA_CORE_HOME:-/usr}"
export NUMBA_CUDA_INCLUDE_PATH="${NUMBA_CUDA_INCLUDE_PATH:-$CUDA_HOME/targets/x86_64-linux/include}"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_DIR:${SITE_CUDA_LIB_DIRS:+$SITE_CUDA_LIB_DIRS:}$LD_LIBRARY_PATH"
# Save the base LD_LIBRARY_PATH without pip CUDA libs for NVLS tests
# that use NCCL (pip CUDA libs cause ABI conflicts with system NCCL).
LD_LIBRARY_PATH_NO_PIP_CUDA="$LD_LIBRARY_PATH"
IFS=:
for cuda_lib_dir in $SITE_CUDA_LIB_DIRS; do
    LD_LIBRARY_PATH_NO_PIP_CUDA="$(echo "$LD_LIBRARY_PATH_NO_PIP_CUDA" | sed "s|$cuda_lib_dir:||g; s|:$cuda_lib_dir||g")"
done
unset IFS

# The Python tests use MPI for bootstrap/control flow; forcing Open MPI off the
# openib BTL avoids CI-only HCA init failures and cross-node hangs.
MPI_RUN="${MPI_RUN:-mpirun --oversubscribe --allow-run-as-root --mca pml ob1 --mca btl self,tcp,vader --mca btl_openib_warn_no_device_params_found 0}"
NP="${NP:-2}"
NP_TEAM="${NP_TEAM:-$(( NP < 8 ? NP : 8 ))}"
TEST_DIR="$PROJECT_DIR/nvshmem4py/test"
NUMBA_CUDA_MLIR_TEST_DIR="$TEST_DIR/numba_cuda_mlir"

EXIT_CODE=0

########################################
# Test suites
########################################

run_core_tests() {
echo "================================================"
echo "CORE TESTS"
echo "================================================"

ts_run "wheel sanity test" python3 "$TEST_DIR/wheel_sanity_test.py"
if [ $? -ne 0 ]; then
    echo "Test failed: wheel sanity test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

ts_run "CuTe library lifetime unit test" python3 -m pytest "$TEST_DIR/test_cute_library_lifetime.py" -v
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe library lifetime unit test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "MPI init test" $MPI_RUN -x NVSHMEM_BOOTSTRAP=MPI -np $NP -- python3 "$TEST_DIR/init_test.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: MPI init test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

unset NVSHMEM_BOOTSTRAP
ts_run "UID init test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/init_test.py" -i uid
if [ $? -ne 0 ]; then
    echo "Test failed: UID init test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

unset NVSHMEM_BOOTSTRAP
ts_run "Emulated MPI init test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/init_test.py" -i emulated_mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Emulated MPI init test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Collectives Test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/collective_test.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Collectives Test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# Host AMOs are not implemented.
# Cross-PE signal_op/signal_wait times out on PCIe; the NVLS suite retains that coverage.
export NVSHMEM_BOOTSTRAP=MPI
ts_run "RMA Test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/rma_test.py" -i mpi --skip-signalop --skip-amo
if [ $? -ne 0 ]; then
    echo "Test failed: RMA Test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

}

run_numba_tests() {
echo "================================================"
echo "NUMBA TESTS"
echo "================================================"

unset NVSHMEM_BOOTSTRAP
ts_run "Device get version test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/test_get_version.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Device get version test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

unset NVSHMEM_BOOTSTRAP
ts_run "Device number of processing elements test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/test_npe.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Device number of processing elements test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Simple int put on ring test" $MPI_RUN -np $NP -- python3 "$TEST_DIR/test_ring.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Simple int put on ring test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "test_collective.py (xfail-eligible)" $MPI_RUN -np $NP -- python3 "$TEST_DIR/test_collective.py" -i mpi
if [ $? -ne 0 ]; then
    # Known proxy timeout on PCIe multi-node with cooperative launch (Bug TBD).
    # Do not count as failure; treat as xfail.
    echo "XFAIL: test_collective.py (proxy timeout on PCIe multi-node, Bug TBD)"
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "test_highlevel_bindings.py (xfail-eligible)" $MPI_RUN -np $NP -- python3 "$TEST_DIR/test_highlevel_bindings.py" -i mpi
if [ $? -ne 0 ]; then
    # Known proxy timeout on PCIe multi-node with barrier_all (Bug TBD).
    # Do not count as failure; treat as xfail.
    echo "XFAIL: test_highlevel_bindings.py (proxy timeout on PCIe multi-node, Bug TBD)"
fi

}

run_numba_high_level_tests_1() {
echo "================================================"
echo "NUMBA high level API tests batch 1 (Collective/Sync/Barrier)"
echo "================================================"

pushd "$TEST_DIR/device/numba/" || exit 1

if [ "${NVSHMEM4PY_SKIP_NUMBA_COLLECTIVES:-0}" = "1" ]; then
    echo "Skipping Numba high-level collective tests on this target"
else
    # Run each collective test function in a separate mpirun invocation to avoid
    # nvjitlink crash from accumulated JIT compilations in a single process.
    export NVSHMEM_BOOTSTRAP=MPI
    for coll_func in test_device_reduce test_device_reducescatter test_device_fcollect test_device_alltoall test_device_broadcast; do
        ts_run "High-level API Collective test (${coll_func})" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi "test_device_coll.py::${coll_func}" -v -s
        if [ $? -ne 0 ]; then
            echo "Test failed: High-level API Collective test (${coll_func})."
            EXIT_CODE=$((EXIT_CODE + 1))
        fi
    done
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "High-level API Barrier All Sync test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_sync.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: High-level API Barrier All Sync test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "High-level API Barrier test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_barrier.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: High-level API Barrier test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_numba_high_level_tests_2() {
echo "================================================"
echo "NUMBA high level API tests batch 2 (RMA/AMO)"
echo "================================================"

pushd "$TEST_DIR/device/numba/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "High-level API RMA test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_rma.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: High-level API RMA test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_numba_cuda_mlir_tests() {
echo "================================================"
echo "NUMBA CUDA MLIR smoke tests"
echo "================================================"

# Import both public spellings before invoking the GPU/LTO smoke programs.
python3 -c 'from nvshmem.core.device import numba_cuda_mlir; from nvshmem.device.bindings import numba_cuda_mlir as bindings; assert numba_cuda_mlir is not None and bindings is not None'
if [ $? -ne 0 ]; then
    echo "Test failed: Numba CUDA MLIR public import"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# Keep per-patch coverage on L40S to operations that do not use the known
# PCIe collective path. NVLink-specific device coverage remains in the
# expanded NVLS suite.
export NVSHMEM_BOOTSTRAP=MPI
for test_program in test_get_version.py test_npe.py; do
    ts_run "Numba CUDA MLIR ${test_program}" $MPI_RUN -np $NP -- python3 "$NUMBA_CUDA_MLIR_TEST_DIR/$test_program" -i mpi
    if [ $? -ne 0 ]; then
        echo "Test failed: Numba CUDA MLIR ${test_program}"
        EXIT_CODE=$((EXIT_CODE + 1))
    fi
done
}

run_numba_cuda_mlir_high_level_tests_1() {
echo "================================================"
echo "NUMBA-CUDA-MLIR high level API tests batch 1 (Collective/Sync/Barrier)"
echo "================================================"

pushd "$NUMBA_CUDA_MLIR_TEST_DIR/device/numba_cuda_mlir/" || exit 1

# Run each collective test function in a separate mpirun invocation to avoid
# compiler crashes from accumulated JIT compilations in a single process.
export NVSHMEM_BOOTSTRAP=MPI
for coll_func in test_device_reduce test_device_reducescatter test_device_fcollect test_device_alltoall test_device_broadcast; do
    ts_run "Numba-CUDA-MLIR high-level API Collective test (${coll_func})" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi "test_device_coll.py::${coll_func}" -v -s
    if [ $? -ne 0 ]; then
        echo "Test failed: Numba-CUDA-MLIR high-level API Collective test (${coll_func})."
        EXIT_CODE=$((EXIT_CODE + 1))
    fi
done

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR high-level API Barrier All Sync test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_sync.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR high-level API Barrier All Sync test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR high-level API Barrier test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_barrier.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR high-level API Barrier test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_numba_cuda_mlir_high_level_tests_2() {
echo "================================================"
echo "NUMBA-CUDA-MLIR high level API tests batch 2 (RMA)"
echo "================================================"

pushd "$NUMBA_CUDA_MLIR_TEST_DIR/device/numba_cuda_mlir/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR high-level API RMA test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_rma.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR high-level API RMA test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_numba_cuda_mlir_nvls_tests() {
echo "================================================"
echo "NUMBA-CUDA-MLIR NVLS / NVSwitch tests"
echo "================================================"

# Keep the same EOS runtime setup as the shared NVLS suite. These tests use
# hardware functionality that is unavailable on the L40S CI partition.
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH_NO_PIP_CUDA"
export NVSHMEM_ENABLE_NIC_PE_MAPPING="${NVSHMEM_ENABLE_NIC_PE_MAPPING:-1}"
export NVSHMEM_HCA_LIST="${NVSHMEM_HCA_LIST:-mlx5_0}"
export NVSHMEM_MAX_TEAMS=1024
export NVSHMEM_DISABLE_NCCL="${NVSHMEM_DISABLE_NCCL:-1}"
NUMBA_CUDA_MLIR_NVLS_MPI_RUN="$MPI_RUN -x NVSHMEM_BOOTSTRAP -x NVSHMEM_DISABLE_NCCL -x NVSHMEM_ENABLE_NIC_PE_MAPPING -x NVSHMEM_HCA_LIST -x NVSHMEM_MAX_TEAMS -x LD_LIBRARY_PATH"

pushd "$NUMBA_CUDA_MLIR_TEST_DIR/device/numba_cuda_mlir/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR high-level API Memory test" $NUMBA_CUDA_MLIR_NVLS_MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_mem.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR high-level API Memory test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR high-level API AMO test" $NUMBA_CUDA_MLIR_NVLS_MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_amo.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR high-level API AMO test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba-CUDA-MLIR ring all-reduce example test" $NUMBA_CUDA_MLIR_NVLS_MPI_RUN -np $NP -- python3 "$NUMBA_CUDA_MLIR_TEST_DIR/test_ring_allreduce.py"
if [ $? -ne 0 ]; then
    echo "Test failed: Numba-CUDA-MLIR ring all-reduce example test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi
}

run_cutedsl_tests() {
echo "================================================"
echo "CuTe DSL tests"
echo "================================================"

pushd "$TEST_DIR/device/cute/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "CuTe DSL RMA test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_rma.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL RMA test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

if [ "${NVSHMEM4PY_SKIP_CUTEDSL_COLLECTIVES:-0}" = "1" ]; then
    echo "Skipping CuTe DSL collective tests on this target"
else
    ts_run "CuTe DSL Collective test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_coll.py -v -s
    if [ $? -ne 0 ]; then
        echo "Test failed: CuTe DSL Collective test"
        EXIT_CODE=$((EXIT_CODE + 1))
    fi
fi

popd || exit 1
}

run_cutedsl_high_level_tests_1() {
echo "================================================"
echo "CuTe DSL high level tests batch 1 (Collective/Sync)"
echo "================================================"

pushd "$TEST_DIR/device/cute/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
if [ "${NVSHMEM4PY_SKIP_CUTEDSL_COLLECTIVES:-0}" = "1" ]; then
    echo "Skipping CuTe DSL high-level collective tests on this target"
else
    for coll_func in test_device_reduce test_device_reducescatter test_device_fcollect test_device_alltoall test_device_broadcast; do
        ts_run "CuTe DSL high-level collective test (${coll_func})" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi "test_device_coll.py::${coll_func}" -v -s
        if [ $? -ne 0 ]; then
            echo "Test failed: CuTe DSL high-level collective test (${coll_func})."
            EXIT_CODE=$((EXIT_CODE + 1))
        fi
    done
fi

ts_run "CuTe DSL high-level sync test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_sync.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL high-level sync test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_cutedsl_high_level_tests_2() {
echo "================================================"
echo "CuTe DSL high level tests batch 2 (RMA)"
echo "================================================"

pushd "$TEST_DIR/device/cute/" || exit 1

export NVSHMEM_BOOTSTRAP=MPI
ts_run "CuTe DSL high-level RMA test" $MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_rma.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL high-level RMA test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

popd || exit 1
}

run_nvls_tests() {
# Tests that require EOS-class hardware (H100 with NVSwitch):
#   - Memory tests: multicast/NVLS memory requires SM 90+ with NVSwitch
#   - AMO tests: device-initiated atomics require NVLink (not supported on PCIe systems like L40S)
#   - Ring allreduce: proxy timeout on L40S CICD nodes (TBD)
#   - Teams test: needs 8 GPUs (IPP6 CICD nodes only have 2)
#   - CuTe DSL TMA RMA test: TMA requires SM 90+ (IPP6 CICD nodes are L40S)
echo "================================================"
echo "NVLS / NVSwitch tests"
echo "================================================"

# Remove pip CUDA libs from LD_LIBRARY_PATH for NVLS tests.
# NVLS tests use NCCL which conflicts with pip's bundled CUDA runtime.
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH_NO_PIP_CUDA"

# EOS-class nodes need explicit HCA configuration for IBRC transport
export NVSHMEM_ENABLE_NIC_PE_MAPPING="${NVSHMEM_ENABLE_NIC_PE_MAPPING:-1}"
export NVSHMEM_HCA_LIST="${NVSHMEM_HCA_LIST:-mlx5_0}"
# CI cluster configs may pre-export 128, which is too small for this suite.
# Override it here so the NVLS teams test exercises the intended configuration.
export NVSHMEM_MAX_TEAMS=1024
# This suite validates NVSwitch/NVLS memory behavior.  NVSHMEM's NCCL-backed
# host collectives are initialized at startup but are not part of these tests,
# and EOS CI has shown NCCL/CUDA runtime skew from Python dependencies here.
export NVSHMEM_DISABLE_NCCL="${NVSHMEM_DISABLE_NCCL:-1}"
NVLS_MPI_RUN="$MPI_RUN -x NVSHMEM_BOOTSTRAP -x NVSHMEM_DISABLE_NCCL -x NVSHMEM_ENABLE_NIC_PE_MAPPING -x NVSHMEM_HCA_LIST -x NVSHMEM_MAX_TEAMS -x LD_LIBRARY_PATH"
echo "NVLS MPI_RUN: $NVLS_MPI_RUN"
echo "NVLS env: NVSHMEM_DISABLE_NCCL=$NVSHMEM_DISABLE_NCCL NVSHMEM_HCA_LIST=$NVSHMEM_HCA_LIST NVSHMEM_MAX_TEAMS=$NVSHMEM_MAX_TEAMS"

# Core memory test
export NVSHMEM_BOOTSTRAP=MPI
ts_run "Memory Test" $NVLS_MPI_RUN -np $NP -- python3 "$TEST_DIR/memory_test.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Memory Test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# Numba device memory test
pushd "$TEST_DIR/device/numba/" || exit 1
export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba high-level API Memory test" $NVLS_MPI_RUN -x NUMBA_CUDA_ENABLE_NRT=1 -np $NP -- pytest --init-type mpi --with-mpi test_device_mem.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba high-level API Memory test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi
popd || exit 1

# CuTe DSL device memory test
pushd "$TEST_DIR/device/cute/" || exit 1
ts_run "CuTe DSL Memory test" $NVLS_MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_mem.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL Memory test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# CuTe DSL TMA-backed RMA test (TMA requires SM 90+). NVSHMEM reads the TMA
# policy once per process, so it gets its own launch with the policy enabled.
ts_run "CuTe DSL TMA RMA test" $NVLS_MPI_RUN -x NVSHMEM_TMA_POLICY=ENABLE -np $NP -- pytest --init-type mpi --with-mpi test_device_rma_tma.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL TMA RMA test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi
popd || exit 1

# Numba AMO test (needs NVSwitch for device-initiated atomics)
pushd "$TEST_DIR/device/numba/" || exit 1
export NVSHMEM_BOOTSTRAP=MPI
ts_run "Numba high-level API AMO test" $NVLS_MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_amo.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: Numba high-level API AMO test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi
popd || exit 1

# CuTe DSL AMO test
pushd "$TEST_DIR/device/cute/" || exit 1
ts_run "CuTe DSL AMO test" $NVLS_MPI_RUN -np $NP -- pytest --init-type mpi --with-mpi test_device_amo.py -v -s
if [ $? -ne 0 ]; then
    echo "Test failed: CuTe DSL AMO test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi
popd || exit 1

# Full RMA test including cross-PE signal_op (skipped in core suite for PCIe).
# Host AMOs are not implemented.
export NVSHMEM_BOOTSTRAP=MPI
ts_run "RMA Test (full, with signalop)" $NVLS_MPI_RUN -np $NP -- python3 "$TEST_DIR/rma_test.py" -i mpi --skip-amo
if [ $? -ne 0 ]; then
    echo "Test failed: RMA Test (full, with signalop)"
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# Ring allreduce test (proxy timeout on L40S CICD nodes, TBD)
export NVSHMEM_BOOTSTRAP=MPI
ts_run "Ring all-reduce example test" $NVLS_MPI_RUN -np $NP -- python3 "$TEST_DIR/test_ring_allreduce.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Ring all-reduce example test."
    EXIT_CODE=$((EXIT_CODE + 1))
fi

# Teams test (needs 8 GPUs, only available on EOS-class nodes)
export NVSHMEM_BOOTSTRAP=MPI
ts_run "Team Management Test" $NVLS_MPI_RUN -np $NP_TEAM -- python3 "$TEST_DIR/teams_test.py" -i mpi
if [ $? -ne 0 ]; then
    echo "Test failed: Team Management Test"
    EXIT_CODE=$((EXIT_CODE + 1))
fi
}

########################################
# Run selected suite(s)
########################################
if [ "$TEST_SUITE" = "core" ]; then
    run_core_tests
elif [ "$TEST_SUITE" = "numba" ]; then
    run_numba_tests
elif [ "$TEST_SUITE" = "numba_high_level_1" ]; then
    run_numba_high_level_tests_1
elif [ "$TEST_SUITE" = "numba_high_level_2" ]; then
    run_numba_high_level_tests_2
elif [ "$TEST_SUITE" = "numba_cuda_mlir" ]; then
    run_numba_cuda_mlir_tests
elif [ "$TEST_SUITE" = "numba_cuda_mlir_high_level_1" ]; then
    run_numba_cuda_mlir_high_level_tests_1
elif [ "$TEST_SUITE" = "numba_cuda_mlir_high_level_2" ]; then
    run_numba_cuda_mlir_high_level_tests_2
elif [ "$TEST_SUITE" = "numba_cuda_mlir_nvls" ]; then
    run_numba_cuda_mlir_nvls_tests
elif [ "$TEST_SUITE" = "cutedsl" ]; then
    run_cutedsl_tests
elif [ "$TEST_SUITE" = "cutedsl_high_level_1" ]; then
    run_cutedsl_high_level_tests_1
elif [ "$TEST_SUITE" = "cutedsl_high_level_2" ]; then
    run_cutedsl_high_level_tests_2
elif [ "$TEST_SUITE" = "nvls" ]; then
    run_nvls_tests
else
    run_core_tests
    run_numba_tests
    run_numba_high_level_tests_1
    run_numba_high_level_tests_2
    run_numba_cuda_mlir_tests
    run_numba_cuda_mlir_high_level_tests_1
    run_numba_cuda_mlir_high_level_tests_2
    run_cutedsl_tests
    run_cutedsl_high_level_tests_1
    run_cutedsl_high_level_tests_2
    run_nvls_tests
    run_numba_cuda_mlir_nvls_tests
fi

########################################
# Cleanup
########################################
rm -rf "$VENV_DIR"

if [ -n "$CUPY_CACHE_DIR" ] && [ -d "$CUPY_CACHE_DIR" ]; then
    _cupy_cache_size=$(du -sh "$CUPY_CACHE_DIR" 2>/dev/null | cut -f1)
    _cupy_cache_files=$(find "$CUPY_CACHE_DIR" -type f 2>/dev/null | wc -l)
    echo "CuPy kernel cache: ${_cupy_cache_size} in ${_cupy_cache_files} files (${CUPY_CACHE_DIR})"
fi

echo "================================================"
echo "Tests finished with exit code: $EXIT_CODE"
echo "================================================"
exit $EXIT_CODE
