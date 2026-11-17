# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# This file includes boiler plate code for transforming
# environment variables to CMake variables.
# RULES:
# 1. Options only need an entry here if they are on by default
# 2. Paths only need an entry here if they need a non-empty default

set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

macro(nvshmem_add_default_on_option OPTION_NAME DESCRIPTION)
  if (DEFINED ENV{${OPTION_NAME}})
    set(${OPTION_NAME}_DEFAULT $ENV{${OPTION_NAME}})
  else()
    set(${OPTION_NAME}_DEFAULT ON)
  endif()
  option(${OPTION_NAME} ${DESCRIPTION} ${${OPTION_NAME}_DEFAULT})
  message( "${OPTION_NAME}: ${${OPTION_NAME}}")
endmacro()

macro (nvshmem_add_default_off_option OPTION_NAME DESCRIPTION)
  option(${OPTION_NAME} ${DESCRIPTION} $ENV{${OPTION_NAME}})
  message( "${OPTION_NAME}: ${${OPTION_NAME}}")
endmacro()



macro (nvshmem_add_default_environment_path PATH_NAME DEFAULT_VALUE DESCRIPTION)
if (DEFINED ENV{${PATH_NAME}})
    set(${PATH_NAME}_DEFAULT $ENV{${PATH_NAME}})
  else()
    set(${PATH_NAME}_DEFAULT ${DEFAULT_VALUE})
  endif()
  set(${PATH_NAME} ${${PATH_NAME}_DEFAULT} CACHE PATH ${DESCRIPTION})
  message( "${PATH_NAME}: ${${PATH_NAME}}")
endmacro()

option(NVSHMEM_BUILD_P2P_ONLY
       "Build for P2P-only mode, disabling all remote transports to reduce device register pressure"
       $ENV{NVSHMEM_BUILD_P2P_ONLY})
if (NVSHMEM_BUILD_P2P_ONLY)
  message(STATUS "NVSHMEM_BUILD_P2P_ONLY is ON: forcing all remote transports OFF")
  set(NVSHMEM_IBRC_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_IBGDA_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_IBGDA_SUPPORT_GPUMEM_ONLY OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_GPUNETIO_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_IBDEVX_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_LIBFABRIC_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_STAGED_SUPPORT OFF CACHE BOOL "" FORCE)
  set(NVSHMEM_UCX_SUPPORT OFF CACHE BOOL "" FORCE)
endif()

message( "                                   **NVSHMEM OPTIONS OVERVIEW**                                   \n")
message( "Options set to ON by Default")
message( "___________________________________________________________________________________________________")
message( "\n__BOOTSTRAP__\n")
nvshmem_add_default_on_option(NVSHMEM_MPI_SUPPORT "Enable compilation of the MPI bootstrap and MPI-specific code")

message( "\n__TRANSPORT__\n")
nvshmem_add_default_on_option(NVSHMEM_IBRC_SUPPORT "Enable compilation of the IBRC remote transport")

message( "\n__FUNCTIONALITY__\n")
nvshmem_add_default_on_option(NVSHMEM_USE_GDRCOPY "Enable CPU-mappable GPU-memory paths for remote-transport atomics")
nvshmem_add_default_on_option(NVSHMEM_USE_MLX5DV "Enable directNIC feature")
nvshmem_add_default_on_option(NVSHMEM_NVTX "Enable NVSHMEM NVTX support")
nvshmem_add_default_on_option(NVSHMEM_ENABLE_TRANSPORT_POLICY "Build and install the transport-policy API")

message( "\n__BUILD__\n")
nvshmem_add_default_on_option(NVSHMEM_BUILD_TESTS "Build tests")
nvshmem_add_default_on_option(NVSHMEM_BUILD_EXAMPLES "Build examples")
nvshmem_add_default_off_option(NVSHMEM_BUILD_WITH_CUTLASS "Build with CUTLASS datatypes and examples")
nvshmem_add_default_on_option(NVSHMEM_BUILD_PYTHON_LIB "Builds NVSHMEM4PY Wheels and Python source tarballs")
nvshmem_add_default_on_option(NVSHMEM_BUILD_PYTHON_DEVICE_LIB "Builds NVSHMEM4PY Device Library")
nvshmem_add_default_off_option(NVSHMEM_FORCE_REBUILD_PYTHON_LIB "Force rebuild Python bindings")
nvshmem_add_default_off_option(NVSHMEM_BUILD_LIBS_WHEEL "Build a libs-only Python wheel packaging the NVSHMEM C libraries")
message( "___________________________________________________________________________________________________\n\n")

message( "Options set to OFF by Default")
message( "___________________________________________________________________________________________________")
message( "\n__BOOTSTRAP__\n")
nvshmem_add_default_off_option(NVSHMEM_DEFAULT_PMI2 "Sets PMI2 as the default bootstrap")
nvshmem_add_default_off_option(NVSHMEM_DEFAULT_PMIX "Sets PMIX as the default bootstrap")
nvshmem_add_default_off_option(NVSHMEM_PMIX_SUPPORT "Enable Compilation of the PMIX bootstrap and PMIX specific code")
nvshmem_add_default_off_option(NVSHMEM_SHMEM_SUPPORT "Enable Compilation of the SHMEM bootstrap and SHMEM specific code")

message( "\n__TRANSPORT__\n")
nvshmem_add_default_off_option(NVSHMEM_DEFAULT_UCX "Sets UCX as the default remote transport")
nvshmem_add_default_off_option(NVSHMEM_IBGDA_SUPPORT "Enable compilation of the IBGDA remote transport")
nvshmem_add_default_off_option(NVSHMEM_IBGDA_SUPPORT_GPUMEM_ONLY "Force the IBGDA remote transport to only use GPUMEM.")
nvshmem_add_default_off_option(NVSHMEM_IBDEVX_SUPPORT "Enable compilation of the IBDevX remote transport")
nvshmem_add_default_off_option(NVSHMEM_GPUNETIO_SUPPORT "Enable compilation of the DOCA GPUNetIO remote transport")
nvshmem_add_default_off_option(NVSHMEM_LIBFABRIC_SUPPORT "Enable compilation of the libfabric remote transport")
nvshmem_add_default_off_option(NVSHMEM_UCX_SUPPORT "Enable compilation of the UCX remote transport")
message("NVSHMEM_BUILD_P2P_ONLY: ${NVSHMEM_BUILD_P2P_ONLY}")
nvshmem_add_default_off_option(NVSHMEM_STAGED_SUPPORT "Enable compilation of the staged RDMA remote transport")

message( "\n__FUNCTIONALITY__\n")
nvshmem_add_default_off_option(NVSHMEM_USE_DLMALLOC "Set dlmalloc as the NVSHMEM heap allocation method")
nvshmem_add_default_off_option(NVSHMEM_USE_NCCL "Enable compilation of NVSHMEM NCCL dependent code")
nvshmem_add_default_off_option(NVSHMEM_ENABLE_ALL_DEVICE_INLINING "Inline all device library code")
nvshmem_add_default_off_option(NVSHMEM_GPU_COLL_USE_LDST "Enables Load/Store in NVSHMEM collective operations")
nvshmem_add_default_off_option(NVSHMEM_TIMEOUT_DEVICE_POLLING "Enable timeouts for NVSHMEM device-side polling functions (e.g. wait_until)")
nvshmem_add_default_off_option(NVSHMEM_CFT_HANDLES_SUPPORT "Enable NVSHMEM Logical Endpoint support")
nvshmem_add_default_off_option(NVSHMEM_PRIORITIZE_LOGICAL_ENDPOINT "Prioritize logical endpoint over pointer based P2P for CFT handles")
nvshmem_add_default_off_option(NVSHMEM_FORCE_CFT "Force CFT handles and report unsupported instead of falling back")
if (NVSHMEM_FORCE_CFT AND NOT NVSHMEM_CFT_HANDLES_SUPPORT)
  message(FATAL_ERROR "NVSHMEM_FORCE_CFT requires NVSHMEM_CFT_HANDLES_SUPPORT=ON")
endif()

message( "\n__BUILD__\n")
nvshmem_add_default_off_option(NVSHMEM_DEBUG "Toggles NVSHMEM debug compilation settings")
nvshmem_add_default_off_option(NVSHMEM_DEVEL "Toggles NVSHMEM devel compilation settings")
nvshmem_add_default_off_option(NVSHMEM_TRACE "Enable NVSHMEM trace print events")
nvshmem_add_default_off_option(NVSHMEM_VERBOSE "Enable the ptxas verbose compilation option")
nvshmem_add_default_off_option(NVSHMEM_ENV_ALL "Display all runtime environment variables, regardless of build settings")
message( "___________________________________________________________________________________________________\n\n")


message( "Paths of dependencies")
message( "___________________________________________________________________________________________________")
nvshmem_add_default_environment_path(CUDA_HOME "/usr/local/cuda" "path to CUDA installation")
nvshmem_add_default_environment_path(LIBFABRIC_HOME "/usr/local/libfabric" "path to libfabric installation")
nvshmem_add_default_environment_path(NVSHMEM_CLANG_DIR "" "path to force cmake to look for clang when compiling the bitcode library.")
nvshmem_add_default_environment_path(MPI_HOME "/usr/local/ompi" "path to MPI installation")
nvshmem_add_default_environment_path(NCCL_HOME "/usr/local/nccl" "path to NCCL installation")
nvshmem_add_default_environment_path(NVSHMEM_PREFIX "/usr/local/nvshmem" "path to NVSHMEM install directory.")
nvshmem_add_default_environment_path(PMIX_HOME "/usr" "path to PMIX installation")
nvshmem_add_default_environment_path(SHMEM_HOME "${MPI_HOME}" "path to SHMEM installation")
nvshmem_add_default_environment_path(DOCA_HOME "" "path to GPUNetIO Open source tree (defaults to vendored copy)")
nvshmem_add_default_environment_path(UCX_HOME "/usr/local/ucx" "path to UCX installation")
nvshmem_add_default_environment_path(CUTLASS_HOME "" "path to CUTLASS directory")
message( "___________________________________________________________________________________________________\n\n")

message( "Clang compilation options")
message( "___________________________________________________________________________________________________")
if(DEFINED ENV{NVSHMEM_CLANG_CXX_FLAGS_EXTRA})
  set(NVSHMEM_CLANG_CXX_FLAGS_EXTRA_DEFAULT $ENV{NVSHMEM_CLANG_CXX_FLAGS_EXTRA})
else()
  set(NVSHMEM_CLANG_CXX_FLAGS_EXTRA_DEFAULT "")
endif()
set(NVSHMEM_CLANG_CXX_FLAGS_EXTRA ${NVSHMEM_CLANG_CXX_FLAGS_EXTRA_DEFAULT} CACHE STRING "Extra C++ flags passed to clang for bitcode/cubin compilation")
message( "NVSHMEM_CLANG_CXX_FLAGS_EXTRA: ${NVSHMEM_CLANG_CXX_FLAGS_EXTRA}")
message( "___________________________________________________________________________________________________\n\n")

message( "Packaging specific options set to OFF by default")
message( "___________________________________________________________________________________________________")
nvshmem_add_default_off_option(NVSHMEM_BUILD_PACKAGES "Build package dependencies - gates all other packaging variables")
nvshmem_add_default_off_option(NVSHMEM_BUILD_RPM_PACKAGE "Build RPM package")
nvshmem_add_default_off_option(NVSHMEM_BUILD_DEB_PACKAGE "Build DEB package")
nvshmem_add_default_off_option(NVSHMEM_BUILD_TGZ_PACKAGE "Build TGZ package")
if (NOT NVSHMEM_BUILD_PACKAGES)
  nvshmem_add_default_on_option(NVSHMEM_BUILD_BITCODE_LIBRARY "Build the nvshmem_device bitcode library")
  nvshmem_add_default_on_option(NVSHMEM_BUILD_LTOIR_LIBRARY "Build the nvshmem_device LTOIR library")
endif()
message( "___________________________________________________________________________________________________\n\n")

message( "Packaging specific options set to ON by default")
message( "___________________________________________________________________________________________________")
nvshmem_add_default_on_option(NVSHMEM_BUILD_HYDRA_LAUNCHER "Enables Building the hydra launcher package")
nvshmem_add_default_on_option(NVSHMEM_BUILD_TXZ_PACKAGE "Build TXZ package")
if (NVSHMEM_BUILD_PACKAGES)
  nvshmem_add_default_on_option(NVSHMEM_BUILD_BITCODE_LIBRARY "Build the nvshmem_device bitcode library")
  nvshmem_add_default_on_option(NVSHMEM_BUILD_LTOIR_LIBRARY "Build the nvshmem_device LTOIR library")
endif()
if(DEFINED ENV{NVSHMEM_BUILD_BITCODE_CUBIN_TESTS})
  set(NVSHMEM_BUILD_BITCODE_CUBIN_TESTS_DEFAULT $ENV{NVSHMEM_BUILD_BITCODE_CUBIN_TESTS})
elseif(NVSHMEM_BUILD_PACKAGES)
  set(NVSHMEM_BUILD_BITCODE_CUBIN_TESTS_DEFAULT OFF)
else()
  set(NVSHMEM_BUILD_BITCODE_CUBIN_TESTS_DEFAULT ON)
endif()
option(NVSHMEM_BUILD_BITCODE_CUBIN_TESTS
       "Build bitcode cubin test and perftest targets"
       ${NVSHMEM_BUILD_BITCODE_CUBIN_TESTS_DEFAULT})
message( "NVSHMEM_BUILD_BITCODE_CUBIN_TESTS: ${NVSHMEM_BUILD_BITCODE_CUBIN_TESTS}")
message( "___________________________________________________________________________________________________\n\n")


### HIDDEN ###
if (DEFINED ENV{NVSHMEM_DEVICELIB_CUDA_HOME})
  set(NVSHMEM_DEVICELIB_CUDA_HOME_DEFAULT $ENV{NVSHMEM_DEVICELIB_CUDA_HOME})
elseif(DEFINED ENV{CUDA_HOME})
  set(NVSHMEM_DEVICELIB_CUDA_HOME_DEFAULT $ENV{CUDA_HOME})
else()
  set(NVSHMEM_DEVICELIB_CUDA_HOME_DEFAULT "/usr/local/cuda")
endif()
set(NVSHMEM_DEVICELIB_CUDA_HOME ${NVSHMEM_DEVICELIB_CUDA_HOME_DEFAULT} CACHE PATH "path to CUDA installation")

if (DEFINED ENV{NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES})
  set(NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES_DEFAULT
      "$ENV{NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES}")
else()
  set(NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES_DEFAULT "AUTO")
endif()
set(NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES
    "${NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES_DEFAULT}" CACHE STRING
    "Device-library CUDA architectures: AUTO, INHERIT, or a CMake architecture list")
set_property(CACHE NVSHMEM_DEVICELIB_CUDA_ARCHITECTURES PROPERTY STRINGS AUTO INHERIT)

option(NVSHMEM_INSTALL_FUNCTIONAL_TESTS "Install functional tests" $ENV{NVSHMEM_INSTALL_FUNCTIONAL_TESTS})
option(NVSHMEM_TEST_STATIC_LIB "Force tests to link only against the combined nvshmem.a binary" $ENV{NVSHMEM_TEST_STATIC_LIB})

# Set a variable for the nvshmem build information in NVSHMEM
# TODO actually fill this variable with useful information.
set(INFO_BUILD_VARS
  "\"NVSHMEM_ARTIFACT_VERSION=${NVSHMEM_ARTIFACT_VERSION} \
NVSHMEM_DEBUG=${NVSHMEM_DEBUG} \
NVSHMEM_DEVEL=${NVSHMEM_DEVEL} \
NVSHMEM_DEFAULT_PMI2=${NVSHMEM_DEFAULT_PMI2} \
NVSHMEM_DEFAULT_PMIX=${NVSHMEM_DEFAULT_PMIX} \
NVSHMEM_DEFAULT_UCX=${NVSHMEM_DEFAULT_UCX} \
NVSHMEM_ENABLE_ALL_DEVICE_INLINING=${NVSHMEM_ENABLE_ALL_DEVICE_INLINING} \
NVSHMEM_BUILD_P2P_ONLY=${NVSHMEM_BUILD_P2P_ONLY} \
NVSHMEM_GPU_COLL_USE_LDST=${NVSHMEM_GPU_COLL_USE_LDST} \
NVSHMEM_IBGDA_SUPPORT=${NVSHMEM_IBGDA_SUPPORT} \
NVSHMEM_IBGDA_SUPPORT_GPUMEM_ONLY=${NVSHMEM_IBGDA_SUPPORT_GPUMEM_ONLY} \
NVSHMEM_GPUNETIO_SUPPORT=${NVSHMEM_GPUNETIO_SUPPORT} \
NVSHMEM_IBDEVX_SUPPORT=${NVSHMEM_IBDEVX_SUPPORT} \
NVSHMEM_IBRC_SUPPORT=${NVSHMEM_IBRC_SUPPORT} \
NVSHMEM_LIBFABRIC_SUPPORT=${NVSHMEM_LIBFABRIC_SUPPORT} \
NVSHMEM_MPI_SUPPORT=${NVSHMEM_MPI_SUPPORT} \
NVSHMEM_NVTX=${NVSHMEM_NVTX} \
NVSHMEM_PMIX_SUPPORT=${NVSHMEM_PMIX_SUPPORT} \
NVSHMEM_SHMEM_SUPPORT=${NVSHMEM_SHMEM_SUPPORT} \
NVSHMEM_TEST_STATIC_LIB=${NVSHMEM_TEST_STATIC_LIB} \
NVSHMEM_TIMEOUT_DEVICE_POLLING=${NVSHMEM_TIMEOUT_DEVICE_POLLING} \
NVSHMEM_TRACE=${NVSHMEM_TRACE} \
NVSHMEM_UCX_SUPPORT=${NVSHMEM_UCX_SUPPORT} \
NVSHMEM_USE_DLMALLOC=${NVSHMEM_USE_DLMALLOC} \
NVSHMEM_USE_NCCL=${NVSHMEM_USE_NCCL} \
NVSHMEM_USE_GDRCOPY=${NVSHMEM_USE_GDRCOPY} \
NVSHMEM_USE_MLX5DV=${NVSHMEM_USE_MLX5DV} \
NVSHMEM_CFT_HANDLES_SUPPORT=${NVSHMEM_CFT_HANDLES_SUPPORT} \
NVSHMEM_PRIORITIZE_LOGICAL_ENDPOINT=${NVSHMEM_PRIORITIZE_LOGICAL_ENDPOINT} \
NVSHMEM_FORCE_CFT=${NVSHMEM_FORCE_CFT} \
NVSHMEM_VERBOSE=${NVSHMEM_VERBOSE} \
CUDA_HOME=${CUDA_HOME} \
LIBFABRIC_HOME=${LIBFABRIC_HOME} \
MPI_HOME=${MPI_HOME} \
NCCL_HOME=${NCCL_HOME} \
NVSHMEM_PREFIX=${NVSHMEM_PREFIX} \
PMIX_HOME=${PMIX_HOME} \
SHMEM_HOME=${SHMEM_HOME} \
CUTLASS_HOME=${CUTLASS_HOME} \
UCX_HOME=${UCX_HOME}\"")
