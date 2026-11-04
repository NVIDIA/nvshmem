# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

set(_cutile_default OFF)
if(NVSHMEM_BUILD_PACKAGES AND NVSHMEM_BUILD_PYTHON_DEVICE_LIB AND
   CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.5")
    set(_cutile_default ON)
endif()
if(DEFINED ENV{NVSHMEM4PY_BUILD_CUTILE_BINDINGS})
    set(_cutile_default "$ENV{NVSHMEM4PY_BUILD_CUTILE_BINDINGS}")
endif()
option(NVSHMEM4PY_BUILD_CUTILE_BINDINGS "Build the experimental NVSHMEM cuTile TileLib"
    ${_cutile_default})

function(nvshmem_find_cutile_toolchain found_var)
    set(${found_var} FALSE PARENT_SCOPE)
    if(CUDAToolkit_VERSION VERSION_LESS "13.0")
        message(FATAL_ERROR "The cuTile TileLib requires CUDA 13 or newer.")
    endif()

    set(NVSHMEM4PY_CUTILE_TOOLCHAIN_DIR "$ENV{NVSHMEM4PY_CUTILE_TOOLCHAIN_DIR}" CACHE PATH
        "CUDA 13.5 TileIR toolchain whose bin directory holds tileiras and cuda-tile-translate")
    foreach(_tool IN ITEMS NVSHMEM4PY_CUTILE_TILEIRAS NVSHMEM4PY_CUTILE_TRANSLATOR)
        if(DEFINED ${_tool} AND "${${_tool}}" STREQUAL "")
            unset(${_tool} CACHE)
            unset(${_tool})
        endif()
    endforeach()
    find_program(NVSHMEM4PY_CUTILE_TILEIRAS NAMES tileiras
        HINTS "${NVSHMEM4PY_CUTILE_TOOLCHAIN_DIR}" PATHS "${CUDAToolkit_BIN_DIR}"
        PATH_SUFFIXES bin NO_DEFAULT_PATH
        DOC "CUDA 13.5 tileiras that packages the cuTile TileLib")
    find_program(NVSHMEM4PY_CUTILE_TRANSLATOR NAMES cuda-tile-translate
        HINTS "${NVSHMEM4PY_CUTILE_TOOLCHAIN_DIR}" PATHS "${CUDAToolkit_BIN_DIR}"
        PATH_SUFFIXES bin NO_DEFAULT_PATH
        DOC "cuda-tile-translate from the same build as NVSHMEM4PY_CUTILE_TILEIRAS")
    set(NVSHMEM4PY_CUTILE_LINKAGE_PROVIDER_INCLUDE_DIR
        "${CMAKE_SOURCE_DIR}/externals/tile_ir/include" CACHE PATH
        "Directory containing tile_ir/linkage_provider/LinkageProviderAPI.h")

    set(_missing "")
    foreach(_tool IN ITEMS NVSHMEM4PY_CUTILE_TILEIRAS NVSHMEM4PY_CUTILE_TRANSLATOR)
        if(NOT EXISTS "${${_tool}}" OR IS_DIRECTORY "${${_tool}}")
            list(APPEND _missing ${_tool})
        endif()
    endforeach()
    if(NOT EXISTS "${NVSHMEM4PY_CUTILE_LINKAGE_PROVIDER_INCLUDE_DIR}/tile_ir/linkage_provider/LinkageProviderAPI.h")
        list(APPEND _missing NVSHMEM4PY_CUTILE_LINKAGE_PROVIDER_INCLUDE_DIR)
    endif()
    if(_missing)
        list(JOIN _missing ", " _missing)
        message(WARNING "Building without the cuTile TileLib: ${_missing} not found. "
            "Set NVSHMEM4PY_CUTILE_TOOLCHAIN_DIR to a CUDA 13.5 TileIR toolchain, "
            "or set ${_missing} directly.")
        return()
    endif()
    set(${found_var} TRUE PARENT_SCOPE)
endfunction()
