/*
 * Copyright (c) 2020, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cuda.h>
#include "nvshmem.h"
#include "nvshmemx.h"
#include "utils.h"

__global__ void check_ptr(int *v_h, int *v_d, int32_t *errors, const int *host_accessible) {
    const int me = nvshmem_my_pe();
    const int npes = nvshmem_n_pes();

    for (int pe = 0; pe < npes; pe++) {
        auto *ptr = static_cast<int *>(nvshmem_ptr(v_d, pe));
        const bool device_accessible = ptr != nullptr;
        const bool expected_accessible = host_accessible[pe] != 0;

        if (pe == me && !device_accessible) {
            printf("[%d] Device expected non-NULL for %p\n", me, ptr);
            ++(*errors);
        }

        if (device_accessible != expected_accessible) {
            printf("[%d] Device pointer accessibility for PE %d disagrees with host\n", me, pe);
            ++(*errors);
        }

        if (device_accessible) {
            ptr[me] = me + 1;
        }
    }
    __threadfence_system();

    auto *ptr = static_cast<int *>(nvshmem_ptr(v_h, me));
    if (ptr != nullptr) {
        printf("[%d] Device expected NULL for %p\n", me, ptr);
        ++(*errors);
    }
}

int main(int argc, char **argv) {
    int32_t errors_h, errors = 0;
    int32_t *errors_d;

    read_args(argc, argv);
    init_wrapper(&argc, &argv);

    const int me = nvshmem_my_pe();
    const int npes = nvshmem_n_pes();
    const size_t buffer_size = npes * sizeof(int);
    auto *v_d =
        static_cast<int *>(use_mmap ? allocate_mmap_buffer(buffer_size, _mem_handle_type, use_egm)
                                    : nvshmem_malloc(buffer_size));
    auto *expected_d = static_cast<int *>(nvshmem_malloc(buffer_size));
    if (!v_d || !expected_d) {
        fprintf(stderr, "[%d] nvshmem allocation failed\n", me);
        nvshmem_global_exit(EXIT_FAILURE);
    }
    std::vector<int> v_h(npes), host_accessible(npes), expected(npes);
    int *host_accessible_d;
    CUDA_CHECK(cudaMemset(v_d, 0, buffer_size));
    CUDA_CHECK(cudaMalloc(&host_accessible_d, buffer_size));
    CUDA_CHECK(cudaMalloc(&errors_d, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(errors_d, 0, sizeof(int32_t)));

    for (int pe = 0; pe < npes; pe++) {
        auto *ptr = static_cast<int *>(nvshmem_ptr(v_d, pe));
        host_accessible[pe] = ptr != nullptr;
        if (pe == me && ptr == nullptr) {
            printf("[%d] Host expected non-NULL for %p\n", me, ptr);
            ++errors;
        }
        // Tell each receiver whether this PE can access its buffer.
        nvshmem_int_p(expected_d + me, host_accessible[pe], pe);
    }

    auto *ptr = static_cast<int *>(nvshmem_ptr(v_h.data(), me));
    if (ptr != nullptr) {
        printf("[%d] Host expected NULL for %p\n", me, ptr);
        ++errors;
    }

    CUDA_CHECK(
        cudaMemcpy(host_accessible_d, host_accessible.data(), buffer_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();
    check_ptr<<<1, 1>>>(v_h.data(), v_d, errors_d, host_accessible_d);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamDefault));
    nvshmem_barrier_all();

    CUDA_CHECK(cudaMemcpy(&errors_h, errors_d, sizeof(int32_t), cudaMemcpyDeviceToHost));
    errors += errors_h;
    CUDA_CHECK(cudaMemcpy(v_h.data(), v_d, buffer_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(expected.data(), expected_d, buffer_size, cudaMemcpyDeviceToHost));

    for (int pe = 0; pe < npes; pe++) {
        const int expected_value = expected[pe] ? pe + 1 : 0;
        if (v_h[pe] != expected_value) {
            printf("[%d] Value from PE %d is %d, expected %d\n", me, pe, v_h[pe], expected_value);
            ++errors;
        }
    }
    printf("[%d] Pointer accessibility and per-PE stores: %s\n", me, errors ? "FAIL" : "PASS");

    CUDA_CHECK(cudaFree(host_accessible_d));
    CUDA_CHECK(cudaFree(errors_d));
    nvshmem_free(expected_d);
    if (use_mmap) {
        free_mmap_buffer(v_d);
    } else {
        nvshmem_free(v_d);
    }
    finalize_wrapper();
    return errors != 0;
}
