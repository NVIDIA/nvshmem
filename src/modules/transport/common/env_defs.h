/*
 * Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Copyright 2011 Sandia Corporation. Under the terms of Contract
 * DE-AC04-94AL85000 with Sandia Corporation, the U.S.  Government
 * retains certain rights in this software.
 *
 * Copyright (c) 2017 Intel Corporation. All rights reserved.
 * This software is available to you under the BSD license.
 *
 * Portions of this file are derived from Sandia OpenSHMEM.
 */

/* NVSHMEMI_ENV_DEF( name, kind, default, category, short description )
 *
 * Kinds: long, size, bool, string
 * Categories: NVSHMEMI_ENV_CAT_OPENSHMEM, NVSHMEMI_ENV_CAT_OTHER,
 *             NVSHMEMI_ENV_CAT_COLLECTIVES, NVSHMEMI_ENV_CAT_TRANSPORT,
 *             NVSHMEMI_ENV_CAT_HIDDEN
 */

// for NVSHMEM_IBGDA_SUPPORT
#include "non_abi/c/nvshmem_build_options.h"  // IWYU pragma: keep
#include "non_abi/c/nvshmemi_region_constants.h"

#ifndef NVSHMEM_ENV_DEFS_INTERNAL
#include "bootstrap_host_transport/env_defs_internal.h"  // for NVSHMEMI_ENV_DEF
#endif

#ifdef NVSHMEMI_ENV_DEF

NVSHMEMI_ENV_DEF(REGION_MAX_SLOTS, int, NVSHMEMI_REGION_MAX_SLOTS_DEFAULT, NVSHMEMI_ENV_CAT_OTHER,
                 "Maximum number of concurrent device block regions")
NVSHMEMI_ENV_DEF(REGION_HOST_BATCH_MAX_OPS, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Maximum number of logical eligible RMA calls accumulated by a CPU transport for "
                 "one region before partial submission. A value of 0 adds no region limit.")
NVSHMEMI_ENV_DEF(REGION_DEVICE_BATCH_THRESHOLD, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Best-effort logical RMA call threshold for partial submission by a direct device "
                 "transport. A value of 0 disables threshold-triggered submission.")

NVSHMEMI_ENV_DEF(DEBUG, string, "", NVSHMEMI_ENV_CAT_OPENSHMEM,
                 "Set to enable debugging messages.\n"
                 "Optional values: VERSION, WARN, INFO, ABORT, TRACE")

/** Debugging **/

NVSHMEMI_ENV_DEF(DEBUG_SUBSYS, string, "", NVSHMEMI_ENV_CAT_HIDDEN,
                 "Comma separated list of debugging message sources. Prefix with '^' to exclude.\n"
                 "Values: INIT, COLL, P2P, PROXY, TRANSPORT, MEM, BOOTSTRAP, TOPO, UTIL, ALL")
/** Transport **/

NVSHMEMI_ENV_DEF(DISABLE_IB_NATIVE_ATOMICS, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Disable use of InfiniBand native atomics")
NVSHMEMI_ENV_DEF(DISABLE_GDRCOPY, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Disable GDRCopy and CUDA DMA-BUF GPU CPU mappings in supported transports")
NVSHMEMI_ENV_DEF(GDRCOPY_USE_INTERNAL_DMABUF, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Use the internal CUDA DMA-BUF CPU-mapping backend instead of libgdrapi")
NVSHMEMI_ENV_DEF(STAGED_COPY_POLICY, string, "STREAM", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Select the staged transport local copy policy: STREAM or GDRCOPY")
NVSHMEMI_ENV_DEF(STAGED_BOUNCE_LOCATION, string, "SYSMEM", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Select the staged transport bounce-buffer location: SYSMEM or VIDMEM")
NVSHMEMI_ENV_DEF(STAGED_BOUNCE_SIZE, size, (size_t)(16 * 1024 * 1024), NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Size of each staged transport bounce-buffer slot (1 byte to 4 GiB - 1 byte)")
NVSHMEMI_ENV_DEF(STAGED_PIPELINE_DEPTH, int, 4, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of slots in each staged transport bounce-buffer ring (1-16)")
NVSHMEMI_ENV_DEF(STAGED_GREEN_CTX_SMS, int, 1, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Minimum positive SM count requested for staged STREAM Green contexts")
NVSHMEMI_ENV_DEF(DISABLE_DATA_DIRECT, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Disable use of directNIC in IB Transport")
NVSHMEMI_ENV_DEF(IB_DISABLE_DMABUF, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Disable use of DMABUF in IBRC/IBDEVX/IBGDA Transports")
NVSHMEMI_ENV_DEF(IB_GID_INDEX, int, -1, NVSHMEMI_ENV_CAT_TRANSPORT, "Source GID Index for ROCE")
NVSHMEMI_ENV_DEF(IB_ROUTABLE_FLID_GID_INDEX, int, 1, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Source GID index for InfiniBand routed fabrics with FLID alias GIDs")
NVSHMEMI_ENV_DEF(IB_TRAFFIC_CLASS, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT, "Traffic calss for ROCE")
NVSHMEMI_ENV_DEF(IB_TIMEOUT, int, 20, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "QP ack timeout for IB transports. Valid range: 0-31")
NVSHMEMI_ENV_DEF(IB_RETRY_CNT, int, 7, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "QP retry count for IB transports. Valid range: 0-7")
NVSHMEMI_ENV_DEF(IB_ADDR_FAMILY, string, "AF_INET", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "IP address family associated to IB GID "
                 "dynamically selected by NVSHMEM when NVSHMEM_IB_GID_INDEX is left unset")
NVSHMEMI_ENV_DEF(
    IB_ADDR_RANGE, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
    "Defines the range of "
    "valid GIDs dynamically selected by NVSHMEM when NVSHMEM_IB_GID_INDEX is left unset")
NVSHMEMI_ENV_DEF(IB_ROCE_VERSION_NUM, int, 2, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "ROCE version associated to IB GID dynamically selected by NVSHMEM "
                 "when NVSHMEM_IB_GID_INDEX is left unset")
NVSHMEMI_ENV_DEF(IB_SL, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT, "Service level to use over IB/ROCE")
NVSHMEMI_ENV_DEF(IB_FORCE_GRH, bool, false, NVSHMEMI_ENV_CAT_HIDDEN,
                 "Force GRH routing on all IB connections, overriding automatic detection")
NVSHMEMI_ENV_DEF(IB_ATOMIC_POLICY, string, "AUTO", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Controls default-QP multi-NIC AMO routing. Allowed values: AUTO, SINGLE, MULTI. "
                 "SINGLE selects one responder NIC per target word; AUTO uses capability-aware "
                 "selection; MULTI forces cross-NIC round-robin even when atomic scope is unknown.")
NVSHMEMI_ENV_DEF(IB_PKEY_INDEX, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Partition key (pkey) index to use for InfiniBand transport queue pairs. "
                 "Default is 0 (the default partition).")
NVSHMEMI_ENV_DEF(
    IB_ENABLE_RELAXED_ORDERING, bool, true, NVSHMEMI_ENV_CAT_TRANSPORT,
    "Enable PCIe relaxed ordering on transports over IB/ROCE (e.g., IBRC, IBGDA, IBDEVX)")
NVSHMEMI_ENV_DEF(IB_NUM_RC_PER_DEVICE, int, 1, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of RC qpairs to create per device in the IB proxy-based transports."
                 "A device is each enumerated IB device, either a full HCA or a single port of a "
                 "multi-port HCA.")
NVSHMEMI_ENV_DEF(MAX_NICS_PER_PE, int, 0, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Maximum number of selected NICs per PE. A value of 0 applies only the "
                 "transport implementation limit.")
NVSHMEMI_ENV_DEF(HCA_PREFIX, string, "^smi", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Prefix of HCA interface names. Example, mlx5, ibp.")

NVSHMEMI_ENV_DEF(ENABLE_NIC_PE_MAPPING, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Enable round-robin or explicit HCA-to-PE assignment. When set to 0, "
                 "NVSHMEM_HCA_LIST and NVSHMEM_HCA_PE_MAPPING are ignored.")

NVSHMEMI_ENV_DEF(HCA_LIST, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Comma-separated list of HCAs to use in the NVSHMEM application. Entries "
                 "are of the form ``hca_name:port``, e.g. ``mlx5_1:1,mlx5_2:2`` and entries "
                 "prefixed by ^ are excluded. ``NVSHMEM_ENABLE_NIC_PE_MAPPING`` must be set to "
                 "1 for this variable to be effective.")

NVSHMEMI_ENV_DEF(HCA_PE_MAPPING, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies mapping of HCAs to PEs as a comma-separated list. Each entry "
                 "in the comma separated list is of the form ``hca_name:port:count``. "
                 "Entries are expanded in the order listed, with each matching HCA/port "
                 "repeated ``count`` times. For "
                 "example, ``mlx5_0:1:2,mlx5_0:2:2`` indicates that PE0, PE1 are mapped to "
                 "port 1 of mlx5_0, and PE2, PE3 are mapped to port 2 of mlx5_0. "
                 "``NVSHMEM_ENABLE_NIC_PE_MAPPING`` must be set to 1 for this variable to be "
                 "effective.")
NVSHMEMI_ENV_DEF(QP_DEPTH, int, 1024, NVSHMEMI_ENV_CAT_HIDDEN, "Number of WRs in QP")
NVSHMEMI_ENV_DEF(SRQ_DEPTH, int, 16384, NVSHMEMI_ENV_CAT_HIDDEN, "Number of WRs in SRQ")

NVSHMEMI_ENV_DEF(DISABLE_LOCAL_ONLY_PROXY, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "When running on an NVLink-only configuaration (No-IB, No-UCX), completely "
                 "disable the proxy thread. This will disable device side global exit and "
                 "device side wait timeout polling (enabled by ``NVSHMEM_TIMEOUT_DEVICE_POLLING`` "
                 "build-time variable) because these are processed by the proxy thread.")

NVSHMEMI_ENV_DEF(UCX_TLS, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "UCX transport list to use when initializing NVSHMEM's UCX transport. "
                 "When unset, NVSHMEM respects a user-provided ``UCX_TLS`` value. If neither "
                 "variable is set, NVSHMEM chooses a transport list based on the UCX atomics path.")
NVSHMEMI_ENV_DEF(UCX_RC_TX_INLINE_RESP, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "UCX RC inline response setting to use when initializing NVSHMEM's UCX "
                 "transport. When unset, NVSHMEM respects a user-provided "
                 "``UCX_RC_TX_INLINE_RESP`` value. If neither variable is set, NVSHMEM uses 0.")
NVSHMEMI_ENV_DEF(UCX_ZCOPY_THRESH, string, "", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "UCX zero-copy threshold to use when initializing NVSHMEM's UCX transport. "
                 "When unset, NVSHMEM respects a user-provided ``UCX_ZCOPY_THRESH`` value. If "
                 "neither variable is set, NVSHMEM uses 0.")

NVSHMEMI_ENV_DEF(LIBFABRIC_PROVIDER, string, "cxi", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Set the feature set provider for the libfabric transport: cxi, efa, verbs")
NVSHMEMI_ENV_DEF(LIBFABRIC_ENABLE_DMABUF, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Enable CUDA DMA-BUF memory registration with the EFA libfabric provider. "
                 "By default, use ordinary CUDA memory registration.")
NVSHMEMI_ENV_DEF(LIBFABRIC_MAX_NIC_PER_PE, int, 16, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Set the maximum number of NICs per PE for use in the libfabric provider.")
NVSHMEMI_ENV_DEF(LIBFABRIC_SIGNAL_FENCE_POLICY, string, "atomic", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "CXI put-with-signal policy: quiet completes the payload before the signal, "
                 "atomic uses a fenced atomic signal (default), set uses a fenced RMA write "
                 "for SET signals, and fast uses an unfenced RMA write for SET signals. "
                 "The set and fast policies are unsafe with concurrent atomic updates to "
                 "the same signal word. The fast policy also allows the SET signal to "
                 "arrive before its payload. ADD signals remain fenced atomics under atomic, "
                 "set, and fast.")

NVSHMEMI_ENV_DEF(LIBFABRIC_PROXY_REQUEST_BATCH_MAX, int, 32, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Maximum number of requests that the libfabric transport processes per queue "
                 "in a single iteration of the progress loop.")
NVSHMEMI_ENV_DEF(LIBFABRIC_DISABLE_BATCH_RMA, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Disable support for batched RMA with FI_MORE.")
NVSHMEMI_ENV_DEF(LIBFABRIC_SIGNAL_WAIT_SPIN_COUNT, int, 1024, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of polling iterations for pending signal-delivery work in the "
                 "libfabric transport before sleeping. Increasing this can reduce latency for "
                 "signal-heavy operations at the cost of CPU usage; 0 sleeps immediately.")

#if defined(NVSHMEM_IBGDA_SUPPORT) || defined(NVSHMEM_ENV_ALL)
/** GPU-initiated communication **/
NVSHMEMI_ENV_DEF(IBGDA_NUM_DCT, int, 2, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of DCT QPs used in GPU-initiated communication transport.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_DCI, int, 1, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Total number of DCI QPs used in GPU-initiated communication transport. "
                 "Set to 0 or a negative number to use automatic configuration.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_SHARED_DCI, int, 1, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of DCI QPs in the shared pool. "
                 "The rest of DCI QPs (NVSHMEM_IBGDA_NUM_DCI - NVSHMEM_IBGDA_NUM_SHARED_DCI) are "
                 "exclusively assigned. "
                 "Valid value: [1, NVSHMEM_IBGDA_NUM_DCI].")
NVSHMEMI_ENV_DEF(IBGDA_DCI_MAP_BY, string, "cta", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies how exclusive DCI QPs are assigned. "
                 "Choices are: cta, sm, warp, dct.\n\n"
                 "- cta: round-robin by CTA ID (default).\n"
                 "- sm: round-robin by SM ID.\n"
                 "- warp: round-robin by Warp ID.\n"
                 "- dct: round-robin by DCT ID.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_RC_PER_PE, int, 2, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of RC QPs per peer PE used in GPU-initiated communication transport. "
                 "Set to 0 to disable RC QPs (default 2). "
                 "If set to a positive number, DCI will be used for enforcing consistency only.")
NVSHMEMI_ENV_DEF(IBGDA_RC_MAP_BY, string, "none", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies how RC QPs are assigned. "
                 "Choices are: cta, sm, warp, none.\n\n"
                 "- cta: round-robin by CTA ID.\n"
                 "- sm: round-robin by SM ID.\n"
                 "- warp: round-robin by Warp ID.\n"
                 "- none (default): disable CTA/SM/Warp-based mapping and instead round-robin "
                 "across all default RC QPs.")
NVSHMEMI_ENV_DEF(IBGDA_FORCE_NIC_BUF_MEMTYPE, string, "gpumem", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Force NIC buffer memory type. Valid choices are: gpumem (default), hostmem. "
                 "For other values, use auto discovery.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_REQUESTS_IN_BATCH, int, 32, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of requests to be batched before submitting to the NIC. "
                 "It will be rounded up to the nearest power of 2. "
                 "Set to 1 for aggressive submission.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_FETCH_SLOTS_PER_DCI, int, 1024, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of internal buffer slots for fetch operations for each DCI QP. "
                 "It will be rounded up to the nearest power of 2.")
NVSHMEMI_ENV_DEF(IBGDA_NUM_FETCH_SLOTS_PER_RC, int, 1024, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of internal buffer slots for fetch operations for each RC QP. "
                 "It will be rounded up to the nearest power of 2.")
NVSHMEMI_ENV_DEF(IBGDA_NIC_HANDLER, string, "auto", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies the processor used for ringing NIC's DB. "
                 "Choices are: auto, gpu, cpu, cpu_host_memory.\n\n"
                 "- auto: use GPU SMs and fallback to CPU if it is not supported (default).\n"
                 "- gpu: use GPU SMs.\n"
                 "- cpu: use CPU with gdrcopy backend.\n"
                 "- cpu_host_memory: use CPU with CUDA memory.")
NVSHMEMI_ENV_DEF(IB_ENABLE_IBGDA, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Set to enable GPU-initiated communication transport.")
#endif

#if defined(NVSHMEM_GPUNETIO_SUPPORT) || defined(NVSHMEM_ENV_ALL)
/** GPU-initiated communication **/
NVSHMEMI_ENV_DEF(GPUNETIO_ENABLE_GDAKI, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Set to enable GPU-initiated communication transport via GPUNetIO.")
NVSHMEMI_ENV_DEF(GPUNETIO_NIC_HANDLER, string, "auto", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies the processor used for ringing NIC's DB. "
                 "Choices are: auto, gpu, cpu, cpu_free_flow.\n\n"
                 "- auto: use GPU SMs and fallback to CPU if it is not supported (default).\n"
                 "- gpu: use GPU SMs, regular DB.\n"
                 "- cpu: use CPU.\n"
                 "- cpu_free_flow: use CPU with independently published GPU WQE readiness.")
NVSHMEMI_ENV_DEF(GPUNETIO_NUM_RC_PER_PE_GPU, int, 2, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of GPU-data-path RC QPs per peer PE in the GPUNetIO transport "
                 "(default 2, or 8 with directNIC). Only takes effect when "
                 "NVSHMEM_GPUNETIO_ENABLE_GDAKI=1. Otherwise, the GPU data path is disabled "
                 "and this value is ignored.")
NVSHMEMI_ENV_DEF(GPUNETIO_RC_MAP_BY, string, "none", NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Specifies how GPU-data-path RC QPs are assigned. "
                 "Choices are: cta, sm, warp, none.\n\n"
                 "- cta: round-robin by CTA ID.\n"
                 "- sm: round-robin by SM ID.\n"
                 "- warp: round-robin by Warp ID.\n"
                 "- none (default): disable CTA/SM/Warp-based mapping and instead round-robin "
                 "across all default GPU-data-path RC QPs.")
NVSHMEMI_ENV_DEF(GPUNETIO_NUM_RC_PER_PE_CPU, int, 2, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of CPU-data-path RC QPs per peer PE in the GPUNetIO transport "
                 "(default 2, or 8 with directNIC). The CPU data path is always active "
                 "and does not require GDAKI. This value must be > 0.")
NVSHMEMI_ENV_DEF(GPUNETIO_NUM_REQUESTS_IN_BATCH, int, 32, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of requests to be batched before submitting to the NIC. "
                 "It will be rounded up to the nearest power of 2. "
                 "Set to 1 for aggressive submission.")
NVSHMEMI_ENV_DEF(GPUNETIO_NUM_FETCH_SLOTS_PER_RC, int, 1024, NVSHMEMI_ENV_CAT_TRANSPORT,
                 "Number of internal buffer slots for fetch operations for each RC QP. "
                 "It will be rounded up to the nearest power of 2.")
NVSHMEMI_ENV_DEF(
    GPUNETIO_ENABLE_ORDERING_SEMANTIC, bool, false, NVSHMEMI_ENV_CAT_TRANSPORT,
    "Set to enable ordering semantic for DDP (Direct Data Placement) mode for GPUNetIO.")
#endif

#endif
