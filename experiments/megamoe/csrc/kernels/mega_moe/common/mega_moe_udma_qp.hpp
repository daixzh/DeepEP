// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_QP_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_QP_HD
#endif

namespace MegaMoeImpl {
MEGA_MOE_UDMA_QP_HD constexpr uint32_t InterleavedUdmaQueue(uint32_t owner, uint32_t rank)
{
    // The 24:8 policy puts narrow-plane queues in slot 3 of each quartet.
    // Rotate the owner across ranks while keeping the physical QPs fixed.
    return (owner & ~3U) | ((owner + 3U - rank % 4U) % 4U);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8UdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    // At EP16, two workers serve each peer. Stagger the narrow QP across
    // ranks on full nodes, just as for one worker per peer at EP32.
    if (workers != 32U || ranksPerNode != 8U || world < 16U || world % ranksPerNode != 0U) {
        return owner;
    }
    return InterleavedUdmaQueue(owner, rank);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t TrainingUdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    if (workers != 32U || ranksPerNode != 8U || world < 32U || world % ranksPerNode != 0U) {
        return owner;
    }
    return InterleavedUdmaQueue(owner, rank);
}
// Private BF16 specialization. No new tiling fields, scratch or QPs.
template <class T>
MEGA_MOE_UDMA_QP_HD inline bool K3Bf16Transport(const T& t)
{
    return t.k == 3584U && t.n == 6144U && t.topK == 16U && t.dispatchRanksPerNode == 8U &&
           (t.epWorldSize == 8U || t.epWorldSize == 128U) && t.routeWeightBeforeGmm2;
}

// Native training recipe validated for the 200B workload. Keep the K3
// transport and its independent band rotation unchanged.
template <class T>
MEGA_MOE_UDMA_QP_HD constexpr bool Bf16LargeEpTrainingTransport(const T& t)
{
    return t.k == 3584U && t.n == 3584U && t.topK == 8U && t.dispatchRanksPerNode == 8U &&
           (t.epWorldSize == 16U || t.epWorldSize == 32U) && t.forwardSchedule == 1U && t.routeWeightBeforeGmm2;
}

MEGA_MOE_UDMA_QP_HD constexpr bool Bf16DispatchPairFits(uint32_t rows, uint32_t xRequestLimit)
{
    return rows != 0U && rows < xRequestLimit;  // One contiguous p request plus one X request per row.
}

// As in the W8A8 dispatch scheduler, rotate logical bands inside a quartet.
// The physical worker still owns the same QP and completion counter.
MEGA_MOE_UDMA_QP_HD constexpr uint32_t K3Bf16Band(uint32_t owner, uint32_t wave, uint32_t workers,
                                                 uint32_t world, uint32_t rows)
{
    return (workers == 32U && world == 128U && rows % 256U == 0U)
               ? ((owner & ~3U) | ((owner + (owner >> 2U) + wave) & 3U))
               : owner;
}
}  // namespace MegaMoeImpl

#undef MEGA_MOE_UDMA_QP_HD
