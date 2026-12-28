#pragma once

#include "mega_moe_bf16_layout.hpp"

namespace Bf16Training {
// Single-node or unknown topology: keep source replay and send X directly.
// Both buffer sizing and per-call tiling use this exact layout.
struct Window {
    uint64_t relayBase = 0;
    uint64_t totalBytes;

    Window(uint64_t peerBytes, uint32_t world, uint32_t ranksPerNode, uint64_t planeBytes) : totalBytes(peerBytes)
    {
        if (ranksPerNode && ranksPerNode < world && world % ranksPerNode == 0) {
            relayBase = MegaMoeBF16Impl::AlignUp(peerBytes, MegaMoeBF16Impl::kAlignment512);
            totalBytes = relayBase + (world / ranksPerNode) * planeBytes;
        }
    }
};

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_BF16_TRAIN_HD __host_aicore__
#else
#define MEGAMOE_BF16_TRAIN_HD
#endif
MEGAMOE_BF16_TRAIN_HD constexpr uint32_t TokenIndex(uint32_t route, uint32_t topk)
{
    return topk == 16U ? route >> 4U : route / topk;
}

MEGAMOE_BF16_TRAIN_HD constexpr bool FitsExpertDx(uint32_t hidden, uint32_t ffn)
{
    // A completed expert releases its F-wide Gate plane for its packed H-wide dX.
    return hidden <= ffn && MegaMoeBF16Impl::UseRecomputeDhpRowReady(MegaMoeBF16Impl::kSaveNone, ffn);
}

MEGAMOE_BF16_TRAIN_HD constexpr bool UsePairedTails(uint32_t dw1, uint32_t dw2, uint32_t cores)
{
    return cores == 32U && dw1 % 32U == 8U && dw2 % 32U == 4U;
}

MEGAMOE_BF16_TRAIN_HD constexpr uint32_t ReplayColumns(uint32_t available, uint32_t indexBytes)
{
    // Reserve 32 WQEs in addition to the index batch and both BF16 copy slots.
    return (available - indexBytes - 2048U) / 4U / 32U * 32U;
}

#undef MEGAMOE_BF16_TRAIN_HD

// For the paired-tail layout only the 8 extra dW1 and 4 extra dW2 tiles
// need scheduling. Each group below represents four AICs. The number
// of physical slots comes from the plan, independently of these groups.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__aicore__
#endif
    inline void
    PlanDw(uint32_t slots, uint32_t* cost, uint32_t* starts)
{
    uint32_t loads[8] = {}, second[8] = {};
    for (uint32_t round = 0; round < slots; ++round) {
        uint32_t e = 0;
        for (uint32_t s = 1; s < slots; ++s)
            if (cost[s] > cost[e]) e = s;
        if (!cost[e]) break;
        uint32_t g = 0;
        for (uint32_t j = 2; j < 8; j += 2) {
            const uint32_t a = loads[j] > loads[j + 1] ? loads[j] : loads[j + 1];
            const uint32_t b = loads[g] > loads[g + 1] ? loads[g] : loads[g + 1];
            if (a < b || (a == b && loads[j] + loads[j + 1] < loads[g] + loads[g + 1])) g = j;
        }
        loads[g] += cost[e];
        loads[g + 1] += cost[e];
        uint32_t h = 0;
        for (uint32_t j = 1; j < 8; ++j)
            if (loads[j] < loads[h] || (loads[j] == loads[h] && second[j] < second[h])) h = j;
        loads[h] += cost[e];
        second[h] += cost[e];
        starts[e] = (g * 4U) | ((h * 4U) << 8U);
        cost[e] = 0;
    }
}
}  // namespace Bf16Training
