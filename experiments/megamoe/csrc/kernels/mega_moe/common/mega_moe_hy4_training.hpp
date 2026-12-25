#pragma once

#include "mega_moe_bf16_layout.hpp"

namespace Hy4Training {
// Single-node or unknown topology: keep source replay and send X directly.
// Both buffer sizing and per-call tiling use this exact layout.
struct Window {
    uint64_t relayBase = 0;
    uint64_t totalBytes;

    Window(uint64_t peerBytes, uint32_t world, uint32_t ranksPerNode, uint64_t planeBytes)
        : totalBytes(peerBytes)
    {
        if (ranksPerNode && ranksPerNode < world && world % ranksPerNode == 0) {
            relayBase = MegaMoeBF16Impl::AlignUp(peerBytes, MegaMoeBF16Impl::kAlignment512);
            totalBytes = relayBase + (world / ranksPerNode) * planeBytes;
        }
    }
};

// For HY4 on 32 AICs only the 8 extra dW1 and 4 extra dW2 tiles
// need scheduling. Each group below represents four AICs. The number
// of physical slots comes from the plan, independently of these groups.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__aicore__
#endif
inline void PlanDw(uint32_t slots, uint32_t* cost, uint32_t* starts)
{
    uint32_t loads[8] = {}, second[8] = {};
    for (uint32_t round = 0; round < slots; ++round) {
        uint32_t e = 0;
        for (uint32_t s = 1; s < slots; ++s) if (cost[s] > cost[e]) e = s;
        if (!cost[e]) break;
        uint32_t g = 0;
        for (uint32_t j = 2; j < 8; j += 2) {
            const uint32_t a = loads[j] > loads[j+1] ? loads[j] : loads[j+1];
            const uint32_t b = loads[g] > loads[g+1] ? loads[g] : loads[g+1];
            if (a < b || (a == b && loads[j]+loads[j+1] < loads[g]+loads[g+1])) g = j;
        }
        loads[g] += cost[e];
        loads[g+1] += cost[e];
        uint32_t h = 0;
        for (uint32_t j = 1; j < 8; ++j)
            if (loads[j] < loads[h] || (loads[j] == loads[h] && second[j] < second[h])) h = j;
        loads[h] += cost[e];
        second[h] += cost[e];
        starts[e] = (g * 4U) | ((h * 4U) << 8U);
        cost[e] = 0;
    }
}
}  // namespace Hy4Training
