// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "runtime/megamoe_udma_plan.hpp"

namespace {

constexpr uint32_t InterleavedUdmaQueue(uint32_t owner, uint32_t rank)
{
    return (owner & ~3U) | ((owner + 3U - rank % 4U) % 4U);
}

constexpr uint32_t QueueForOwner(uint32_t owner, uint32_t rank, uint32_t world, uint32_t rpn)
{
    if (rpn != 8U || world < 16U || world % rpn != 0U) return owner;
    return InterleavedUdmaQueue(owner, rank);
}

uint32_t PopCount(uint64_t x)
{
    uint32_t c = 0;
    while (x) {
        c += static_cast<uint32_t>(x & 1ULL);
        x >>= 1U;
    }
    return c;
}

void VerifyWorld(uint32_t world, uint32_t rpn, uint32_t totalQps, uint32_t lanes)
{
    constexpr uint32_t tokenQps = 32U;
    uint32_t channelsRank0 = 0U;
    uint32_t wideRank0 = 0U;
    uint32_t narrowRank0 = 0U;
    for (uint32_t r = 0; r < world; ++r) {
        uint32_t rankChannels = 0U;
        for (uint32_t p = 0; p < world; ++p) {
            const uint64_t m_rp = MegaMoeUdmaPlan::FullPeerMask(r, p, world, rpn, tokenQps, totalQps, lanes);
            const uint64_t m_pr = MegaMoeUdmaPlan::FullPeerMask(p, r, world, rpn, tokenQps, totalQps, lanes);
            assert(m_rp == m_pr);
            if (r == p) {
                assert(m_rp == 0ULL);
                continue;
            }
            assert(m_rp != 0ULL);
            assert(totalQps == 64U || (m_rp >> totalQps) == 0ULL);
            rankChannels += PopCount(m_rp);

            // Check bijective lane partition on token QPs across all 32 owners.
            const bool udmaPeer = MegaMoeUdmaPlan::UseUdmaForPeer(r, p, world, rpn, lanes);
            if (udmaPeer && lanes > 0U) {
                uint32_t seenLanes = 0U;
                uint32_t hitCount = 0U;
                for (uint32_t owner = 0; owner < tokenQps; ++owner) {
                    const uint32_t qp = QueueForOwner(owner, r, world, rpn);
                    uint32_t lane = 99U;
                    if (MegaMoeUdmaPlan::TokenPeerLane(r, p, qp, world, rpn, tokenQps, lanes, lane)) {
                        assert(lane < lanes);
                        assert(((m_rp >> qp) & 1ULL) != 0ULL);
                        assert(((seenLanes >> lane) & 1U) == 0U);
                        seenLanes |= (1U << lane);
                        ++hitCount;
                    }
                }
                assert(hitCount == lanes);
                assert(seenLanes == ((1U << lanes) - 1U));

                // Check bijective lane partition on weight QPs when present.
                if (totalQps > tokenQps) {
                    uint32_t seenW = 0U;
                    uint32_t hitW = 0U;
                    for (uint32_t w = 0; w < totalQps - tokenQps; ++w) {
                        const uint32_t qp = tokenQps + w;
                        uint32_t lane = 99U;
                        if (MegaMoeUdmaPlan::WeightPeerLane(r, p, qp, world, rpn, tokenQps, totalQps, lanes, lane)) {
                            assert(lane < lanes);
                            assert(((m_rp >> qp) & 1ULL) != 0ULL);
                            assert(((seenW >> lane) & 1U) == 0U);
                            seenW |= (1U << lane);
                            ++hitW;
                        }
                    }
                    assert(hitW == lanes);
                    assert(seenW == ((1U << lanes) - 1U));
                }
            }

            if (r == 0U && udmaPeer) {
                const uint64_t tm = MegaMoeUdmaPlan::TokenPeerMask(r, p, world, rpn, tokenQps, lanes);
                for (uint32_t q = 0; q < tokenQps; ++q) {
                    if ((tm >> q) & 1ULL) {
                        if ((q & 3U) == 3U) ++narrowRank0;
                        else ++wideRank0;
                    }
                }
            }
        }
        if (r == 0U) channelsRank0 = rankChannels;
    }

    // For every multi-node world size with ranksPerNode == 8, cross-node token QPs
    // must keep an exact 3:1 wide:narrow ratio.
    if (lanes > 0U && rpn == 8U && world > 8U && (world % 8U) == 0U) {
        assert(wideRank0 == 3U * narrowRank0);
    }
    std::cout << "OK world=" << world << " totalQps=" << totalQps << " lanes=" << lanes
              << " ch/rank=" << channelsRank0 << " cross_token_W:N=" << wideRank0 << ":" << narrowRank0 << "\n";
}

}  // namespace

int main()
{
    for (uint32_t world : {8U, 16U, 24U, 32U, 48U, 64U, 96U, 128U}) {
        for (uint32_t totalQps : {32U, 56U}) {
            for (uint32_t lanes : {4U, 2U, 1U}) {
                VerifyWorld(world, 8U, totalQps, lanes);
            }
        }
    }
    // Non-8 ranksPerNode fallback check
    VerifyWorld(4U, 4U, 32U, 4U);
    VerifyWorld(16U, 4U, 56U, 2U);
    return 0;
}
