// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "csrc/kernels/common/mega_moe_peer_rows.hpp"

struct MockCounts {
    uint32_t values[32];
    uint32_t Get(uint32_t peer) const { return values[peer]; }
};

static void Check(const MockCounts& counts, uint32_t rows)
{
    MegaMoeImpl::PeerRowLimits limits = MegaMoeImpl::GetPeerRowLimits(counts, 32);
    for (uint32_t prefix = 0; prefix <= rows + 8; ++prefix) {
        const auto reference = MegaMoeImpl::GetPeerRowCut(counts, 32, limits, prefix);
        const auto fast = MegaMoeImpl::FastPeerRowCut32(counts, limits, prefix);
        assert(fast.rounds == reference.rounds && fast.extraPeers == reference.extraPeers);
    }
    // Full transfer enumeration must match the generic cursor exactly.
    const uint32_t begin = rows / 3, end = rows;
    std::vector<MegaMoeImpl::PeerTransfer> generic, fast;
    MegaMoeImpl::PeerTransferCursor<MockCounts> slow(counts, limits, begin, end, begin, end, 32, 0, 8, false);
    MegaMoeImpl::PeerTransferCursor<MockCounts> quick(counts, limits, begin, end, begin, end, 32, 0, 8, true);
    MegaMoeImpl::PeerTransfer transfer{};
    while (slow.Next(transfer)) generic.push_back(transfer);
    while (quick.Next(transfer)) fast.push_back(transfer);
    assert(generic.size() == fast.size());
    for (size_t i = 0; i < generic.size(); ++i) {
        assert(generic[i].sourceRank == fast[i].sourceRank);
        assert(generic[i].sourceOrdinalBegin == fast[i].sourceOrdinalBegin);
        assert(generic[i].rowCount == fast[i].rowCount);
        assert(generic[i].destinationRow == fast[i].destinationRow);
    }
}

int main()
{
    MockCounts counts{};
    // Balanced and boundary cases.
    for (uint32_t value : {0U, 1U, 17U, 128U}) {
        for (uint32_t p = 0; p < 32; ++p) counts.values[p] = value;
        Check(counts, value * 32);
    }
    // Skewed distributions including zero-count peers and 2-3 hot peers.
    std::mt19937 rng(12345);
    for (int trial = 0; trial < 200; ++trial) {
        uint32_t rows = 0;
        for (uint32_t p = 0; p < 32; ++p) {
            const uint32_t r = rng() % 5;
            uint32_t v = 0;
            if (r == 0) v = 0;
            else if (r == 1) v = 1 + rng() % 64;
            else if (r == 2) v = 64 + rng() % 512;
            else if (r == 3) v = 512 + rng() % 4096;
            else v = 4096 + rng() % 8192;
            counts.values[p] = v;
            rows += v;
        }
        Check(counts, rows);
    }
    // One heavy peer plus small remainder.
    counts.values[0] = 32768;
    for (uint32_t p = 1; p < 32; ++p) counts.values[p] = p;
    Check(counts, 32768 + 31 * 16);
    std::cout << "PASS BF16 fast 32-peer skew cut matches generic cuts\n";
}
