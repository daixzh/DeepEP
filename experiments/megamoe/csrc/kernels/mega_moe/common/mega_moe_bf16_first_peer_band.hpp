// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include "csrc/kernels/common/mega_moe_peer_rows.hpp"

namespace MegaMoeBF16Impl::Wave {
struct FirstPeerBand {
    uint32_t begin, rows;
};

// Only for a complete, unclipped EP32 expert slice. The whole-slice
// PeerTransferCursor packs each source contiguously in GetDispatchPeer order.
// Preserve that physical order; rotate which worker reads a whole peer band.
template <class Counts>
MEGA_MOE_PEER_HOST_DEVICE inline FirstPeerBand SelectFirstPeerBand(
    const Counts& counts, uint32_t expert, uint32_t worker, uint32_t rank)
{
    constexpr uint32_t peers = 32, ranksPerNode = 8, width = 4, bands = peers / width;
    const uint32_t band = (worker + peers - (expert * bands) % peers) % peers;
    if (band >= bands) return {};
    const uint32_t lo = band * width, hi = lo + width;
    FirstPeerBand result{};
    for (uint32_t i = 0; i < hi; ++i) {
        const uint32_t rows = counts.Get(MegaMoeImpl::GetDispatchPeer(i, rank, peers, ranksPerNode));
        if (i < lo) result.begin += rows;
        else result.rows += rows;
    }
    return result;
}
}  // namespace MegaMoeBF16Impl::Wave
