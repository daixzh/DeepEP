// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_PLAN_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_PLAN_HD
#endif

namespace MegaMoeUdmaPlan {

// 2-bit sparse QP mode stored in udmaStages bits [30..31].
enum SparseMode : uint32_t {
    kDense = 0U,
    kSparse4 = 1U,  // 4 token QPs / remote peer (1 full 3:1 quartet)
    kSparse2 = 2U,  // 2 token QPs / remote peer (half quartet, 3:1 across rank)
    kSparse1 = 3U,  // 1 token QP  / remote peer (3:1 across rank)
};

constexpr uint32_t kTokenWorkers = 32U;
constexpr uint32_t kWeightQuartets = 6U;
constexpr uint32_t kMinWeightQps = kWeightQuartets * 4U;  // 24 QPs (32..55)

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseLanesFromMode(uint32_t mode)
{
    switch (mode & 3U) {
        case kSparse4: return 4U;
        case kSparse2: return 2U;
        case kSparse1: return 1U;
        default: return 0U;
    }
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseModeFromLanes(uint32_t lanes)
{
    switch (lanes) {
        case 4U: return kSparse4;
        case 2U: return kSparse2;
        case 1U: return kSparse1;
        default: return kDense;
    }
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool SparseActive(uint32_t workers, uint32_t lanes)
{
    return workers == kTokenWorkers && (lanes == 4U || lanes == 2U || lanes == 1U);
}

// Multi-node intra-node peers use MTE when sparse mode is enabled.
// Single-node EP (world <= ranksPerNode) keeps sparse UDMA active so EP8
// exercises the full sparse UDMA data plane end-to-end.
MEGA_MOE_UDMA_PLAN_HD constexpr bool IsIntraNodePeer(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode)
{
    return ranksPerNode > 0U && world > ranksPerNode && (world % ranksPerNode) == 0U &&
           (rank / ranksPerNode) == (peer / ranksPerNode);
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool UseUdmaForPeer(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode, uint32_t lanes)
{
    if (peer == rank) return false;
    if (lanes == 0U) return true;
    return !IsIntraNodePeer(rank, peer, world, ranksPerNode);
}

// Symmetric XOR quartet in [0, 7]. For ranksPerNode == 8, every remote node's
// 8 ranks map bijectively onto all 8 quartets for any multiple-of-8 world size.
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerQuartet(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    const uint32_t d = rank ^ peer;
    if (ranksPerNode == 8U) {
        return ((d & 7U) ^ (d >> 3U)) & 7U;
    }
    return (d ^ (d >> 3U)) & 7U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerHalf(uint32_t rank, uint32_t peer)
{
    const uint32_t d = rank ^ peer;
    return (d ^ (d >> 3U) ^ (d >> 4U)) & 1U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerSlot(uint32_t rank, uint32_t peer)
{
    const uint32_t d = rank ^ peer;
    return ((d & 3U) ^ (d >> 3U) ^ (d >> 5U)) & 3U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightQuartet(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    const uint32_t d = rank ^ peer;
    const uint32_t mix = (ranksPerNode == 8U) ? ((d & 7U) ^ (d >> 3U)) : (d ^ (d >> 3U));
    return mix % kWeightQuartets;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t DenseMask(uint32_t qps)
{
    return qps == 0U ? 0ULL : (qps >= 64U ? ~uint64_t{0} : ((uint64_t{1} << qps) - 1ULL));
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t TokenPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode, uint32_t tokenQps, uint32_t lanes)
{
    if (rank == peer || tokenQps == 0U) return 0ULL;
    if (!SparseActive(tokenQps, lanes)) return DenseMask(tokenQps);
    const uint32_t g = SparsePeerQuartet(rank, peer, ranksPerNode);
    if (IsIntraNodePeer(rank, peer, world, ranksPerNode)) {
        // SHMEM requires a non-zero symmetric mask for every remote peer even
        // when intra-node data traffic uses MTE.
        return uint64_t{1} << (4U * g);
    }
    if (lanes == 4U) return uint64_t{0xFULL} << (4U * g);
    if (lanes == 2U) {
        const uint32_t half = SparsePeerHalf(rank, peer);
        return uint64_t{0x3ULL} << (4U * g + 2U * half);
    }
    const uint32_t slot = SparsePeerSlot(rank, peer);
    return uint64_t{1} << (4U * g + slot);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t WeightPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    if (rank == peer || totalQps <= tokenQps) return 0ULL;
    const uint32_t weightQps = totalQps - tokenQps;
    if (!SparseActive(tokenQps, lanes) || weightQps < kMinWeightQps) {
        return DenseMask(totalQps) & ~DenseMask(tokenQps);
    }
    if (IsIntraNodePeer(rank, peer, world, ranksPerNode)) {
        // Intra-node replica weights use MTE; the token anchor bit keeps the
        // peer's SHMEM mask non-zero.
        return 0ULL;
    }
    const uint32_t wg = SparsePeerWeightQuartet(rank, peer, ranksPerNode);
    const uint32_t base = tokenQps + 4U * wg;
    if (lanes == 4U) return uint64_t{0xFULL} << base;
    if (lanes == 2U) {
        const uint32_t half = SparsePeerHalf(rank, peer);
        return uint64_t{0x3ULL} << (base + 2U * half);
    }
    const uint32_t slot = SparsePeerSlot(rank, peer);
    return uint64_t{1} << (base + slot);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t FullPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    return TokenPeerMask(rank, peer, world, ranksPerNode, tokenQps, lanes) |
           WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, lanes);
}

// Device helper: returns true iff `qp` belongs to `peer`'s sparse token mask,
// and outputs a bijective lane index in [0, lanes).
MEGA_MOE_UDMA_PLAN_HD constexpr bool TokenPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t workers, uint32_t lanes, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, lanes)) return false;
    const uint64_t mask = TokenPeerMask(rank, peer, world, ranksPerNode, workers, lanes);
    if (qp >= workers || ((mask >> qp) & 1ULL) == 0ULL) return false;
    if (lanes == 4U) lane = qp & 3U;
    else if (lanes == 2U) lane = qp & 1U;
    else lane = 0U;
    return true;
}

// Device helper: returns true iff weight `qp` (>= tokenQps) belongs to `peer`'s
// sparse replica weight mask, and outputs a bijective lane index in [0, lanes).
MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, lanes)) return false;
    const uint64_t mask = WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, lanes);
    if (qp < tokenQps || qp >= totalQps || ((mask >> qp) & 1ULL) == 0ULL) return false;
    const uint32_t rel = qp - tokenQps;
    if (lanes == 4U) lane = rel & 3U;
    else if (lanes == 2U) lane = rel & 1U;
    else lane = 0U;
    return true;
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightQpSelected(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t lanes)
{
    if (lanes == 0U) return true;
    uint32_t lane = 0U;
    return WeightPeerLane(rank, peer, qp, world, ranksPerNode, tokenQps, totalQps, lanes, lane);
}

}  // namespace MegaMoeUdmaPlan

#undef MEGA_MOE_UDMA_PLAN_HD
