// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

/*!
 * \file mega_moe_bf16_tiling.hpp
 * \brief Shared tiling parameters and constants for MegaMoE BF16 training.
 */

#ifndef MEGA_MOE_BF16_TILING_HPP
#define MEGA_MOE_BF16_TILING_HPP

#include <cstdint>
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

// P1 GMM2-grad writes one FP32 dP partial per packed row and F tile.
// P6 reduces the partials for each row.
// Host workspace sizing and the device epilogue use the same F-tile width.
constexpr uint32_t BACKWARD_DP_PARTIAL_TILE_N = 256U;

// SwiGLU activation clamp limit (dsv4 swiglu_limit): gate = min(gate, L),
// up = clamp(up, -L, L). FLT_MAX disables the clamp.
static constexpr float kMegaMoeSwigluLimitDisabled = 3.402823466e+38F;

// Per-plan training options share the existing runtime mask. The skew cut
// remains a per-call override and must not replace the plan's layout bits.
enum MegaMoeBf16Switch : uint32_t {
    kMegaMoeBf16SkewPeerCut = 1U << 0,
    kMegaMoeBf16ClearBwdControl = 1U << 1,
    kMegaMoeBf16SourceReplay = 1U << 2,
    kMegaMoeBf16ExpertBackwardPipeline = 1U << 3,
    kMegaMoeBf16XRelay = 1U << 4,
    // Per-call switches. The plan and its scratch layout are independent of the selected stages.
    kMegaMoeBf16BalanceSwiglu = 1U << 5,
    kMegaMoeBf16BalanceDw = 1U << 6,
    kMegaMoeBf16ExpertDx = 1U << 7,
};

constexpr uint32_t ExpertBackwardStages(uint32_t mask)
{
    return ((mask & 1U) ? kMegaMoeBf16BalanceSwiglu : 0U) | ((mask & 2U) ? kMegaMoeBf16BalanceDw : 0U) |
           ((mask & 4U) ? kMegaMoeBf16ExpertDx : 0U);
}

struct MegaMoeBf16TilingData {
    uint32_t expertPerRank;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t epWorldSize;
    uint32_t blockNumPerEP;  // if blockNumPerEP < dispatchRows, then dispatchRows is invalid
    uint32_t maxOutputSize;
    uint32_t rankId;
    uint32_t topK;
    int32_t dispatchRows;
    uint8_t groupListType;
    bool transX;
    bool transW;
    bool transW2;
    // dsv4 swiglu_limit clamp; kMegaMoeSwigluLimitDisabled disables it.
    float swigluLimit;
    // Effective BF16 save policy: 1=none, 2=BF16, 3=MXFP8.
    uint32_t savedGateUpMode{2};
    // The Host selects the token-count exchange from EP size and the number of local experts.
    // Dense exchanges the full count table. Compact sends peer-specific counts and prefixes.
    // 0=dense, 1=compact. Experimental variants always keep this at zero.
    uint32_t compactTokenCountExchange{0};
    // TopK weights and their gradients: 0=BF16, 1=FP32. GMM operands stay BF16.
    uint32_t topkWeightType{0};
    uint32_t mGroupsPerWave{0};
    // Reserved (always 0: unified interleaved GMM1/GMM2 Wave schedule, aligned with W8A8).
    uint32_t forwardSchedule{0};
    // Training multiplies p before GMM2; inference weights each route during Unpermute.
    uint32_t routeWeightBeforeGmm2{1};
    uint32_t backwardSplitExperts{0};
    uint32_t kimiSiTU{0};
    uint32_t dispatchRanksPerNode{0};
    uint32_t udmaStages{0};
    uint32_t udmaQps{0};
    uint32_t doubleBufferDxUnpermute{0};
    uint32_t homeCount{0};
    uint32_t replicaWeightOffset{0};
    uint32_t restoreReplicasInKernel{0};
    uint64_t homeWeights[2]{};
    uint64_t peerHomeWeights{0};
    uint64_t replaySourceX{0};
    uint64_t plannerStatus{0};  // Forward admission, one completion word per EP rank.
    uint32_t bf16Switches{0};   // Runtime MegaMoeBf16Switch mask; 0 keeps the baseline.
    MegaMoeImpl::SharedBF16Args shared{};
    // Nonzero only when a remote node needs an X proxy.
    uint64_t xRelayBase{0};
    // Call-local dHp/Hp plane for source replay. Not part of the saved activation.
    uint64_t replayHp{0};
};
#endif
