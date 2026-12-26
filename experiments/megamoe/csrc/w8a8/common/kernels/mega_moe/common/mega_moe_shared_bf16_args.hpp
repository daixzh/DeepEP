// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeImpl {
struct SharedMXPair {
    uint64_t data, scale;
};
enum class SharedWaveFlag : uint32_t { InputHandshake, GateUpDone, ActivationDone, RoutedTilePending, Count };
enum class Bf16SharedForwardFlag : uint32_t { RouteReady, GateUpDone, RoutedTileSubmitted, ActivationDone, Count };
constexpr uint32_t kBf16SharedDownRows = 128;
constexpr uint32_t kBf16SharedDownColumns = 256;
#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
constexpr uint32_t kMxSharedBackwardRows = 256;
#endif
// One dense shared MLP on local tokens. Gate and Up occupy separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dxGate, dxUp, dw1, dw2;
    uint32_t m, h, f, recompute;
    float limit;
#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
    uint32_t useRoutedQuantizedInput;
    uint32_t quantizeBackwardTokens;
    uint32_t separateOutput;  // Shared Y and dX have independent destinations.
#else
    // Reuse the original 32-bit flag slot so the forward and BF16 parameter ABI stays intact.
    uint8_t useRoutedQuantizedX, useRoutedQuantizedDy, quantizeBackwardTokens, waitSharedFeatures;
#endif
    SharedMXPair mxX, mxW1, mxW2, mxActivation;
    SharedMXPair mxDy, mxW1T, mxW2T, mxXToken, mxDyToken;
    SharedMXPair mxDz, mxDzToken, mxActivationToken;
    uint64_t waveFlags;
    uint32_t fp32WeightGrad;
    uint32_t transposeWeightGrad;
    // Optional persisted MXFP8 planes. gateUp is then forward-only BF16 scratch.
    uint64_t savedGateUp;
#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
    uint32_t rowMajorForward;
    uint32_t interleavedDgrad;
#else
    uint32_t separateOutput;  // Shared Y and dX have independent destinations.
    // These two flags occupy trailing padding. Forward and dgrad layouts
    // are independent of each other and of the master-gradient layout.
    uint8_t rowMajorForward;
    uint8_t interleavedDgrad;
#endif
};

#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t SharedBackwardWaveCounters(const SharedBF16Args& args)
{
    if (!args.f) return 0;
    // MX weights have no BF16 address; routed MX dY is installed on-device.
    const uint64_t rows = args.mxDy.data || args.useRoutedQuantizedInput
                              ? kMxSharedBackwardRows : kBf16SharedDownRows;
    const uint64_t groups = (uint64_t(args.m) + rows - 1) / rows;
    // dHp and dZ use separate banks. Fused dY and recomputed X each publish another.
    const uint64_t banks = 2U + (args.quantizeBackwardTokens ? 1U + args.recompute : 0U);
    return banks * groups;
}
#endif
}  // namespace MegaMoeImpl
