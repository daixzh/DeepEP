// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// FP32 SwiGLU -> MXFP8 (E4M3FN, scale_alg=1) direct row-axis and column-axis kernels.
// Eliminates intermediate BF16 rounding of weighted/unweighted SwiGLU activations
// in both forward (act_row) and backward (act_col) W8A8 training paths.
#ifndef DEEPEP_MEGAMOE_SWIGLU_FP32_MXFP8_QUANT_HPP
#define DEEPEP_MEGAMOE_SWIGLU_FP32_MXFP8_QUANT_HPP

#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>
#include "kernel_operator.h"

namespace MegaMoeImpl {
namespace MxQuant {

// Helper: quantize one 64-element FP32 vector (two 32-element MX groups) to
// E4M3FN + two packed E8M0 scale bytes using exact scale_alg=1 (no 1e-4 floor).
__simd_callee__ inline void QuantizeFp32Pair64Row(__ubuf__ uint8_t* output, __ubuf__ int16_t* scalePair,
                                                  vector_float value, vector_bool groupMask, vector_bool pairMask,
                                                  vector_uint32_t highGroup, vector_uint32_t exponentMask,
                                                  vector_uint32_t maxFp8Exp, vector_uint32_t invBias,
                                                  vector_uint32_t nanScale, vector_uint32_t zeroU32)
{
    vector_uint32_t bits[2];
    asc_abs(reinterpret_cast<vector_float&>(bits[0]), value, pairMask);
    asc_gather(bits[1], bits[0], highGroup);
#pragma unroll
    for (uint32_t group = 0; group < 2; ++group) {
        asc_reduce_max(bits[group], bits[group], groupMask);
        asc_duplicate(bits[group], bits[group], pairMask);
    }
    asc_select(bits[0], bits[0], bits[1], groupMask);

    // Exact scale_alg=1:
    //   finite = amax_u32 < 0x7f800000
    //   rounded = (amax_u32 + 0x001fffff) & 0x7f800000
    //   shared = max(rounded, 0x04000000) - 0x04000000   (in [0, 0x7b800000] for finite FP32)
    //   e8m0 = finite ? (shared >> 23) : 0xFF
    //   invScale = finite ? (0x7f000000 - shared) : 0.0f
    vector_bool finiteMask = asc_lt(bits[0], exponentMask, pairMask);
    asc_add_scalar(bits[0], bits[0], 0x001fffffu, pairMask);
    asc_and(bits[0], bits[0], exponentMask, pairMask);
    asc_max_scalar(bits[0], bits[0], 0x04000000u, pairMask);
    asc_sub(bits[0], bits[0], maxFp8Exp, pairMask);

    vector_uint32_t invScale;
    asc_sub(invScale, invBias, bits[0], pairMask);
    value = asc_select(value, reinterpret_cast<vector_float&>(zeroU32), finiteMask);
    invScale = asc_select(invScale, zeroU32, finiteMask);
    asc_mul(value, value, reinterpret_cast<vector_float&>(invScale), pairMask);

    vector_fp8_e4m3fn_t quantized;
    asc_float2e4m3_rn_sat(quantized, value, pairMask, ASC_DISPERSE_FIRST_QUARTER);
    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output),
                                reinterpret_cast<vector_uint32_t&>(quantized), pairMask);

    asc_shiftright_scalar(bits[0], bits[0], 23, pairMask);
    bits[0] = asc_select(bits[0], nanScale, finiteMask);
    asc_gather(bits[1], bits[0], highGroup);
    vector_uint8_t packed, unused;
    asc_intlv(packed, unused, reinterpret_cast<vector_uint8_t&>(bits[0]),
              reinterpret_cast<vector_uint8_t&>(bits[1]));
    asc_storealign_1st(scalePair, reinterpret_cast<vector_int16_t&>(packed), 0);
}

// Forward SwiGLU (optional FP32 route weight) directly from BF16 gate/up -> FP32 -> row-axis MXFP8.
// Supports any 64-aligned columns. Output scales are written compactly as [rows, outputStride / 32].
template <bool ApplyRouteWeight>
__simd_vf__ inline void SwiGluFp32ToMxFp8Row(__ubuf__ bfloat16_t* gateInput, __ubuf__ bfloat16_t* upInput,
                                             __ubuf__ uint8_t* output, __ubuf__ int16_t* scales,
                                             __ubuf__ float* routeWeights, uint32_t rows, uint32_t columns,
                                             uint32_t inputStride, uint32_t outputStride, float clamp,
                                             uint32_t weightStride = 8U, uint32_t weightOffset = 3U)
{
    const vector_bool groupMask = asc_create_mask_b32(PAT_VL32);
    const vector_bool pairMask = asc_create_mask_b32(PAT_VL64);
    vector_bfloat16_t zeroBf;
    asc_duplicate_scalar(zeroBf, 0);
    vector_uint32_t zeroU32;
    asc_duplicate_scalar(zeroU32, 0u);
    vector_int32_t arange;
    vector_uint32_t highGroup, exponentMask, maxFp8Exp, invBias, nanScale, oneU32;
    asc_arange(arange, 0);
    asc_add_scalar(highGroup, reinterpret_cast<vector_uint32_t&>(arange), 32u, groupMask);
    asc_duplicate_scalar(exponentMask, 0x7f800000u);
    asc_duplicate_scalar(maxFp8Exp, 0x04000000u);
    asc_duplicate_scalar(invBias, 0x7f000000u);
    asc_duplicate_scalar(nanScale, 0x000000ffu);
    asc_duplicate_scalar(oneU32, 0x3f800000u);
    const vector_float oneFp = reinterpret_cast<vector_float&>(oneU32);

    for (uint32_t row = 0; row < rows; ++row) {
        vector_float routeWeight;
        if constexpr (ApplyRouteWeight) {
            auto pointer = routeWeights + row * weightStride + weightOffset;
            asc_loadalign_brc_postupdate(routeWeight, pointer, 1);
        }
        uint32_t col = 0;
        for (; col + 128U <= columns; col += 128U) {
            vector_bfloat16_t gateBf16, upBf16;
            vector_float gate[2], up[2], value[2];
            asc_loadalign(gateBf16, gateInput + row * inputStride + col);
            asc_loadalign(upBf16, upInput + row * inputStride + col);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[0]), reinterpret_cast<vector_bfloat16_t&>(gate[1]),
                      zeroBf, gateBf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[0]), reinterpret_cast<vector_bfloat16_t&>(up[1]),
                      zeroBf, upBf16);
#pragma unroll
            for (uint32_t pair = 0; pair < 2; ++pair) {
                asc_min_scalar(gate[pair], gate[pair], clamp, pairMask);
                asc_min_scalar(up[pair], up[pair], clamp, pairMask);
                asc_max_scalar(up[pair], up[pair], -clamp, pairMask);
                // Match CANN sigmoid_3510_impl.h + npu_swiglu: sig = 1/(1+exp(-g)), silu = g * sig.
                asc_mul_scalar(value[pair], gate[pair], -1.0f, pairMask);
                asc_exp(value[pair], value[pair], pairMask);
                asc_add_scalar(value[pair], value[pair], 1.0f, pairMask);
                asc_div(value[pair], oneFp, value[pair], pairMask);
                asc_mul(value[pair], gate[pair], value[pair], pairMask);
                asc_mul(value[pair], value[pair], up[pair], pairMask);
                if constexpr (ApplyRouteWeight) asc_mul(value[pair], value[pair], routeWeight, pairMask);
                QuantizeFp32Pair64Row(output + row * outputStride + col + pair * 64U,
                                      scales + row * (outputStride / 64U) + col / 64U + pair,
                                      value[pair], groupMask, pairMask, highGroup, exponentMask,
                                      maxFp8Exp, invBias, nanScale, zeroU32);
            }
        }
        if (col < columns) {
            // Trailing 64 columns when columns % 128 == 64.
            vector_bfloat16_t gateRaw, upRaw;
            asc_loadalign_unpack(gateRaw, gateInput + row * inputStride + col);
            asc_loadalign_unpack(upRaw, upInput + row * inputStride + col);
            vector_uint32_t gateU = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(gateRaw), 16, pairMask);
            vector_uint32_t upU = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(upRaw), 16, pairMask);
            vector_float gate = reinterpret_cast<vector_float&>(gateU);
            vector_float up = reinterpret_cast<vector_float&>(upU);
            vector_float value;
            asc_min_scalar(gate, gate, clamp, pairMask);
            asc_min_scalar(up, up, clamp, pairMask);
            asc_max_scalar(up, up, -clamp, pairMask);
            asc_mul_scalar(value, gate, -1.0f, pairMask);
            asc_exp(value, value, pairMask);
            asc_add_scalar(value, value, 1.0f, pairMask);
            asc_div(value, oneFp, value, pairMask);
            asc_mul(value, gate, value, pairMask);
            asc_mul(value, value, up, pairMask);
            if constexpr (ApplyRouteWeight) asc_mul(value, value, routeWeight, pairMask);
            QuantizeFp32Pair64Row(output + row * outputStride + col,
                                  scales + row * (outputStride / 64U) + col / 64U,
                                  value, groupMask, pairMask, highGroup, exponentMask,
                                  maxFp8Exp, invBias, nanScale, zeroU32);
        }
    }
}

// Column-axis FP32 -> MXFP8 for one 32-row x cols (cols in {64, 128}) tile.
//   fp32Tile:   [validRows, cols] FP32 (row-major, stride == cols); rows >= validRows are zero-padded.
//   pairedTmp:  [16, cols] uint16_t scratch (4 KiB for cols=128).
//   outData:    [cols, 32] uint8_t output (4 KiB for cols=128), row-major E4M3FN.
//   outScale:   [cols] uint8_t output (128 B for cols=128), E8M0 per column.
__aicore__ inline void QuantizeFp32Col32ToMxFp8(__ubuf__ float* fp32Tile, __ubuf__ uint16_t* pairedTmp,
                                                __ubuf__ uint8_t* outData, __ubuf__ uint8_t* outScale,
                                                uint32_t validRows, uint32_t cols)
{
    namespace V = AscendC::Reg;
    static constexpr V::CastTrait kCastFp32ToFp8Zero = {
        V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr V::CastTrait kCastFp32ToFp8One = {
        V::RegLayout::ONE, V::SatMode::SAT, V::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    const uint16_t cols16 = static_cast<uint16_t>(cols);
    const uint16_t valid16 = static_cast<uint16_t>(validRows);
    AscendC::SetCtrlSpr<60, 60>(0);
    if (validRows == 0U) {
        __VEC_SCOPE__
        {
            auto allU32 = V::CreateMask<uint32_t, V::MaskPattern::ALL>();
            V::RegTensor<uint32_t> zeroU32;
            V::Duplicate(zeroU32, uint32_t(0), allU32);
            const uint16_t words = static_cast<uint16_t>(cols16 * 8U);
            for (uint16_t w = 0; w < words; w += 64U) {
                V::DataCopy(reinterpret_cast<__ubuf__ uint32_t*>(outData) + w, zeroU32, allU32);
            }
            for (uint16_t c = 0; c < cols16; c += 64U) {
                V::DataCopy<uint8_t, V::StoreDist::DIST_PACK4_B32>(
                    outScale + c, reinterpret_cast<V::RegTensor<uint8_t>&>(zeroU32), allU32);
            }
        }
        return;
    }

    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float, V::MaskPattern::ALL>();
        auto allU32 = V::CreateMask<uint32_t, V::MaskPattern::ALL>();
        V::RegTensor<uint32_t> absMask, expMask, maxFp8Exp, invBias, nanU32, zeroU32;
        V::RegTensor<float> zeroFp;
        V::Duplicate(absMask, uint32_t(0x7fffffffu), allU32);
        V::Duplicate(expMask, uint32_t(0x7f800000u), allU32);
        V::Duplicate(maxFp8Exp, uint32_t(0x04000000u), allU32);
        V::Duplicate(invBias, uint32_t(0x7f000000u), allU32);
        V::Duplicate(nanU32, uint32_t(0x000000ffu), allU32);
        V::Duplicate(zeroU32, uint32_t(0u), allU32);
        V::Duplicate(zeroFp, 0.0f, all);

        for (uint16_t c = 0; c < cols16; c += 64U) {
            // Pass 1: column-wise unsigned max of |fp32| bits across validRows (<= 32).
            V::RegTensor<uint32_t> amax;
            V::Duplicate(amax, uint32_t(0u), allU32);
            for (uint16_t r = 0; r < valid16; ++r) {
                V::RegTensor<uint32_t> raw, absBits;
                V::DataCopy(raw, reinterpret_cast<__ubuf__ uint32_t*>(fp32Tile + uint32_t(r) * cols + c));
                V::And(absBits, raw, absMask, allU32);
                V::Max(amax, amax, absBits, allU32);
            }

            // Exact scale_alg=1 E8M0 and inverse scale per column.
            V::MaskReg finite, below;
            V::RegTensor<uint32_t> rounded, shared, invBits, e8m0;
            V::Compare<uint32_t, AscendC::CMPMODE::LT>(finite, amax, expMask, allU32);
            V::Adds(rounded, amax, uint32_t(0x001fffffu), allU32);
            V::And(rounded, rounded, expMask, allU32);
            V::Compare<uint32_t, AscendC::CMPMODE::LE>(below, rounded, maxFp8Exp, allU32);
            V::Select<uint32_t>(rounded, maxFp8Exp, rounded, below);
            V::Sub(shared, rounded, maxFp8Exp, allU32);

            V::Sub(invBits, invBias, shared, allU32);
            V::Select<uint32_t>(invBits, invBits, zeroU32, finite);

            V::ShiftRights(e8m0, shared, int16_t(23), allU32);
            V::Select<uint32_t>(e8m0, e8m0, nanU32, finite);
            V::DataCopy<uint8_t, V::StoreDist::DIST_PACK4_B32>(
                outScale + c, reinterpret_cast<V::RegTensor<uint8_t>&>(e8m0), allU32);

            auto& invFp = reinterpret_cast<V::RegTensor<float>&>(invBits);

            // Pass 2: quantize row pairs (2k, 2k+1) and pack {q[2k], q[2k+1]} into uint16_t.
            for (uint16_t k = 0; k < 16U; ++k) {
                const uint32_t r0 = 2U * uint32_t(k);
                const uint32_t r1 = r0 + 1U;
                V::RegTensor<uint32_t> q0u, q1u, pairU;
                if (r0 < validRows) {
                    V::RegTensor<float> v0;
                    V::RegTensor<fp8_e4m3fn_t> q0;
                    V::DataCopy(v0, fp32Tile + r0 * cols + c);
                    V::Select<float>(v0, v0, zeroFp, finite);
                    V::Mul(v0, v0, invFp, all);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(q0, v0, all);
                    q0u = reinterpret_cast<V::RegTensor<uint32_t>&>(q0);
                } else {
                    q0u = zeroU32;
                }
                if (r1 < validRows) {
                    V::RegTensor<float> v1;
                    V::RegTensor<fp8_e4m3fn_t> q1;
                    V::DataCopy(v1, fp32Tile + r1 * cols + c);
                    V::Select<float>(v1, v1, zeroFp, finite);
                    V::Mul(v1, v1, invFp, all);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(q1, v1, all);
                    q1u = reinterpret_cast<V::RegTensor<uint32_t>&>(q1);
                    V::Or(pairU, q0u, q1u, allU32);
                } else {
                    pairU = q0u;
                }
                V::DataCopy<uint16_t, V::StoreDist::DIST_PACK_B32>(
                    pairedTmp + uint32_t(k) * cols + c, reinterpret_cast<V::RegTensor<uint16_t>&>(pairU), allU32);
            }
        }
    }

    AscendC::PipeBarrier<PIPE_V>();
    // Single 16 x cols uint16_t transpose -> cols x 16 uint16_t == cols x 32 uint8_t.
    uint64_t srcList[16], dstList[16];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(pairedTmp);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(outData);
    for (uint32_t i = 0; i < 16U; ++i) {
        srcList[i] = srcBase + uint64_t(i) * cols * sizeof(uint16_t);
        dstList[i] = dstBase + uint64_t(i) * 16U * sizeof(uint16_t);
    }
    AscendC::TransDataTo5HD<uint16_t>(
        dstList, srcList, AscendC::TransDataTo5HDParams{false, false, static_cast<uint8_t>(cols / 16U), 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
}

// Pack two 32-row scale vectors (scale0[cols], scale1[cols]) into 32-byte padded UB rows
// [cols, 32B] with bytes {scale0[c], scale1[c]} at the start of each 32-byte row.
__aicore__ inline void PackAndExpandColScalePair(__ubuf__ uint16_t* paddedDst, __ubuf__ uint8_t* scale0,
                                                 __ubuf__ uint8_t* scale1, __ubuf__ uint16_t* pairScratch,
                                                 uint32_t cols)
{
    namespace V = AscendC::Reg;
    __VEC_SCOPE__
    {
        auto allU16 = V::CreateMask<uint16_t, V::MaskPattern::ALL>();
        uint32_t rem = cols;
        auto valid = V::UpdateMask<uint16_t>(rem);
        V::RegTensor<uint8_t> s0b, s1b;
        V::RegTensor<uint16_t> s0, s1, s1Hi, packed, lowByteMask;
        V::Duplicate(lowByteMask, uint16_t(0x00ffu), allU16);
        V::DataCopy<uint8_t, V::LoadDist::DIST_UNPACK_B8>(s0b, scale0);
        V::DataCopy<uint8_t, V::LoadDist::DIST_UNPACK_B8>(s1b, scale1);
        V::And(s0, reinterpret_cast<V::RegTensor<uint16_t>&>(s0b), lowByteMask, allU16);
        s1 = reinterpret_cast<V::RegTensor<uint16_t>&>(s1b);
        V::ShiftLefts(s1Hi, s1, int16_t(8), allU16);
        V::Or(packed, s0, s1Hi, allU16);
        V::DataCopy(pairScratch, packed, valid);

        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        // Expand up to 128 uint16_t pairs -> 128 rows of 16 uint16_t (32 bytes/row).
        V::RegTensor<int16_t> lanes;
        V::RegTensor<uint16_t> rowIdx, srcIdx, srcVec, outVec;
        V::Arange(lanes, int16_t(0));
        V::ShiftRights(rowIdx, reinterpret_cast<V::RegTensor<uint16_t>&>(lanes), int16_t(4), allU16);
        V::LoadAlign(srcVec, pairScratch);
        const uint16_t cols16 = static_cast<uint16_t>(cols);
        for (uint16_t r = 0; r < cols16; r += 8U) {
            V::Adds(srcIdx, rowIdx, r, allU16);
            V::Gather(outVec, srcVec, srcIdx);
            uint32_t rRem = (cols - r) * 16U;
            auto active = V::UpdateMask<uint16_t>(rRem);
            V::StoreAlign(paddedDst + r * 16U, outVec, active);
        }
    }
}

}  // namespace MxQuant
}  // namespace MegaMoeImpl

#endif  // defined(__DAV_C310__)
#endif  // DEEPEP_MEGAMOE_SWIGLU_FP32_MXFP8_QUANT_HPP
