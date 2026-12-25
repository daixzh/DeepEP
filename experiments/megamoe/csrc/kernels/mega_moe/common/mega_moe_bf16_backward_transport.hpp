// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

namespace MegaMoeBF16Impl {
// The caller already selected an immutable GM band and the UDMA stage bit.
// Do not use this gate for the ring path or change its producer count.
template <class Tiling>
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool UseEp32Bf16BackwardBandDrain(const Tiling& t, uint32_t workers)
{
    return workers == 32U && t.epWorldSize == 32U && t.dispatchRanksPerNode == 8U &&
           t.k == 3584U && t.n == 3584U && t.topK == 8U;
}
}  // namespace MegaMoeBF16Impl
