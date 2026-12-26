// Copyright (c) 2026, Lu Lu
#pragma once

#include "host_utils.hpp"
#include "shared_bf16_mx.hpp"

namespace deepep::megamoe_native {
struct SharedLaunchPolicy {
    using Args = MegaMoeImpl::SharedBF16Args;
    using Allocations = StreamAllocations;
    static constexpr bool kNative = true;

    static int64_t BackwardCounters(const Args& args, bool mx)
    {
        const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
        const int64_t groups = (args.m + rows - 1) / rows;
        return (args.quantizeBackwardTokens ? 3 : 2) * groups;
    }
};

struct SharedBF16Launch : megamoe::shared::W8A8Launch<SharedLaunchPolicy> {
    using W8A8Launch::W8A8Launch;
};
}  // namespace deepep::megamoe_native
