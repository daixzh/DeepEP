// Copyright (c) 2026, Lu Lu
#pragma once

#include "host_utils.hpp"
#include "shared_bf16_mx.hpp"

namespace deepep::megamoe_flexbal {
struct SharedLaunchPolicy {
    using Args = MegaMoeImpl::SharedBF16Args;
    using Allocations = StreamAllocations;
    static constexpr bool kNative = false;

    static int64_t BackwardCounters(const Args& args, bool)
    {
        return static_cast<int64_t>(MegaMoeImpl::SharedBackwardWaveCounters(args));
    }
};

struct SharedBF16Launch : megamoe::shared::W8A8Launch<SharedLaunchPolicy> {
    using W8A8Launch::W8A8Launch;
};
}  // namespace deepep::megamoe_flexbal
