#pragma once

#include <cstdlib>
#include <string_view>
#include "shmem.h"

#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
namespace deepep::megamoe_flexbal::bench {
#else
namespace deepep::megamoe_native::bench {
#endif
inline void AlignLaunch(aclrtStream stream, bool training = true)
{
    if (!training) return;
    const char* value = std::getenv("DEEPEP_MEGAMOE_LAUNCH_BARRIER");
    if (value && (std::string_view(value) == "1" || std::string_view(value) == "ON")) {
        aclshmemx_barrier_all_on_stream(stream);
    }
}
}  // namespace
