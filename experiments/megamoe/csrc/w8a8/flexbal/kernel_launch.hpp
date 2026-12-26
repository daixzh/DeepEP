// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include <cstdint>
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

// Host 和 Bisheng 共享唯一入口声明；FP8 scale 非空时绕过输入量化。
extern "C" void mega_moe_w8a8_inference_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* ids, uint8_t* p, uint8_t* w1, uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts,
    uint8_t* workspace, uint8_t* staging, const uint8_t* tiling_host, uint64_t ffts_addr,
    const MegaMoeImpl::SharedBF16Args* shared);

extern "C" void mega_moe_w8a8_training_forward_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context,
                                                  uint8_t* x, uint8_t* ids, uint8_t* p, uint8_t* w1, uint8_t* w2,
                                                  uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts,
                                                  uint8_t* workspace, uint8_t* dispatch, uint8_t* scales,
                                                  uint8_t* routes, uint8_t* gate_up, uint8_t* staging, const uint8_t* tiling_host,
                                                  uint64_t ffts_addr, uint8_t* timer,
                                                  const MegaMoeImpl::SharedBF16Args* shared, MegaMoeBalance::ReplicaDescriptor replica);

namespace MegaMoeTrainW8A8 {
struct TrainParams;
}

extern "C" void mega_moe_w8a8_backward_do(uint32_t blocks, uint32_t ub_bytes, void* stream,
                                          const MegaMoeTrainW8A8::TrainParams* params, uint64_t ffts, uint8_t* timer);
