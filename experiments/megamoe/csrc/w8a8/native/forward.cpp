// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "w8a8_forward_setup.hpp"

namespace deepep::megamoe_native {

W8A8ForwardState Plan::training_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor p, torch::Tensor w1,
                                        torch::Tensor w2, torch::Tensor s1, torch::Tensor s2, torch::Tensor out,
                                        double limit, const std::string& save_gate_up, bool save_dispatched_x,
                                        bool capture_timer, bool fp32_topk, const StreamAllocations& inputs,
                                        const std::vector<torch::Tensor>& shared, bool dispatch_bf16,
                                        uint32_t udma_stages)
{
    const int64_t m = tiling_.bs, n = tiling_.hiddenDim;
    const int64_t e = tiling_.moeExpertPerRank, k = tiling_.topK, capacity = tiling_.maxOutputSize;
    auto tiling = tiling_;
    const auto stream = c10_npu::getCurrentNPUStream();
    auto saved = PrepareW8A8Forward(tiling, workspace_.device(), x, ids, p, w1, w2, s1, s2, out, e, limit,
                                    save_gate_up, save_dispatched_x, fp32_topk, dispatch_bf16, inputs, stream,
                                    udma_stages);
    auto ptr = [](const torch::Tensor& t) { return t.defined() ? static_cast<uint8_t*>(t.data_ptr()) : nullptr; };
    if (stream.unwrap() != training_plan_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context_.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    SharedBF16Launch local(shared, x, limit, inputs, false, false, platform_.block_dim);
    if (save_dispatched_x && dispatch_bf16) {
        TORCH_CHECK(fits_bf16_dispatch_, "Insufficient symmetric window for saved BF16 Dispatch");
        ConfigureSavedBf16Dispatch(tiling, platform_.ub);
    }
    if (local.args.f) ConfigureSharedWaveRouting(tiling, platform_.ub);
    ConfigureW8A8Dispatch(tiling);
    if (capture_timer) {
        const int64_t sharedElements = local.args.f ? m * local.args.f : 0;
        saved.timer = AllocateW8A8Timer(x, platform_.aic, capacity, n / 2, e, k, fp32_topk, false,
                                        !saved.gate_up.defined(), sharedElements);
    }
    auto staging = torch::empty({W8ForwardStagingBytes(tiling)}, x.options().dtype(torch::kUInt8));
    staging.narrow(0, 0, W8ForwardReadyBytes(tiling)).zero_();
    deepep::megamoe_native::bench::AlignLaunch(stream.stream());
    mega_moe_w8a8_training_forward_do(
        platform_.block_dim, platform_.ub, stream.stream(), ptr(context_), ptr(x), ptr(ids), ptr(p), ptr(w1), ptr(w2),
        ptr(s1), ptr(s2), ptr(out), ptr(saved.counts), ptr(workspace_), ptr(saved.dispatch), ptr(saved.scales),
        ptr(saved.routes), ptr(saved.gate_up), ptr(staging), reinterpret_cast<const uint8_t*>(&tiling), ffts_,
        ptr(saved.timer), &local.args);
    return saved;
}

}  // namespace deepep::megamoe_native
