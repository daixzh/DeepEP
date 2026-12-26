// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

#include "w8a8_backward_setup.hpp"

namespace deepep::megamoe_native {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> W8A8BackwardPlan::backward(
    torch::Tensor dy, torch::Tensor packed_p, torch::Tensor dispatch, c10::optional<torch::Tensor> scales,
    torch::Tensor maps, torch::Tensor offsets, const std::vector<torch::Tensor>& compressed,
    const std::vector<torch::Tensor>& weight_pairs, double limit, bool capture_timer, const StreamAllocations& inputs,
    const std::vector<torch::Tensor>& shared, bool recompute_shared, bool source_replay,
    const std::vector<torch::Tensor>& token_pair, bool dispatch_bf16, uint32_t udma_stages, bool transpose_weight_grad,
    bool fp32_weight_grad, const std::vector<torch::Tensor>& weight_grad_out, int64_t token_pitch_rows)
{
    using namespace MegaMoeTrainW8A8;
    const int64_t e = experts_, h = hidden_, f = ffn_, k = topk_;
    const int64_t n = dy.size(0), r = maps.size(0);
    const bool raw = dispatch.scalar_type() == torch::kBFloat16;
    // The two raw BF16 planes have neither scale nor mask tensors.
    const uint32_t save_mode = compressed.empty() ? kSaveNone : (compressed.size() == 2 ? kSaveBf16 : kSaveMxFp8);
    const bool recompute = !HasSavedGateUp(save_mode);
    TORCH_CHECK(n > 0 && n <= max_tokens_ && r <= int64_t(world_) * max_tokens_ * std::min(experts_, topk_) &&
                    std::isfinite(limit) && limit >= 0 && limit <= std::numeric_limits<float>::max(),
                "Invalid W8A8 backward shape or activation limit");
    TORCH_CHECK(generation_ < (1U << 31) - 1U, "W8A8 backward generation exhausted");
    const auto p_type = packed_p.scalar_type();
    const auto device = peers_.device();
    constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
    constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
    const W8A8BackwardInputs operands{dy, packed_p, dispatch, scales, maps, offsets, compressed, weight_pairs,
                                       token_pair, shared};
    operands.CheckDispatch(device, e, h, k, world_, max_tokens_, window_bytes_, source_replay, recompute,
                           r);
    const auto mapStride = maps.size(1);
    TORCH_CHECK(weight_pairs.size() == (recompute ? 6 : 4), "Wrong weight directions for W8A8 backward");
    const bool rowMajorRecompute = operands.CheckWeights(device, e, h, f, e, save_mode, limit);

    const auto stream = c10_npu::getCurrentNPUStream();
    auto address = [](const torch::Tensor& tensor) { return reinterpret_cast<uint64_t>(tensor.data_ptr()); };
    auto inputAddress = [&](const torch::Tensor& tensor) {
        inputs.RecordIfForeign(tensor);
        return address(tensor);
    };
    // Scratch and outputs are allocated and last used here on the launch stream.
    std::vector<torch::Tensor> temporaries;
    temporaries.reserve(19);  // Includes BF16 redispatch with Gate/Up recomputation.
    auto scratch = [&](torch::IntArrayRef shape, torch::ScalarType dtype) {
        const auto& tensor = temporaries.emplace_back(torch::empty(shape, dy.options().dtype(dtype)));
        return address(tensor);
    };

    auto dx = torch::empty_like(dy);
    auto dp = torch::empty({n, k}, dy.options().dtype(p_type));
    const bool has_grad_out = !weight_grad_out.empty();
    auto [dw1, dw2] = PrepareWeightGradients(dy, e, h, f, transpose_weight_grad, fp32_weight_grad, weight_grad_out);
    TrainParams a{};
    a.transposeWeightGrad = transpose_weight_grad;
    a.fp32WeightGrad = fp32_weight_grad;
    a.rowMajorRecomputeWeight = rowMajorRecompute;
    const auto replaySourceX = source_replay && recompute_shared ? reinterpret_cast<uint64_t>(dispatch.data_ptr()) : 0;
    SharedBF16Launch local(shared, dy, limit, inputs, true, recompute_shared, platform_.aic, fp32_weight_grad,
                           true, !dispatch_bf16, replaySourceX);
    a.shared = local.args;
    operands.CheckAliases(dw1, dw2, has_grad_out, a.shared.mxDy.data || a.shared.useRoutedQuantizedDy);
    a.rank = rank_;
    a.world = world_;
    a.ranksPerNode = ranks_per_node_;
    a.tokens = n;
    a.maxTokens = max_tokens_;
    a.hidden = h;
    a.ffn = f;
    a.topk = k;
    a.experts = e;
    a.capacity = r;
    a.mapStride = mapStride;
    a.saveMode = save_mode;
    a.limit = static_cast<float>(limit);
    a.topkWeightType = p_type == torch::kFloat32;
    if (stream.unwrap() != peers_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(peers_.storage().data_ptr(), stream);
    }
    a.peers = address(peers_);
    a.udmaStages = W8A8TrainingTransport(udma_stages);
    a.dispatchBf16 = dispatch_bf16;
    a.dyRowBytes = W8A8MxRowBytes(a.udmaStages, MegaMoeTransport::BackwardDispatch, a.hidden, dispatch_bf16);
    if (source_replay)
        a.replayRowBytes = W8A8MxRowBytes(a.udmaStages, MegaMoeTransport::BackwardRedispatch, a.hidden, dispatch_bf16);
    a.x = inputAddress(dy);
    a.packedP = inputAddress(packed_p);
    if (raw) {
        if (source_replay) a.replaySourceX = inputAddress(dispatch);
        if (dispatch_bf16) {
            a.replayRows = source_replay ? scratch({r, h}, torch::kBFloat16) : inputAddress(dispatch);
        } else if (!source_replay) {
            a.replayRows = inputAddress(dispatch);
        }
        if (a.replayRowBytes) {
            a.xq = scratch({r, a.replayRowBytes}, torch::kUInt8);
            a.sx = a.xq + h;
        } else if (recompute || !dispatch_bf16) {
            a.xq = scratch({r, h}, fp8);
            a.sx = scratch({r, h / 32}, e8m0);
        }
    } else if (scales) {
        a.xq = inputAddress(dispatch);
        a.sx = inputAddress(*scales);
    }
    a.maps = inputAddress(maps);
    a.offsets = inputAddress(offsets);
    a.w1b = inputAddress(weight_pairs[0]);
    a.s1b = inputAddress(weight_pairs[1]);
    a.w2b = inputAddress(weight_pairs[2]);
    a.s2b = inputAddress(weight_pairs[3]);
    if (recompute) {
        a.w1 = inputAddress(weight_pairs[4]);
        a.s1 = inputAddress(weight_pairs[5]);
        a.gate = scratch({r, f}, torch::kBFloat16);
        a.up = scratch({r, f}, torch::kBFloat16);
    } else if (save_mode == kSaveBf16) {
        a.gate = inputAddress(compressed[0]);
        a.up = inputAddress(compressed[1]);
    } else {
        a.gateq = inputAddress(compressed[0]);
        a.sqg = inputAddress(compressed[1]);
        a.upq = inputAddress(compressed[2]);
        a.squ = inputAddress(compressed[3]);
        if (limit > 0) {
            a.gateHigh = inputAddress(compressed[4]);
            a.upLow = inputAddress(compressed[5]);
            a.upHigh = inputAddress(compressed[6]);
        }
    }
    a.output = address(dx);
    a.dpOutput = address(dp);
    a.dw1 = has_grad_out ? inputAddress(dw1) : address(dw1);
    a.dw2 = has_grad_out ? inputAddress(dw2) : address(dw2);
    // Receive BF16 dY for token-direction quantization independently of dHp.
    if (dispatch_bf16) a.deff = scratch({r, h}, torch::kBFloat16);
    // Saved Gate/Up modes reuse each consumed dHp tile for half of its FP32 dP products.
    // Recompute mode retains dHp and forms the products during row reduction.
    a.db = scratch({r, f}, torch::kBFloat16);
    a.hp = recompute ? a.db : scratch({r, f}, torch::kBFloat16);
    // Expert-local feature-format dY is overwritten by dX after dW2 drains.
    a.packedY = scratch({r, h}, torch::kBFloat16);
    a.dzq = scratch({r, 2 * f}, torch::kUInt8);
    a.sz = scratch({r, 2 * f / 32}, torch::kUInt8);
    // The caller already has per-expert counts. A missing or smaller hint
    // cannot reduce the storage needed by the original 64-row K layout.
    const int64_t base_rows = AlignUp(r + e * 63, int64_t{64});
    const bool internal_pitch = token_pair.empty() && e <= kMaxCachedExperts;
    TORCH_CHECK(token_pitch_rows >= 0 && token_pitch_rows % 128 == 0 && token_pitch_rows <= r + 255 * e,
                "Invalid W8A8 token-axis scratch row count");
    const int64_t padded = internal_pitch ? std::max(base_rows, token_pitch_rows) : base_rows;
    TORCH_CHECK(padded <= std::numeric_limits<uint32_t>::max(), "W8A8 token-axis row offsets overflow");
    a.tokenCapacity = padded;
    a.tokenXProvided = !token_pair.empty();
    a.xt = a.tokenXProvided ? inputAddress(token_pair[0]) : scratch({padded * h}, torch::kUInt8);
    a.sxt = a.tokenXProvided ? inputAddress(token_pair[1]) : scratch({padded * h / 32}, torch::kUInt8);
    a.dt = scratch({padded * h}, torch::kUInt8);
    a.sdt = scratch({padded * h / 32}, torch::kUInt8);
    a.zt = scratch({padded * 2 * f}, torch::kUInt8);
    a.szt = scratch({padded * 2 * f / 32}, torch::kUInt8);
    a.bt = scratch({padded * f}, torch::kUInt8);
    a.sbt = scratch({padded * f / 32}, torch::kUInt8);
    const int64_t dz_stripes = !recompute && f % 256 == 0 ? f / 256 : 0;
    const bool has_replay_flags = a.shared.f || (recompute && source_replay);
    const int64_t flags =
        e * (CeilDiv(r, int64_t{256}) + 11 * 2 * platform_.aic + dz_stripes) + (has_replay_flags ? 3 * platform_.aic : 0);
    a.pipeline = scratch({flags * 16}, torch::kInt32);
    auto timer = capture_timer
                     ? AllocateW8A8Timer(dy, platform_.aic, r, f, e, k, p_type == torch::kFloat32, true, recompute,
                                         int64_t{a.shared.m} * a.shared.f)
                     : torch::Tensor{};
    auto* timer_addr = timer.defined() ? reinterpret_cast<uint8_t*>(address(timer)) : nullptr;
    a.generation = ++generation_;
    deepep::megamoe_native::bench::AlignLaunch(stream.stream());
    mega_moe_w8a8_backward_do(platform_.block_dim, platform_.ub, stream.stream(), &a, ffts_, timer_addr);
    return {dx, dp, dw1, dw2, timer};
}

}  // namespace deepep::megamoe_native
