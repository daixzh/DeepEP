// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "balance.hpp"
#include "planner_status_readback.hpp"

#include <limits>

#include <ATen/MemoryOverlap.h>
#include "kernel_launch.hpp"
#include "shared_bf16.hpp"
#include "home_weights.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_replica_forward.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"

namespace deepep::megamoe::bf16 {
namespace {

torch::Tensor AllocateTrainingSavedState(const MegaMoeBF16Impl::TrainingSavedStateLayout& savedStateLayout,
                                         const torch::Tensor& like, bool clearInKernel)
{
    // The compact ordinary-BF16 layout begins at cumsumOffset=0. Embedded
    // layouts still skip their ptrA payload here. Keep only
    // the metadata/control portion zero-initialized; gate/up planes are written
    // by every valid forward tile.
    const uint64_t initOffset = savedStateLayout.cumsumOffset;
    const uint64_t initBytes = savedStateLayout.legacyBytes - initOffset;
    TORCH_CHECK(savedStateLayout.ptrAOffset <= initOffset && initOffset <= savedStateLayout.legacyBytes &&
                    savedStateLayout.legacyBytes <= savedStateLayout.totalBytes &&
                    savedStateLayout.totalBytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "invalid MegaMoe BF16 training saved-state initialization range");

    auto savedState =
        torch::empty({static_cast<int64_t>(savedStateLayout.totalBytes)}, like.options().dtype(torch::kUInt8));
    if (!clearInKernel) savedState.narrow(0, static_cast<int64_t>(initOffset), static_cast<int64_t>(initBytes)).zero_();
    return savedState;
}

}  // namespace

ForwardResult BF16Plan::forward(torch::Tensor out, torch::Tensor x, torch::Tensor topkIds, torch::Tensor topkWeights,
                                torch::Tensor weight1, torch::Tensor weight2, int64_t maxRecvTokens, double swigluLimit,
                                const std::string& save_gmm1_output, bool captureTimer, bool saveDispatchedX,
                                c10::optional<torch::Tensor> replicaDescriptor,
                                const std::vector<torch::Tensor>& shared, const std::vector<torch::Tensor>& homeWeights,
                                c10::optional<torch::Tensor> plannerStatus, bool compactReplicaWeights,
                                BalancePlan* rankPlanner, const std::vector<torch::Tensor>& plannerInputs,
                                uint64_t plannerSignature, bool rankProportional, bool rankPrefix, bool asyncPlanner,
                                c10::optional<double> sharedActivationClamp)
{
    TORCH_CHECK(rankPlanner ? plannerStatus && plannerInputs.size() == 3 : plannerInputs.empty(),
                "a fused BF16 rank launch requires status, logical IDs, mapping and workspace");
    TORCH_CHECK(address_ != 0, "training operator has been closed");
    TORCH_CHECK(out.defined(), "y must be a defined output tensor");
    if (compactReplicaWeights) {
        TORCH_CHECK(homeWeights.size() == 2, "compact_replica_weights requires two home_weights tensors");
        CheckTensor(homeWeights[0], 3, "home weight");
    }
    const torch::Tensor timer = captureTimer ? AllocateTimer(x, topkWeights, weight1, weight2, maxRecvTokens, 0,
                                                             save_gmm1_output, replicaDescriptor.has_value())
                                             : torch::Tensor();
    const auto stream = c10_npu::getCurrentNPUStream();
    auto context = Context(x, stream);
    CheckTensor(x, 2, "x");
    CheckTensor(topkIds, 2, "topk_ids");
    CheckTensor(topkWeights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(topkIds.scalar_type() == torch::kInt32, "topk_ids must be int32");
    const auto topkWeightType = TopkWeightType(topkWeights.scalar_type());
    const auto topkWeightBytes = MegaMoeBF16Impl::TopkWeightBytes(topkWeightType);
    TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16, "weight1 must be bfloat16");
    TORCH_CHECK(weight2.scalar_type() == torch::kBFloat16, "weight2 must be bfloat16");
    TORCH_CHECK(topkWeights.sizes() == topkIds.sizes(), "topk_weights shape must match topk_ids");
    TORCH_CHECK(x.size(0) == topkIds.size(0), "x and topk_ids must have the same token count");

    CheckTensor(out, 2, "y");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.device() == x.device() && out.sizes() == x.sizes(),
                "y must have the same BF16 shape and NPU device as x");
    at::assert_no_internal_overlap(out);
    for (const auto* input : {&context, &x, &topkIds, &topkWeights, &weight1, &weight2}) {
        at::assert_no_overlap(out, *input);
    }

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t topk = topkIds.size(1);
    const int64_t expertPerRank = compactReplicaWeights ? (homeWeights[0].size(0) + weight1.size(0)) : weight1.size(0);
    const auto weightLayout = ResolveWeightLayout(weight1, weight2, k);
    const int64_t n = weightLayout.n;
    auto tiling = TilingForCall(m, k, n, topk, expertPerRank, maxRecvTokens, swigluLimit,
                                weight_before_gmm2_ ? save_gmm1_output : "none", topkWeightType, weightLayout.transW);
    if (replicaDescriptor.has_value()) {
        CheckTensor(*replicaDescriptor, 1, "replica_descriptor");
        TORCH_CHECK(replicaDescriptor->scalar_type() == torch::kInt64 &&
                        replicaDescriptor->numel() == MegaMoeReplicaForward::kDescriptorWords &&
                        replicaDescriptor->device() == x.device(),
                    "replica_descriptor must be eight contiguous int64 values on the input NPU");
        TORCH_CHECK(weight_before_gmm2_, "replica transfers require a BF16 training Plan");
        TORCH_CHECK(MegaMoeReplicaForward::ScratchFits(tiling.k, tiling.epWorldSize, tiling.expertPerRank),
                    "replica weight copy buffer exceeds the AIV1 UB budget");
        at::assert_no_overlap(out, *replicaDescriptor);
    }

    TORCH_CHECK(shared.empty() || !(tiling.bf16Switches & kMegaMoeBf16XRelay), "shared experts cannot use X relay");
    TORCH_CHECK(!(tiling.bf16Switches & kMegaMoeBf16SourceReplay) ||
                    (!saveDispatchedX && compactReplicaWeights && shared.empty()),
                "source replay requires compact preloaded weights without a saved dispatch or shared expert");
    TORCH_CHECK(shared.empty() || !(tiling.bf16Switches & kMegaMoeBf16ExpertBackwardPipeline) ||
                    (!saveDispatchedX && weightLayout.transW),
                "shared expert backward pipeline requires redispatch and canonical weights");
    BindHomeWeights(tiling, homeWeights, weight1, weight2, compactReplicaWeights,
                    !shared.empty() && !saveDispatchedX && !replicaDescriptor && !plannerStatus);
    for (const auto& home : homeWeights) at::assert_no_overlap(out, home);
    const auto savedStateLayout = MakeSavedStateLayout(tiling, k, n, maxRecvTokens);
    const MegaMoeBF16Impl::DispatchOutputLayout dispatchOutputLayout(k, maxRecvTokens, topkWeightBytes);
    // Both unpermute implementations overwrite every output token row once.
    // ExpertTokenNumCopyOut likewise writes all local-expert entries, so these
    // returned tensors do not need a device-wide pre-clear.
    auto expertTokenNums = torch::empty({expertPerRank}, topkIds.options().dtype(torch::kInt32));
    // Inference uses only the working route indices and prefixes up to this offset.
    TORCH_CHECK(!plannerStatus || weight_before_gmm2_, "BF16 planner status requires training");
    const bool clearInKernel = weight_before_gmm2_ && plannerStatus && !shared.empty();
    auto routingState = weight_before_gmm2_
                            ? AllocateTrainingSavedState(savedStateLayout, x, clearInKernel)
                            : torch::zeros({static_cast<int64_t>(savedStateLayout.savedTokenCountsOffset)},
                                           x.options().dtype(torch::kUInt8));
    torch::Tensor dispatchOutput;
    if (weight_before_gmm2_ && saveDispatchedX) {
        dispatchOutput =
            torch::empty({static_cast<int64_t>(dispatchOutputLayout.totalBytes)}, x.options().dtype(torch::kUInt8));
    }
    if (!clearInKernel) ClearWindowControl();

    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    auto* replica = replicaDescriptor.has_value() ? ptr(*replicaDescriptor) : nullptr;
    const uint32_t block_dim = platform_.aic;
    if (plannerStatus) {
        CheckTensor(*plannerStatus, 1, "planner status");
        TORCH_CHECK(plannerStatus->device() == x.device() && plannerStatus->scalar_type() == torch::kInt32 &&
                        plannerStatus->numel() == tiling.epWorldSize,
                    "expected one planner status word per rank");
        at::assert_no_overlap(out, *plannerStatus);
        tiling.plannerStatus = reinterpret_cast<uint64_t>(plannerStatus->data_ptr());
        c10_npu::NPUCachingAllocator::recordStream(plannerStatus->storage().data_ptr(), stream);
    }
    SharedBF16Launch local(shared, x, sharedActivationClamp.value_or(swigluLimit), false, false, block_dim,
                           clearInKernel);
    tiling.shared = local.args;
    bool statusRecorded = false;
    if (rankPlanner) {
        if (!asyncPlanner && !planner_readback_) {
            auto readback = std::make_unique<PlannerStatusReadback>(x.device());
            if (readback->initialize(plannerStatus->numel())) planner_readback_ = std::move(readback);
        }
        rankPlanner->rank_plan(plannerInputs[0], topkIds, plannerInputs[1], plannerInputs[2], maxRecvTokens,
                               rankProportional, false, -1, false, true, true, plannerSignature, topkWeights,
                               rankPrefix, true, false);
        // Still launch MegaMoE if the event fails. Peers must enter the same
        // forward, and Python can read the status on the caller stream.
        if (!asyncPlanner && planner_readback_) statusRecorded = planner_readback_->record(stream.stream());
    }
    if (timer.defined()) {
        mega_moe_bf16_forward_timer_kernel_do(
            block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds), ptr(topkWeights), ptr(weight1),
            ptr(weight2), ptr(out), ptr(expertTokenNums), ptr(routingState),
            dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr, ptr(workspace_),
            reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_, ptr(timer), replica);
    } else {
        mega_moe_bf16_forward_kernel_do(block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds),
                                        ptr(topkWeights), ptr(weight1), ptr(weight2), ptr(out), ptr(expertTokenNums),
                                        ptr(routingState), dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr,
                                        ptr(workspace_), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_,
                                        replica);
    }
    const bool statusEnqueued = statusRecorded && planner_readback_->enqueue(*plannerStatus);
    // The remaining outputs and scratch were allocated on the kernel stream.
    for (const auto* tensor : {&x, &topkIds, &topkWeights, &weight1, &weight2, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (replicaDescriptor.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(replicaDescriptor->storage().data_ptr(), stream);
    }
    if (stream.unwrap() != context_->origin_) {
        c10_npu::NPUCachingAllocator::recordStream(context.storage().data_ptr(), stream);
    }
    if (stream.unwrap() != workspace_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    if (weight_before_gmm2_) {
        RememberAllocation(routingState);
        if (dispatchOutput.defined()) RememberAllocation(dispatchOutput);
    }
    ForwardResult result{out,
                         expertTokenNums,
                         weight_before_gmm2_ ? routingState : torch::Tensor(),
                         dispatchOutput,
                         timer,
                         c10::nullopt,
                         false};
    if (statusEnqueued) {
        const auto [minimum, hasReplicas] = planner_readback_->finish();
        result.planner_min_status = minimum;
        result.planner_has_replicas = hasReplicas;
    }
    return result;
}

}  // namespace deepep::megamoe::bf16
