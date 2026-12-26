// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "w8a8_bindings.hpp"
#include "w8a8_udma_policy.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"

#include "kernels/mega_moe/common/mega_moe_stage_mx.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <c10/core/DeviceGuard.h>
extern "C" void stage_mx_replica_do(void*, const MegaMoeImpl::StageMxArgs*);

static void StageMxReplica(const std::vector<torch::Tensor>& src, const std::vector<torch::Tensor>& dst)
{
    TORCH_CHECK(src.size() == dst.size() && (src.size() == 4 || src.size() == 8),
                "Expected one or two sets of four MXFP8 planes");
    MegaMoeImpl::StageMxArgs args{};
    args.count = src.size();
    const auto device = src.front().device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected NPU weights");
    const c10::DeviceGuard guard(device);
    for (size_t i = 0; i < src.size(); ++i) {
        const auto& a = src[i];
        const auto& b = dst[i];
        TORCH_CHECK(a.device() == device && b.device() == device && a.is_contiguous() && b.is_contiguous() &&
                    a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && a.element_size() == 1 &&
                    a.numel() > 0 && a.numel() % 32 == 0, "Invalid MXFP8 staging plane");
        args.sources[i] = reinterpret_cast<uint64_t>(a.data_ptr());
        args.destinations[i] = reinterpret_cast<uint64_t>(b.data_ptr());
        args.bytes[i] = a.numel();
    }
    for (size_t i = 0; i < src.size(); ++i) {
        for (size_t j = 0; j < src.size(); ++j) {
            const auto begin = args.destinations[i], end = begin + args.bytes[i];
            TORCH_CHECK(end <= args.sources[j] || begin >= args.sources[j] + args.bytes[j],
                        "Staging would overwrite an input plane");
            TORCH_CHECK(i == j || end <= args.destinations[j] || begin >= args.destinations[j] + args.bytes[j],
                        "Overlapping staging destinations");
        }
    }
    stage_mx_replica_do(c10_npu::getCurrentNPUStream().stream(), &args);
}

namespace py = pybind11;

PYBIND11_MODULE(DEEPEP_MEGAMOE_PY_MODULE, module)
{
    module.def("flexbal_pipeline_masks", [] {
        return py::make_tuple(deepep::megamoe_flexbal::flexForwardMask.load(), deepep::megamoe_flexbal::flexBackwardMask.load());
    });
    module.def("flexbal_forward_transport_flags", [] {
        return deepep::megamoe_flexbal::flexForwardTransportFlags.load(std::memory_order_relaxed);
    }, "Last W8A8 forward launch (bit 0: direct GET rows, bit 1: defer Combine quiet, bit 2: first-half Dispatch, bit 3: fold cutoff, bit 4: carry FIX, bit 5: batch TopK metadata, bit 6: final packed fold, bit 7: cache guest stripe prefixes, bit 8: reuse skewed peer cuts, bit 9: batch canonical GateUp saves, bit 10: delay GMM2 by two waves, bit 11: split routing, bit 12: batch eight writes, bit 13: advance shared Down).");
    module.def("flexbal_backward_transport_flags", [] {
        return deepep::megamoe_flexbal::flexBackwardTransportFlags.load(std::memory_order_relaxed);
    }, "Last W8A8 backward launch flags (bit 0: rotate token QPs by 4, bit 1: force replica W1.T MTE, bit 2: owner dP, bit 3: paired fold, bit 4: 32-row dX, bit 5: single replica owner SUM, bit 6: guest pipeline, bit 7: dY double buffer, bit 8: owner balance, bit 9: full Hp quantization, bit 10: eight-peer dX window, bit 11: packed BF16 guest partials, bit 12: protect late gradient production, bit 13: hand off ready dP pages, bit 14: prefetch packed owner drain, bit 15: defer X quantization to AIV1, bit 16: overlap dP batches).");
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    module.attr("timer_detail_enabled") = true;
#else
    module.attr("timer_detail_enabled") = false;
#endif
    module.def("_stage_mx_replica", &StageMxReplica);
    module.def("_symmetric_weight_view", [](const torch::Tensor& like, uintptr_t address,
                                           const std::vector<int64_t>& shape, torch::ScalarType dtype,
                                           const py::capsule& capsule) {
        auto owner = *capsule.get_pointer<std::shared_ptr<void>>();
        return at_npu::native::from_blob(reinterpret_cast<void*>(address), shape,
                                        [owner = std::move(owner)](void*) {}, like.options().dtype(dtype));
    });
    module.attr("rank_planner_window_bytes") = MegaMoeBalance::kRankWindowBytes;
    module.def("rank_planner_window_size", &deepep::megamoe_flexbal::bf16::rank_planner_window_size);
#ifdef DEEPEP_MEGAMOE_TIMER
#define DEEPEP_RANK_LABEL(name) #name,
    module.attr("rank_timer_marks") = std::vector<std::string>{DEEPEP_RANK_MARKS(DEEPEP_RANK_LABEL)};
#undef DEEPEP_RANK_LABEL
    module.attr("rank_timer_lanes") = MegaMoeBalance::kRankBlocks;
#endif
    module.attr("w8a8_balance_protocol") = 5;
    module.def("bf16_balance_buffer_size", &deepep::megamoe_flexbal::bf16::balance_buffer_size, py::arg("world"),
               py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"), py::arg("replica_slots"));
    using deepep::megamoe_flexbal::bf16::BalancePlan;
    py::class_<MegaMoeBalance::ReplicaDescriptor>(module, "_ReplicaDescriptor", py::module_local());
    py::class_<BalancePlan>(module, "BalancePlan", py::module_local())
        .def(py::init<uintptr_t, int64_t, int64_t, int, int, torch::Tensor, int64_t, int64_t, int64_t, int64_t>(),
             py::arg("address"), py::arg("bytes"), py::arg("base_offset"), py::arg("rank"), py::arg("world"),
             py::arg("like"), py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"),
             py::arg("replica_slots"))
        .def("enable_rank_planner", &BalancePlan::enable_rank_planner,
             py::arg("cost_ns") = std::vector<int64_t>{}, py::arg("planner_mode") = 0,
             py::arg("locality_quota") = false, py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("set_v4_options", &BalancePlan::set_v4_options,
             py::arg("planner_mode"), py::arg("locality_quota"), py::arg("fp32_dw"), py::arg("has_shared"))
        .def("rank_outputs", &BalancePlan::rank_outputs, py::arg("ids"), py::arg("capture") = false)
        .def("rank_plan", &BalancePlan::rank_plan, py::arg("ids"), py::arg("physical"), py::arg("mapping"),
             py::arg("work"), py::arg("capacity"), py::arg("proportional") = false,
             py::arg("fixed_owner") = false, py::arg("planner_mode") = -1,
             py::arg("locality_quota") = false, py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("make_forward_descriptor", &BalancePlan::make_forward_descriptor,
             py::arg("mapping"), py::arg("ready"), py::arg("owner_push"),
             py::arg("staged_udma_pull"),
             py::arg("symmetric_weights"))
        .def_property_readonly("aic_workers", &BalancePlan::aic_workers)
        .def("close", &BalancePlan::close);
    deepep::megamoe_flexbal::RegisterW8A8Plans(module);
}
