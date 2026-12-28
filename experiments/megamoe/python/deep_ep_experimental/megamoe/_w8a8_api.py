# Copyright (c) 2026, Lu Lu

"""Shared W8A8 buffer and launch contracts. The public modules select the ABI."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Literal

from .api import (
    SymmBuffer,
    _bf16_buffer_size,
    _check_dimensions,
    _check_save_options,
    _encode_udma_stages_with_sparse,
    _resolve_megamoe_udma_sparse_lanes,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from deep_ep._store import StoreGroup
    from torch import Tensor, dtype
    from torch.distributed import ProcessGroup
    from ._prepared_w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

    WeightPair = tuple[Tensor, Tensor]
    BackwardWeightsProvider = Callable[
        [], tuple[tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None, PreparedSharedW8A8Weights | None]
    ]


def _check_shared_fp8_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    if actual not in (29, 51):
        raise ValueError(
            f"{name}: shared FP8 weights require NZ format 29 or 51 (NZ_C0_32), got format={actual}; "
            "call transform_weights_for_mega_moe(..., shared=True) on raw ND weights once"
        )


class W8A8Buffer(SymmBuffer):
    """Keep plan ownership separate from the public training dispatch hook.

    The dual-entry extension also serves inference and some non-FlexBal
    training modes. Its ABI is fixed even when self.flexbal is false.
    """

    _w8a8_buffer = True
    _flexbal_abi = False

    def __init__(
        self,
        group: ProcessGroup | StoreGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        *,
        ranks_per_node: int | None = None,
        timeout: int = 120,
        need_grad: bool = False,
        gmm1_save_type: str | None = None,
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        save_shared_gate_up: bool = True,
        shared_gmm1_save_type: str | None = None,
        dispatch_bf16: bool = False,
        shared_precision: str = "mxfp8",
        shared_weight_quant: Literal["1d", "2d"] = "1d",
        flexbal: bool = False,
        flexbal_proportional: bool = False,
        flexbal_fixed_owner: bool = False,
        flexbal_cost_ns: tuple[int, ...] | None = None,
        flexbal_owner_push: bool = False,
        flexbal_planner: Literal["device", "device_v4", "v4", "greedy", "owner_cost"] = "device",
        flexbal_locality_quota: bool = False,
        symmetric_weight_layers: int | None = None,
        fuse_shared_and_redispatch: bool = False,
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        route_weight_before_quant: bool = False,
        variable_token_counts: bool = False,
        backward_dispatch_qp_weights: tuple[int, ...] | Literal["auto"] | None = None,
    ):
        import torch
        import torch.distributed as dist

        api = self._buffer_api
        if not self._flexbal_abi:
            self.flexbal = False
        if not isinstance(group, (api.StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, api.StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        bf16_training = bf16 and need_grad is True
        w8a8_training = mma_type == "fp8xfp8" and need_grad is True
        if self._flexbal_abi:
            if not w8a8_training:
                # The common inference wrapper owns input validation and stream
                # ordering. Only Plan construction comes from this W8 extension.
                self._training_api = None
            zero_copy = bool(w8a8_training and flexbal)
            if symmetric_weight_layers is None:
                symmetric_weight_layers = int(zero_copy)
            if (type(symmetric_weight_layers) is not int or symmetric_weight_layers < 0
                    or bool(symmetric_weight_layers) != zero_copy):
                raise ValueError("W8A8 FlexBal requires at least one symmetric weight layer, other modes require zero")
        if ranks_per_node is None:
            ranks_per_node = 8 if bf16_training or w8a8_training else 0
            if self._flexbal_abi and w8a8_training and flexbal:
                # Incomplete or non-node-major groups can use generic peer order.
                ranks_per_node = min(size, 8) if size <= 8 or size % 8 == 0 else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        udma_stages = token_qps = udma_qps = udma_sparse_lanes = 0
        if gmm1_save_type is None:
            gmm1_save_type = "bf16"
        error = None
        placement_cost = None
        try:
            if self._flexbal_abi:
                api.integer("world_size", size, 2, 1024 if bf16 else 128)
            else:
                # Frameworks can pass their full W8A8 configuration even when the
                # planner is disabled. Reject active FlexBal options, never ignore them.
                if symmetric_weight_layers is not None and (
                    type(symmetric_weight_layers) is not int or symmetric_weight_layers != 0
                ):
                    raise ValueError("Native W8A8 requires zero symmetric weight layers")
                if (
                    flexbal is not False or flexbal_proportional is not False or flexbal_fixed_owner is not False
                    or flexbal_cost_ns is not None or flexbal_owner_push is not False or flexbal_planner != "device"
                    or flexbal_locality_quota is not False or fuse_shared_and_redispatch is not False
                    or shared_weight_quant != "1d"
                ):
                    raise ValueError("Non-default FlexBal options require flexbal=True")
            if shared_gmm1_save_type is None:
                shared_gmm1_save_type = "bf16" if save_shared_gate_up else "none"
            elif shared_gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("shared_gmm1_save_type must be bf16, mxfp8 or none")
            elif not (bf16_training or w8a8_training):
                raise ValueError("shared_gmm1_save_type requires BF16 or W8A8 training")
            elif not save_shared_gate_up and shared_gmm1_save_type != "none":
                raise ValueError("save_shared_gate_up=False conflicts with saving shared GMM1")
            stage_transport = bf16 or mma_type == "fp8xfp8"
            udma_available = stage_transport and hasattr(api._extension(), "training_udma_qps")
            if need_grad and udma_available:
                ext = api._extension()
                udma_stages = ext.w8a8_default_udma_stages if w8a8_training else ext.bf16_default_udma_stages
            for i, engine in enumerate(stages):
                if engine not in (None, "mte", "udma"):
                    raise ValueError("Stage transport must be mte or udma")
                if engine is not None and (not stage_transport or (i >= 2 and not need_grad)):
                    raise ValueError("Transport settings require W8A8 or BF16; backward stages require training")
                if engine == "udma" and not udma_available:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                if engine == "udma":
                    udma_stages |= 1 << i
                elif engine == "mte":
                    udma_stages &= ~(1 << i)
            _check_dimensions(api.integer, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                              num_shared_experts, mma_type, activation, size, ranks_per_node, timeout,
                              max_tokens=16384 if bf16 else 65536, check_world=not self._flexbal_abi)
            if self._flexbal_abi:
                if not flexbal and w8a8_training and num_shared_experts > 1:
                    raise ValueError("Use w8a8_train, train or full for Native with multiple shared experts")
                if type(flexbal_owner_push) is not bool or (flexbal_owner_push and not flexbal):
                    raise ValueError("flexbal_owner_push requires FlexBal")
                if type(flexbal_fixed_owner) is not bool or (flexbal_fixed_owner and not flexbal):
                    raise ValueError("flexbal_fixed_owner requires FlexBal")
                if type(flexbal_proportional) is not bool or (flexbal_proportional and not flexbal):
                    raise ValueError("flexbal_proportional requires FlexBal")
                if type(flexbal_locality_quota) is not bool or (flexbal_locality_quota and not flexbal):
                    raise ValueError("flexbal_locality_quota requires FlexBal")
                if flexbal and flexbal_planner == "device":
                    flexbal_planner = api.os.environ.get("DEEPEP_MEGAMOE_FLEXBAL_PLANNER", "device")
                if flexbal_planner == "owner_cost" and (
                    not flexbal_proportional or flexbal_fixed_owner or flexbal_locality_quota
                    or size != 32 or num_experts != 256 or num_topk != 8
                    or num_max_tokens_per_rank != 4096 or ranks_per_node != 8
                ):
                    raise ValueError("owner_cost requires EP32/8 per node, E256, M4096, Top8, proportional placement")
                if flexbal_planner not in ("device", "device_v4", "v4", "greedy", "owner_cost"):
                    raise ValueError("flexbal_planner must be 'device', 'owner_cost', 'device_v4', 'v4', or 'greedy'")
                if flexbal_planner != "device" and not flexbal:
                    raise ValueError("flexbal_planner requires FlexBal")
                if flexbal_cost_ns is not None and flexbal_planner != "device":
                    raise ValueError("flexbal_cost_ns and flexbal_planner are mutually exclusive")
                if type(flexbal) is not bool or type(fuse_shared_and_redispatch) is not bool:
                    raise TypeError("flexbal and fuse_shared_and_redispatch must be bool")
                self._flexbal_dev = api.build_mode() == "flexbal_dev"
                wide_layout = self._flexbal_dev and size in (2, 4) and num_experts == 256
                if flexbal and (not w8a8_training or (num_experts // size > 32 and not wide_layout)
                                or hidden % 256 or intermediate_hidden % 256):
                    raise ValueError("FlexBal requires W8A8 training, a supported home layout and H/F aligned to 256")
                if flexbal and max_recv_tokens is None:
                    if flexbal_fixed_owner:
                        raise ValueError("FlexBal with flexbal_fixed_owner=True requires explicit max_recv_tokens")
                    max_recv_tokens = api._default_flexbal_max_recv_tokens(
                        num_max_tokens_per_rank, num_topk, size, num_experts // size
                    )
                if flexbal_cost_ns is not None:
                    if not flexbal or size != 8 or flexbal_fixed_owner:
                        raise ValueError("flexbal_cost_ns requires EP8 FlexBal without fixed owner")
                    if not isinstance(flexbal_cost_ns, (tuple, list)) or len(flexbal_cost_ns) not in (4, 5):
                        raise ValueError("flexbal_cost_ns requires four or five integer costs in ns")
                    placement_cost = tuple(
                        api.integer("flexbal_cost_ns", value, 1 if i == 0 else 0, (1 << 31) - 1)
                        for i, value in enumerate(flexbal_cost_ns)
                    )
                    if len(placement_cost) == 4:
                        placement_cost += (0,)
                if fuse_shared_and_redispatch:
                    if not flexbal or num_shared_experts < 1:
                        raise ValueError("FlexBal fused shared and redispatch requires at least one W8A8 training shared expert")
                    save_dispatched_x = False
                if shared_weight_quant not in ("1d", "2d") or (
                    shared_weight_quant == "2d" and not (fuse_shared_and_redispatch and shared_precision == "mxfp8")
                ):
                    raise ValueError("2D shared weight quantization requires fused MXFP8 shared and redispatch")
            if type(dispatch_bf16) is not bool:
                raise ValueError("dispatch_bf16 must be a bool")
            if type(save_shared_gate_up) is not bool:
                raise TypeError("save_shared_gate_up must be bool")
            if shared_precision not in ("mxfp8", "bf16"):
                raise ValueError("shared_precision must be mxfp8 or bf16")
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type != "fp8xfp4":
                raise ValueError("Variable token counts require FP8xFP4")
            if route_weight_before_quant and (mma_type != "fp8xfp4" or num_topk > 8):
                raise ValueError("Pre-quantization route weighting requires FP8xFP4 with TopK <= 8")
            if num_experts % size or num_experts // size > (32 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {32 if bf16 else 128} local experts")
            _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type)
            api._check_build_mode(bf16_training, w8a8_training)
            if self._flexbal_abi and self._flexbal_dev:
                # Two bits of capacity matter to the packed reduction: a 32-group
                # bitmap and a 16-bit route ordinal. Slot capacity was checked above.
                if (size not in (2, 4, 8, 16, 32, 64, 128) or num_topk > 32
                        or num_max_tokens_per_rank % 256 or num_max_tokens_per_rank // 256 > 32
                        or num_max_tokens_per_rank * num_topk > 1 << 16):
                    raise ValueError("flexbal_dev requires complete 256-row groups within token capacity")
                if (not flexbal or not fuse_shared_and_redispatch or not flexbal_proportional
                        or flexbal_fixed_owner or flexbal_owner_push or flexbal_locality_quota
                        or placement_cost is not None or flexbal_planner != "device"):
                    raise ValueError("flexbal_dev requires proportional device FlexBal with fused shared replay")
                if (shared_precision != "mxfp8" or shared_weight_quant != "2d" or gmm1_save_type == "none"
                        or shared_gmm1_save_type != "bf16" or dispatch_bf16 or udma_stages != 31):
                    raise ValueError("flexbal_dev requires 2D MXFP8, BF16 or MXFP8 routed and BF16 shared Gate/Up, "
                                     "and all five UDMA stages")
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = api._extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                api.integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif w8a8_training:
                if max_recv_tokens is not None:
                    api.integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
                    if self._flexbal_abi and self._flexbal_dev:
                        routes = num_max_tokens_per_rank * num_topk
                        if max_recv_tokens < routes:
                            raise ValueError("flexbal_dev requires capacity for at least the average route count")
                        # Match InferenceMaxRecvTokens on both sides of autograd.
                        slots = 2 * num_experts // size
                        max_recv_tokens = min(max_recv_tokens, num_max_tokens_per_rank * size * min(num_topk, slots))
            elif not save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require BF16 or W8A8 training")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            token_qps = api._extension().training_udma_qps() if udma_stages else 0
            udma_qps = token_qps
            if w8a8_training and flexbal and not flexbal_owner_push and udma_stages & 1:
                # ACLSHMEM_MAX_QP_NUM in the pinned Ascend 950 SDK is 56.
                # Preserve every original token QP and use spare IDs for forward weights.
                udma_qps = max(udma_qps, min(2 * udma_qps, 56))
            udma_sparse_lanes = _resolve_megamoe_udma_sparse_lanes(udma_qps, token_qps)
        except (TypeError, ValueError, ImportError, RuntimeError) as failure:
            error = str(failure)
        # 在进入 SHMEM 之前共同校验布局，不能各 rank 各自选择通信偏移。
        config = (
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts,
            mma_type,
            activation,
            ranks_per_node,
            timeout,
            need_grad,
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            shared_gmm1_save_type,
            dispatch_bf16,
            shared_precision,
            udma_stages,
            route_weight_before_quant,
            variable_token_counts,
        )
        if self._flexbal_abi:
            config += (getattr(self, "_flexbal_dev", False),)
            if flexbal:
                config += (symmetric_weight_layers, shared_weight_quant, flexbal_proportional, flexbal_fixed_owner,
                           flexbal_owner_push, flexbal_planner, flexbal_locality_quota,
                           fuse_shared_and_redispatch, placement_cost)
        if udma_stages:
            config += (token_qps, udma_qps, udma_sparse_lanes)
        api.collective_check(group, "configuration", error, config)
        ext = api._extension()
        if bf16:
            capacity = _bf16_buffer_size(ext, num_max_tokens_per_rank, hidden, intermediate_hidden, num_topk,
                                         size, num_experts // size, max_recv_tokens, need_grad)
        elif w8a8_training:
            home = num_experts // size
            dimensions = (size, home * (2 if flexbal else 1), num_max_tokens_per_rank, num_topk, hidden)
            forward_bytes = ext.w8a8_training_buffer_size(*dimensions, save_dispatched_x and dispatch_bf16)
            backward_bytes = ext.w8a8_backward_buffer_size(*dimensions, not save_dispatched_x)
            capacity = forward_bytes + backward_bytes
            if flexbal:
                if getattr(ext, "w8a8_balance_protocol", None) != 5:
                    raise RuntimeError("Install the W8A8 FlexBal native extension for this Python package")
                balance_offset = (capacity + (1 << 21) - 1) // (1 << 21) * (1 << 21)
                capacity = (balance_offset + ext.bf16_balance_buffer_size(size, hidden, intermediate_hidden, home, home)
                            + ext.rank_planner_window_size(size, home))
                capacity = (capacity + (1 << 21) - 1) // (1 << 21) * (1 << 21)
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(
                ext.buffer_size(
                    size,
                    num_experts // size,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    route_weight_before_quant or variable_token_counts,
                )
            )
        self._lock = threading.Lock()
        self._device = torch.device(f"npu:{api.npu_api().current_device()}")
        self._plan = self._plan_bs = None
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.ranks_per_node = ranks_per_node
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.save_shared_gate_up = shared_gmm1_save_type != "none"
        self.shared_precision = "bf16" if bf16 else shared_precision
        # Bound per forward so interleaved microbatches keep their own shared backward provider.
        self.shared_backward = None
        self.shared_forward = None
        self.dispatch_bf16 = dispatch_bf16
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.flexbal = flexbal
        if flexbal:
            self._init_flexbal(shared_weight_quant, flexbal_proportional, flexbal_fixed_owner, placement_cost,
                               flexbal_owner_push, flexbal_planner, flexbal_locality_quota, fuse_shared_and_redispatch,
                               udma_stages, save_dispatched_x, balance_offset - forward_bytes)
        self._udma_stages = udma_stages
        self.save_dispatched_x = save_dispatched_x
        self.dispatch_rebuilder = None
        self._w8a8_training = w8a8_training
        self._w8a8_forward_bytes = forward_bytes if w8a8_training else 0
        self._w8a8_backward_plan = None
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        self._graph_plans = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        if self._flexbal_abi:
            self._symmetric_weight_layers = symmetric_weight_layers
            self._symmetric_weight_arena = None
            self._symmetric_weight_range = None
            self._symmetric_weight_slot_epochs = [0] * symmetric_weight_layers
            self._symmetric_weight_slot_ready = [None] * symmetric_weight_layers
        try:
            self.allocate_inputs()
            if self._flexbal_abi and symmetric_weight_layers:
                self._allocate_weight_arena(home)
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        api.collective_check(group, "input allocation", error)
        self._udma_sparse_lanes = udma_sparse_lanes
        self._launch_udma_stages = _encode_udma_stages_with_sparse(udma_stages, udma_sparse_lanes)
        self._runtime = api._MegaRuntime(
            group,
            capacity,
            timeout,
            bf16=bf16,
            bf16_training=bf16_training,
            w8a8_training=w8a8_training,
            udma_qps=udma_qps,
            udma_sparse_lanes=udma_sparse_lanes,
            ranks_per_node=ranks_per_node,
            udma_token_qps=token_qps,
            debug_collectives=debug_collectives,
            **({"weight_arena": self._symmetric_weight_arena} if self._flexbal_abi else {}),
        )
        if self._flexbal_abi and self._symmetric_weight_arena is not None:
            arena = self._symmetric_weight_arena
            self._symmetric_weight_range = arena.local_address(0, 1), arena.symmetric_address(0, 1), arena.size
        if flexbal:
            self._setup_balance(ext, capacity, balance_offset, size, home)
        if bf16 or flexbal:
            self._runtime.barrier()

    def _prepare_inference(self, bs, capturing):
        if capturing is None:
            capturing = self._stream_is_capturing()
        if self._plan_bs == bs:
            if capturing:
                if self._plan.compute_replay_enabled:
                    raise RuntimeError("Compute replay cannot run during graph capture")
                self._graph_plans[bs] = self._plan
            return
        previous = self._plan
        plan = self._graph_plans.get(bs)
        if plan is None:
            # A captured graph can later write its scratch without going through this method.
            workspace_hint = None
            if previous is not None and self._plan_bs not in self._graph_plans:
                workspace_hint = previous.workspace_tensor
            runtime = self._runtime
            address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = self._buffer_api._extension()
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                self.num_max_tokens_per_rank,
                self.mma_type == "fp8xfp4",
                # The W8 launch folds all local experts into one physical FFN.
                int(self.num_shared_experts > 0) if self._flexbal_abi and self.mma_type == "fp8xfp8" else self.num_shared_experts,
                self.ranks_per_node,
                ext.ffts_config(),
                address,
                runtime.native.capacity,
                -1,
                self.route_weight_before_quant,
                self.variable_token_counts,
                workspace_hint,
            )
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs = plan, bs
        if capturing:
            self._graph_plans[bs] = self._plan

    def _create_training_plan(self, bs, shared_experts, key, experts):
        # 只保留当前 BS 的计划，不让不同 BS 的最坏容量 workspace 累积占满 HBM。
        self._plan = self._plan_bs = self._plan_key = None
        runtime = self._runtime
        address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
        ext = self._buffer_api._extension()
        self._plan = ext.Plan(
            self.x[:bs],
            self.intermediate_hidden,
            self.num_topk,
            experts,
            self.group.size(),
            self.num_max_tokens_per_rank,
            self.mma_type == "fp8xfp4",
            shared_experts,
            self.ranks_per_node,
            ext.ffts_config(),
            address,
            self._w8a8_forward_bytes,
            w8a8_training=True,
            max_recv_tokens=self.max_recv_tokens or 0,
        )
        self._plan_bs = bs
        self._plan_key = key

    def _prepare_w8a8_backward(self, value):
        if self._w8a8_backward_plan is None:
            runtime = self._runtime
            address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = self._buffer_api._extension()
            plan = None
            error = None
            try:
                plan = ext.W8A8BackwardPlan(
                    address + self._w8a8_forward_bytes,
                    runtime.native.capacity - self._w8a8_forward_bytes,
                    self.num_max_tokens_per_rank,
                    self.hidden,
                    self.intermediate_hidden,
                    self.num_topk,
                    self.num_experts // runtime.world_size,
                    runtime.world_size,
                    value,
                    ext.ffts_config(),
                    self.ranks_per_node,
                )
            except (TypeError, ValueError, RuntimeError) as failure:
                error = str(failure)
            self._buffer_api.collective_check(self.group, "W8A8 backward plan", error)
            self._w8a8_backward_plan = plan
        return self._w8a8_backward_plan

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            self._graph_plans[self._plan_bs] = self._plan

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            self._buffer_api._check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            self._buffer_api._check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.disable_compute_replay()

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        if not self._w8a8_training:
            return super().validate_inputs(bs, x=x)
        api = self._buffer_api
        if self._flexbal_abi:
            from ._flexbal._w8a8 import validate_inputs
        else:
            from ._native._w8a8 import validate_inputs

        error = None
        try:
            self._runtime.ensure_alive()
            api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
            value = self.x[:bs] if x is None else x
            ids, p = self.topk_idx[:bs], self.topk_weights[:bs]
            validate_inputs(self, bs, value, ids, p)
            api.check_routing(ids.cpu().tolist(), p.detach().cpu().tolist(), self.num_experts, self.num_topk)
        except (ValueError, RuntimeError, TypeError) as failure:
            error = str(failure)
        api.collective_check(self.group, "input preflight", error, bs)

    def destroy(self):
        with self._lock:
            self._runtime.close()
            if self._flexbal_abi and getattr(self, "flexbal", False):
                self._close_balance()
            self._plan = self._plan_bs = self._plan_key = None
            self._w8a8_backward_plan = None
            self._graph_plans.clear()
            self.x = self.x_sf = self.topk_idx = self.topk_weights = None


class TrainingAPI:
    """Route each entry through its own module, including framework overrides."""

    def __init__(self, api, *, flexbal):
        self.api = api
        self.flexbal = flexbal

    def mega_moe(
        self,
        x,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        *,
        shared_l1_weights=None,
        shared_l2_weights=None,
        out=None,
        timer=None,
        activation_clamp=None,
        weight_grad_dtype=None,
        weight_grad_out=None,
        shared_x=None,
        shared_out=None,
    ):
        """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

        x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
        FP8 is copied into the original communication record, never dequantized/requantized.
        With an FP8xFP8 training buffer, x and the original weights are BF16.
        The weight gradient options follow fp8_fp4_mega_moe.
        """
        return self.api._run(
            x,
            topk_idx,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            out=out,
            timer=timer,
            activation_clamp=activation_clamp,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
        )

    def _run(
        self,
        x,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        *,
        shared_l1_weights=None,
        shared_l2_weights=None,
        out=None,
        timer=None,
        cumulative_stats=None,
        activation_clamp=None,
        weight_grad_dtype=None,
        weight_grad_out=None,
        shared_x=None,
        shared_out=None,
    ):
        import torch

        if not isinstance(sym_buffer, self.api.SymmBuffer):
            raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
        if sym_buffer._w8a8_training:
            run, options = self.api._training_entry(sym_buffer, shared_x, shared_out)
            if timer is not None:
                raise ValueError("Use TimerCapture for W8A8 training")
            if out is None:
                out = torch.empty_like(x)
            return run(
                out,
                x,
                topk_idx,
                topk_weights,
                l1_weights,
                l2_weights,
                sym_buffer,
                cumulative_stats,
                activation_clamp,
                shared_l1_weights,
                shared_l2_weights,
                weight_grad_dtype=weight_grad_dtype,
                weight_grad_out=weight_grad_out,
                **options,
            )
        raise TypeError("Expected a W8A8 training buffer")

    def prepare_shared_w8a8_weights(
        self,
        l1: PreparedW8A8Weight, l2: PreparedW8A8Weight
    ) -> PreparedSharedW8A8Weights:
        """Pack framework-quantized shared weights once per weight version.

        Pass the routed format with one expert. W1 [1,2F,H]/[1,H,2F] and
        W2 [1,H,F]/[1,F,H] can both be given in the reverse order. Each direction has
        contiguous E4M3 values and E8M0 scales of shape [1,N,K/64,2]. Scales
        may come from 32x32 weight tiles or independent K-axis groups in
        each orientation. The helper waits on producer events and preserves the
        original W1 dgrad [H,2F] storage. Pass the result as prepared_shared_weights.
        With backward_weights_provider, forward can omit both dgrad pairs.
        The backward pack can omit both forward pairs unless Gate/Up must be
        recomputed, in which case include the forward W1 pair as well.
        """
        if self.flexbal:
            from ._flexbal._w8a8 import prepare_shared_weights
        else:
            from ._native._w8a8 import prepare_shared_weights

        return prepare_shared_weights(l1, l2)

    def fp8_fp4_mega_moe(
        self,
        y: Tensor,
        l1_weights: WeightPair | Tensor,
        l2_weights: WeightPair | Tensor,
        sym_buffer: SymmBuffer,
        shared_l1_weights: WeightPair | Tensor | None = None,
        shared_l2_weights: WeightPair | Tensor | None = None,
        cumulative_local_expert_recv_stats: Tensor | None = None,
        recipe: tuple[int, int, int] = (1, 1, 32),
        activation: str = "swiglu",
        activation_clamp: float | None = None,
        fast_math: bool = True,
        *,
        x: Tensor | None = None,
        timer: Tensor | None = None,
        prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None = None,
        prepared_shared_weights: PreparedSharedW8A8Weights | None = None,
        backward_weights_provider: BackwardWeightsProvider | None = None,
        weight_grad_dtype: dtype | None = None,
        weight_grad_out: tuple[Tensor, ...] | None = None,
        shared_x: Tensor | None = None,
        shared_out: Tensor | None = None,
    ):
        """Write BF16 y in place, return None; accumulate stats if supplied.

        Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
        x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
        timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
        Inference applies route weights after GMM2.
        With mma_type="fp8xfp8" and need_grad=True, pass BF16 x and routed
        weights. Unprepared BF16 weights use 32x32 block quantization before
        kernel launch. Pass prepared_weights to reuse prequantized routed weights
        and bind BF16 or FP32 master weights. In fused MXFP8 shared mode,
        prepared_shared_weights supplies the shared operands and leaves the
        BF16 or FP32 shared weight slots available for autograd. Frameworks
        can use same-shaped placeholders for prepared weights and consume
        FP32 gradients directly via weight_grad_out.
        To release prepared operands after forward, pass a per-call zero-argument
        backward_weights_provider. At backward it returns (routed, shared) for
        the same weight version, with None for each unprepared group. Supply
        dgrad operands and, for Gate/Up recomputation, the forward W1 pair.
        The provider must not capture the forward tensors. Without a provider
        autograd saves the prepared operands needed by backward.
        Native dW defaults to FP32. Select BF16 with weight_grad_dtype or supply
        BF16 output buffers and omit weight_grad_dtype.
        weight_grad_out optionally supplies (dW1, dW2) or (dW1, dW2, dSW1, dSW2).
        The backward overwrites these buffers and omits their autograd gradient
        returns. The caller must order subsequent reads and reuse across streams.
        Use these buffers to consume a gradient at a different dtype than its
        autograd weight. Training applies route weights before GMM2.
        W8A8 routed weights use either [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H].
        Prepared W8A8 training accepts K-last pairs in either order. Each scale
        follows its data. With prepared_shared_weights, the shared master slots
        support both layouts as well. Each dW follows its own master slot.
        Inference scales stay in [E,N,ceil(K/64),2] order for both layouts.
        """
        if recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
            raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math")
        if not isinstance(sym_buffer, self.api.SymmBuffer):
            raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
        import torch

        sym_buffer._runtime.ensure_alive()
        if y.ndim != 2 or y.dtype != torch.bfloat16:
            raise ValueError("y must be BF16 [BS,H]")
        bs = y.shape[0]
        if x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
            raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
        if sym_buffer._w8a8_training:
            run, options = self.api._training_entry(sym_buffer, shared_x, shared_out)
            if timer is not None:
                raise ValueError("Use TimerCapture for W8A8 training")
            ids, p = sym_buffer.topk_idx, sym_buffer.topk_weights
            # Identity slices add a full-buffer clear and copy in SliceBackward
            # for both dX and dP. Short batches still need the zero-padded gradient.
            if x is None:
                x = sym_buffer.x
                if x.shape[0] != bs:
                    x = x[:bs]
            if self.flexbal and sym_buffer.flexbal:
                options["return_counts"] = False
            result = run(
                y,
                x,
                ids if ids.shape[0] == bs else ids[:bs],
                p if p.shape[0] == bs else p[:bs],
                l1_weights,
                l2_weights,
                sym_buffer,
                cumulative_local_expert_recv_stats,
                activation_clamp,
                shared_l1_weights,
                shared_l2_weights,
                prepared_weights,
                weight_grad_dtype=weight_grad_dtype,
                weight_grad_out=weight_grad_out,
                prepared_shared=prepared_shared_weights,
                backward_weights_provider=backward_weights_provider,
                **options,
            )
            return result if shared_x is not None or shared_out is not None else None
        raise TypeError("Expected a W8A8 training buffer")
