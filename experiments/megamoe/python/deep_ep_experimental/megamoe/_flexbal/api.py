# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from functools import lru_cache
import importlib
import math
import os
import sys
from typing import TYPE_CHECKING, Literal

from ..api import SymmBuffer as _BaseBuffer, _MegaRuntime, _routed_weight_layout, _extension as _primary_extension
from ..api import _default_flexbal_max_recv_tokens, _pair, _check_fp4_weight_format, _require_build_mode
from .._w8a8_api import TrainingAPI, W8A8Buffer, _check_shared_fp8_weight_format
from deep_ep._runtime import _physical_device_id, integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from ..validation import check_routing, collective_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from torch import Tensor, dtype
    from torch.distributed import ProcessGroup
    from ._w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

    WeightPair = tuple[Tensor, Tensor]
    BackwardWeightsProvider = Callable[
        [], tuple[tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None, PreparedSharedW8A8Weights | None]
    ]


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
    primary = _primary_extension()
    if primary.api_protocol == 16:
        return primary
    try:
        extension = importlib.import_module(".._flexbal_C", __package__)
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 16:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    return extension


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, train, w8a8_train, bf16_train, flexbal_train or flexbal_dev)."""
    # Wheels predating selective builds always shipped all three capabilities.
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    _require_build_mode(build_mode(), bf16_training, w8a8_training, flexbal=True)


def _flexbal_direct_home(owner):
    # Routed recompute retains a private physical W1 and scales across
    # microbatches. Only saved Gate/Up can reuse the compact replica arena.
    return (owner.fuse_shared_and_redispatch and owner.gmm1_save_type in ("bf16", "mxfp8")
            and not owner.flexbal_owner_push and not owner.dispatch_bf16)


class SymmBuffer(W8A8Buffer):
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    This Beta supports nonempty, same-BS calls and one device operation at a time per buffer.
    Differentiable forwards retain independent states for their backwards.
    With fused MXFP8 shared and redispatch, shared_weight_quant="2d" selects
    32x32 block scales for the BF16 shared weights supplied to the operator.
    W8A8 training defaults to eight ranks per node. Pass the actual count for other layouts.
    The legacy backward_dispatch_qp_weights keyword is accepted and ignored. SHMEM assigns the physical QPs.
    """

    _buffer_api = _training_api = sys.modules[__name__]
    _flexbal_abi = True

    def _init_flexbal(self, shared_weight_quant, flexbal_proportional, flexbal_fixed_owner, placement_cost,
                      flexbal_owner_push, flexbal_planner, flexbal_locality_quota, fuse_shared_and_redispatch,
                      udma_stages, save_dispatched_x, balance_offset):
        import torch

        self._shared_weight_quant = shared_weight_quant
        self.flexbal_proportional = flexbal_proportional
        self.flexbal_fixed_owner = flexbal_fixed_owner
        self.flexbal_cost_ns = placement_cost
        self.flexbal_owner_push = flexbal_owner_push
        self.flexbal_planner = flexbal_planner
        self.flexbal_locality_quota = flexbal_locality_quota
        self._host_plan_cache = {}
        self._v4_last_opts = None
        self.fuse_shared_and_redispatch = fuse_shared_and_redispatch
        self.dispatch_rebuilder_factory = None
        self._balance = self.last_plan = None
        self._mx_replica_ready = None
        self._w8a8_standalone = True
        # FlexBal configuration validation already requires 256-aligned H/F.
        self._p1_udma_replica_pipeline = (
            udma_stages == 31 and _flexbal_direct_home(self)
            and self.num_shared_experts > 0 and self.shared_precision == "mxfp8"
            and self.save_shared_gate_up and not save_dispatched_x
        )
        self._mx_shared_weight_planes = {}
        self._weight_stream = torch.npu.Stream(device=self._device)
        self._sequence = self._gradient_epoch = 0
        self._balance_offset = balance_offset

    def _allocate_weight_arena(self, home):
        # W1 and W2 in two orientations plus one E8M0 scale per 32 values.
        self._symmetric_weight_layer_bytes = 6 * home * self.hidden * self.intermediate_hidden * 33 // 32
        physical_device = _physical_device_id(self._device.index, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
        self._symmetric_weight_arena = require_native("MegaMoE")._SymmetricWeightArena(
            self._symmetric_weight_layers * self._symmetric_weight_layer_bytes, physical_device
        )

    def _setup_balance(self, ext, capacity, balance_offset, size, home):
        address = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
        error = None
        try:
            self._balance = ext.BalancePlan(address, capacity, balance_offset, self._runtime.rank, size,
                                            self.x, self.hidden, self.intermediate_hidden, home, home)
            if self.flexbal_cost_ns is not None:
                self._balance.enable_rank_planner(cost_ns=self.flexbal_cost_ns)
            elif self.flexbal_planner in ("device_v4", "owner_cost") or self.flexbal_locality_quota:
                mode = {"device_v4": 1, "owner_cost": 2}.get(self.flexbal_planner, 0)
                self._balance.enable_rank_planner(
                    planner_mode=mode, locality_quota=self.flexbal_locality_quota,
                    has_shared=self.num_shared_experts > 0,
                )
                self._v4_last_opts = (mode, self.flexbal_locality_quota, True, self.num_shared_experts > 0)
            else:
                self._balance.enable_rank_planner()
        except Exception as failure:
            error = str(failure)
        try:
            collective_check(self.group, "FlexBal window setup", error)
            if self._w8a8_training:
                self._prepare_w8a8_backward(self.x)
        except Exception:
            self.destroy()
            raise

    def _close_balance(self):
        if self._balance is not None:
            self._balance.close()
            self._balance = self.last_plan = None
        self._mx_replica_ready = None
        self._replica_execution_arena = (None, {})
        self._symmetric_weight_range = self._symmetric_weight_arena = None
        self._symmetric_weight_slot_epochs = []
        self._symmetric_weight_slot_ready = []
        self._runtime._weight_arena = None
        self._mx_shared_weight_planes.clear()

    def _symmetric_weight_addresses(self, planes):
        if self._symmetric_weight_range is None:
            return ()
        local, symmetric, size = self._symmetric_weight_range
        offsets = tuple(plane.data_ptr() - local for plane in planes)
        registered = tuple(0 <= offset <= size - plane.nbytes for offset, plane in zip(offsets, planes))
        if all(registered):
            return tuple(symmetric + offset for offset in offsets)
        if any(registered):
            raise ValueError("All four MXFP8 planes must belong to the same registered weight arena")
        return ()

    def _wait_symmetric_slot_free(self, slot: int, stream) -> None:
        ready = getattr(self, "_symmetric_weight_slot_ready", ())
        if 0 <= slot < len(ready) and ready[slot] is not None:
            consumer_stream, done_event = ready[slot]
            if stream != consumer_stream:
                stream.wait_event(done_event)

    def _record_symmetric_slot_ready(self, slot: int, stream, event=None) -> None:
        ready = getattr(self, "_symmetric_weight_slot_ready", ())
        if 0 <= slot < len(ready):
            ready[slot] = (stream, event if event is not None else stream.record_event())

    def _mark_symmetric_slot_used(self, slot: int, stream) -> None:
        self._record_symmetric_slot_ready(slot, stream)

    def _slot_allocator(self, slot: int):
        arena = self._symmetric_weight_arena
        keepalive = arena.keepalive()
        offset = slot * self._symmetric_weight_layer_bytes
        end = offset + self._symmetric_weight_layer_bytes
        view = _extension()._symmetric_weight_view

        def allocate(weight, shape, dtype):
            nonlocal offset
            size = math.prod(shape)
            if offset + size > end:
                raise ValueError("Prepared weight planes exceed the registered layer slot")
            tensor = view(weight, arena.local_address(offset, size), shape, dtype, keepalive)
            offset += size
            return tensor

        return allocate

    def _stage_symmetric_weights(
        self,
        prepared,
        *,
        slot: int = 0,
        need_forward: bool,
        need_dgrad: bool,
        caller_stream=None,
    ):
        """D2D-copy already-quantized MXFP8 weight directions into a registered slot."""
        import torch
        from ._w8a8 import PreparedW8A8Weight, _RegisteredW8A8Weight

        if self._symmetric_weight_arena is None or type(slot) is not int or not 0 <= slot < self._symmetric_weight_layers:
            raise ValueError("Select a registered symmetric weight layer slot")
        if (
            not isinstance(prepared, (tuple, list))
            or len(prepared) != 2
            or not all(isinstance(w, PreparedW8A8Weight) for w in prepared)
        ):
            raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
        if not need_forward and not need_dgrad:
            raise ValueError("Symmetric weight staging requires forward or dgrad operands")

        home = self.num_experts // self._runtime.world_size
        h, f = self.hidden, self.intermediate_hidden
        if need_forward and prepared[0].forward_row_major != prepared[1].forward_row_major:
            raise ValueError("Both forward pairs must use the same layout")
        expected_fwd = (
            ((home, h, 2 * f), (home, h // 64, 2 * f, 2)),
            ((home, f, h), (home, f // 64, h, 2)),
        ) if prepared[0].forward_row_major else (
            ((home, 2 * f, h), (home, 2 * f, h // 64, 2)),
            ((home, h, f), (home, h, f // 64, 2)),
        )
        expected_bwd = (
            ((home, h, 2 * f), (home, h, f // 32, 2)),
            ((home, f, h), (home, f, h // 64, 2)),
        )

        def check_pair(pair, shapes, name):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Prepared routed {name} weights must contain (data, scale)")
            for tensor, shape, dtype in zip(pair, shapes, (torch.float8_e4m3fn, torch.float8_e8m0fnu)):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device != self._device
                    or tensor.dtype != dtype
                    or tuple(tensor.shape) != shape
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"Prepared routed {name} weights must be contiguous on {self._device} with shape {shape}"
                    )

        for weight, fwd_shapes, bwd_shapes in zip(prepared, expected_fwd, expected_bwd):
            if need_forward:
                check_pair(weight.forward_pair, fwd_shapes, "forward")
            if need_dgrad:
                check_pair(weight.dgrad_pair, bwd_shapes, "dgrad")

        stream = caller_stream if caller_stream is not None else npu_api().current_stream(self._device)
        for weight in prepared:
            if weight.ready is not None and stream != weight.stream:
                stream.wait_event(weight.ready)
        self._wait_symmetric_slot_free(slot, stream)
        epoch = self._bump_symmetric_slot_epoch(slot)
        allocate = self._slot_allocator(slot)

        sources, destinations = [], []

        def reserve_pair(pair):
            with torch.no_grad():
                copied = []
                for src in pair:
                    dst = allocate(src, tuple(src.shape), src.dtype)
                    sources.append(src)
                    destinations.append(dst)
                    src.record_stream(stream)
                    copied.append(dst)
                return tuple(copied)

        staged_specs = [
            (
                reserve_pair(weight.forward_pair) if need_forward else None,
                reserve_pair(weight.dgrad_pair) if need_dgrad else None,
            )
            for weight in prepared
        ]
        stage = getattr(_extension(), "_stage_mx_replica", None)
        with npu_api().stream(stream):
            if stage is not None:
                stage(sources, destinations)
            else:
                # Compatibility with older wheels.
                with torch.no_grad():
                    for src, dst in zip(sources, destinations):
                        dst.view(torch.uint8).copy_(src.view(torch.uint8))
        ready_evt = stream.record_event()
        self._record_symmetric_slot_ready(slot, stream, ready_evt)
        staged = tuple(
            _RegisteredW8A8Weight(
                fwd_pair, bwd_pair, stream, ready_evt, forward_row_major=need_forward and weight.forward_row_major,
                sym_slot=slot, sym_epoch=epoch,
            )
            for weight, (fwd_pair, bwd_pair) in zip(prepared, staged_specs)
        )
        bundled = getattr(prepared, "shared", None)
        if bundled is not None:
            from ._w8a8_flexbal import _PreparedWeightsWithShared

            return _PreparedWeightsWithShared(staged, bundled)
        return staged

    def _bump_symmetric_slot_epoch(self, slot: int) -> int:
        self._symmetric_weight_slot_epochs[slot] += 1
        return self._symmetric_weight_slot_epochs[slot]

    def _check_symmetric_slot_epoch(self, slot: int, epoch: int, stage: str) -> None:
        epochs = getattr(self, "_symmetric_weight_slot_epochs", None)
        if epochs is not None and 0 <= slot < len(epochs) and epochs[slot] != epoch:
            raise ValueError(
                f"Symmetric weight slot {slot} was overwritten before {stage}; "
                "pass backward_weights_provider to reuse one slot across layers, or increase symmetric_weight_layers"
            )

    def _prepare(self, bs, limit=0.0, save_type=None, experts=None, *, capturing=None):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from .._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if self._w8a8_training:
            return self._prepare_w8a8_training(bs, experts)
        return self._prepare_inference(bs, capturing)

    def _prepare_w8a8_training(self, bs, experts=None):
        # Shared training planes are folded into one physical FFN.
        shared_experts = int(self.num_shared_experts > 0)
        if self.shared_forward is not None:
            shared_experts = 0
        if self._flexbal_dev:
            if bs != self.num_max_tokens_per_rank:
                raise ValueError("flexbal_dev requires a full configured batch")
            # prepare() and the actual launch must agree on all physical slots.
            experts = 2 * (self.num_experts // self.group.size())
        experts = experts if self.flexbal and experts is not None else self.num_experts // self.group.size()
        key = (bs, self.max_recv_tokens, shared_experts)
        if self.flexbal:
            key += (experts,)
        if self._plan_key == key:
            return
        self._create_training_plan(bs, shared_experts, key, experts)

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())


def _training_entry(buffer, shared_x, shared_out):
    if buffer.flexbal:
        from ._w8a8_flexbal import run

        return run, {"shared_x": shared_x, "shared_out": shared_out}
    if shared_x is not None or shared_out is not None:
        raise ValueError("Use w8a8_train, train or full for Native with separate shared input/output")
    from ._w8a8 import run

    return run, {}


def prepare_w8a8_weights(
    l1_weights: Tensor,
    l2_weights: Tensor,
    *,
    weight_quant: str = "2d",
    phase: Literal["both", "forward", "backward", "backward_recompute"] = "both",
    sym_buffer: SymmBuffer | None = None, symmetric_layer: int | None = None,
    shared_weights: tuple[Tensor, Tensor] | None = None,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]:
    """Build the requested MXFP8 orientations from local FP32 or BF16 weights.

    "2d" uses one E8M0 scale per 32x32 block and transposes the same FP8
    values for backward. "1d" quantizes each orientation separately along K.
    The default "both" prepares forward and dgrad pairs for reuse. With
    backward_weights_provider, use "forward" for prepared_weights and
    "backward" in the provider for the same parameter version. Use
    "backward_recompute" when recomputing Gate/Up to include forward W1
    alongside both dgrad pairs. Omitted pairs are None.
    Storage contains quantized values and scales only. The positional weight
    tensors in fp8_fp4_mega_moe carry gradients back to the model parameters.
    Accepts both canonical and Megatron weights. The resulting pairs always
    use GEMM order. Reuse them until the source weight version changes.

    W8A8 FlexBal requires sym_buffer and symmetric_layer together to prepare into a registered
    layer slot. All EP ranks must select the same slot. Leave its contents
    intact until every backward that uses this snapshot has finished, or use
    phase="forward"/"backward" with backward_weights_provider to safely reuse a
    single slot (symmetric_weight_layers=1) across layers.

    Pass shared_weights=(sw1, sw2) to include an explicit native 2D MXFP8
    shared expert snapshot for fused FlexBal. Shared BF16 masters may use
    [1,2F,H]/[1,H,F] or [1,H,2F]/[1,F,H]. Keep this result with the routed
    snapshot and build it again after updating the shared parameters.
    """
    from ._w8a8 import _RegisteredW8A8Weight, prepare_weights

    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if getattr(sym_buffer, "_flexbal_dev", False) and (
        weight_quant != "2d" or shared_weights is None or phase != "both"
    ):
        raise ValueError("flexbal_dev requires registered 2D MXFP8 weights including shared_weights and phase='both'")

    def finish(routed):
        if shared_weights is None:
            return routed
        from ._w8a8_flexbal import prepare_shared_weights
        return prepare_shared_weights(routed, shared_weights, l1_weights.device, phase=phase)

    if sym_buffer is None and symmetric_layer is None:
        return finish(prepare_weights(l1_weights, l2_weights, weight_quant, phase=phase))
    if (not isinstance(sym_buffer, SymmBuffer) or type(symmetric_layer) is not int
            or not 0 <= symmetric_layer < sym_buffer._symmetric_weight_layers):
        raise ValueError("Select a registered symmetric weight layer slot")
    with sym_buffer._lock:
        sym_buffer._runtime.ensure_alive()
        if l1_weights.device != sym_buffer.x.device or l2_weights.device != sym_buffer.x.device:
            raise ValueError("Symmetric weights must be on the buffer's device")
        home = sym_buffer.num_experts // sym_buffer._runtime.world_size
        _routed_weight_layout(l1_weights, l2_weights, (home, sym_buffer.hidden, sym_buffer.intermediate_hidden))
        stream = npu_api().current_stream(sym_buffer._device)
        sym_buffer._wait_symmetric_slot_free(symmetric_layer, stream)
        epoch = sym_buffer._bump_symmetric_slot_epoch(symmetric_layer)
        routed = prepare_weights(
            l1_weights, l2_weights, weight_quant,
            allocate=sym_buffer._slot_allocator(symmetric_layer), phase=phase,
        )
        sym_buffer._record_symmetric_slot_ready(symmetric_layer, stream, routed[-1].ready)
        routed = tuple(
            _RegisteredW8A8Weight(*w, sym_slot=symmetric_layer, sym_epoch=epoch) for w in routed
        )
        return finish(routed)


def register_w8a8_weights(
    prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight],
    *,
    sym_buffer: SymmBuffer,
    symmetric_layer: int = 0,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]:
    """D2D-stage framework-quantized MXFP8 weights into a registered FlexBal slot without re-quantizing.

    Intended for frameworks that already quantize weights into ordinary NPU memory and want
    to overlap staging into slot 0/1 with Attention or MoE compute on an async stream.
    For raw routed [E,K,N] data and [E,K/64,N,2] scales, set forward_row_major=True
    on both PreparedW8A8Weight objects. All ranks must use the same layout.
    Dgrad pairs remain K-last. Recompute reads W1 in its original forward layout.
    """
    from ._w8a8 import PreparedW8A8Weight, _ordered_pairs

    if (
        not isinstance(sym_buffer, SymmBuffer)
        or type(symmetric_layer) is not int
        or not 0 <= symmetric_layer < sym_buffer._symmetric_weight_layers
    ):
        raise ValueError("Select a registered symmetric weight layer slot")
    if (
        not isinstance(prepared_weights, (tuple, list))
        or len(prepared_weights) != 2
        or not all(isinstance(w, PreparedW8A8Weight) for w in prepared_weights)
    ):
        raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
    if all(w.forward_pair is not None for w in prepared_weights) or all(w.dgrad_pair is not None for w in prepared_weights):
        prepared_weights = _ordered_pairs(prepared_weights)
    need_forward = all(w.forward_pair is not None for w in prepared_weights)
    need_dgrad = all(w.dgrad_pair is not None for w in prepared_weights)
    if not need_forward and not need_dgrad:
        raise ValueError("register_w8a8_weights requires at least one complete forward or dgrad pair")
    with sym_buffer._lock:
        sym_buffer._runtime.ensure_alive()
        stream = npu_api().current_stream(sym_buffer._device)
        return sym_buffer._stage_symmetric_weights(
            prepared_weights,
            slot=symmetric_layer,
            need_forward=need_forward,
            need_dgrad=need_dgrad,
            caller_stream=stream,
        )


def prepare_quantized_w8a8_weights(
    w1: WeightPair, w2: WeightPair, *,
    expert_kind: Literal["routed", "shared"],
    phase: Literal["forward", "backward", "backward_recompute"],
    forward_w1: WeightPair | None = None,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight] | PreparedSharedW8A8Weights:
    """Consume one expert group's already quantized (E4M3 data, E8M0 scale) pairs.

    Routed W1/W2 use [E,H,2F] / [E,F,H] with column scales for forward,
    row scales for backward. Shared W1/W2 use [1,2F,H] / [1,H,F] with
    row scales for forward, column scales for backward. For [E,R,C] data,
    row scales are [E,R,C/64,2] and column scales are [E,R/64,C,2].
    All inputs must be contiguous. Shared dgrad is packed on the current
    stream. The other operands borrow their input storage.

    Call on the producer stream after all inputs are ready. Pass the results
    as prepared_weights and prepared_shared_weights for forward. Return
    (routed, shared) from backward_weights_provider for the same parameter
    version. Only backward_recompute takes an extra forward_w1 pair, in
    forward layout. Do not overwrite borrowed storage while it is in use.
    """
    from ._w8a8 import prepare_quantized_weights

    return prepare_quantized_weights(w1, w2, expert_kind, phase, forward_w1)


_calls = TrainingAPI(sys.modules[__name__], flexbal=True)
mega_moe = _calls.mega_moe
_run = _calls._run
prepare_shared_w8a8_weights = _calls.prepare_shared_w8a8_weights
fp8_fp4_mega_moe = _calls.fp8_fp4_mega_moe
