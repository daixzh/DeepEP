# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from functools import lru_cache
import importlib
import sys
from typing import TYPE_CHECKING, Literal

from ..api import SymmBuffer as _BaseBuffer, _MegaRuntime, _routed_weight_layout
from ..api import _pair, _check_fp4_weight_format, _require_build_mode
from .._w8a8_api import TrainingAPI, W8A8Buffer, _check_shared_fp8_weight_format
from deep_ep._runtime import integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from .validation import check_routing, collective_check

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
    try:
        extension = importlib.import_module(".._native_C", __package__)
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 16:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    return extension


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, train, w8a8_train or bf16_train)."""
    # Wheels predating selective builds always shipped all three capabilities.
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    _require_build_mode(build_mode(), bf16_training, w8a8_training, flexbal=False)


class SymmBuffer(W8A8Buffer):
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    This Beta supports nonempty, same-BS calls and one device operation at a time per buffer.
    Differentiable forwards retain independent states for their backwards.
    W8A8 training defaults to eight ranks per node. Pass the actual count for other layouts.
    The legacy backward_dispatch_qp_weights keyword is accepted and ignored. SHMEM assigns the physical QPs.
    """

    _buffer_api = _training_api = sys.modules[__name__]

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
        flexbal: bool = False,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        save_shared_gate_up: bool = True,
        shared_gmm1_save_type: str | None = None,
        dispatch_bf16: bool = False,
        shared_precision: str = "mxfp8",
        shared_weight_quant: Literal["1d", "2d"] = "1d",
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
        # Keep the historical position of the keyword-only flexbal argument.
        super().__init__(
            group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
            num_shared_experts, mma_type, activation, ranks_per_node=ranks_per_node, timeout=timeout,
            need_grad=need_grad, gmm1_save_type=gmm1_save_type, max_recv_tokens=max_recv_tokens,
            debug_collectives=debug_collectives, save_dispatched_x=save_dispatched_x,
            save_shared_gate_up=save_shared_gate_up, shared_gmm1_save_type=shared_gmm1_save_type,
            dispatch_bf16=dispatch_bf16, shared_precision=shared_precision, shared_weight_quant=shared_weight_quant,
            flexbal=flexbal, flexbal_proportional=flexbal_proportional, flexbal_fixed_owner=flexbal_fixed_owner,
            flexbal_cost_ns=flexbal_cost_ns, flexbal_owner_push=flexbal_owner_push, flexbal_planner=flexbal_planner,
            flexbal_locality_quota=flexbal_locality_quota, symmetric_weight_layers=symmetric_weight_layers,
            fuse_shared_and_redispatch=fuse_shared_and_redispatch, forward_dispatch=forward_dispatch,
            forward_combine=forward_combine, backward_redispatch=backward_redispatch,
            backward_dispatch=backward_dispatch, backward_combine=backward_combine,
            route_weight_before_quant=route_weight_before_quant, variable_token_counts=variable_token_counts,
            backward_dispatch_qp_weights=backward_dispatch_qp_weights,
        )

    def _prepare(self, bs, limit=0.0, save_type=None, *, capturing=None):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from .._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if self._w8a8_training:
            return self._prepare_w8a8_training(bs)
        return self._prepare_inference(bs, capturing)

    def _prepare_w8a8_training(self, bs):
        # Shared training planes are folded into one physical FFN.
        shared_experts = int(self.num_shared_experts > 0)
        if self.shared_forward is not None:
            shared_experts = 0
        key = (bs, self.max_recv_tokens, shared_experts)
        if self._plan_key == key:
            return
        self._create_training_plan(bs, shared_experts, key, self.num_experts // self.group.size())

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())


def _training_entry(buffer, shared_x, shared_out):
    from ._w8a8 import run

    return run, {"shared_x": shared_x, "shared_out": shared_out}


def prepare_w8a8_weights(
    l1_weights: Tensor,
    l2_weights: Tensor,
    *,
    weight_quant: str = "2d",
    phase: Literal["both", "forward", "backward", "backward_recompute"] = "both",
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
    """
    from ._w8a8 import prepare_weights

    return prepare_weights(l1_weights, l2_weights, weight_quant, phase=phase)


_calls = TrainingAPI(sys.modules[__name__], flexbal=False)
mega_moe = _calls.mega_moe
_run = _calls._run
prepare_shared_w8a8_weights = _calls.prepare_shared_w8a8_weights
fp8_fp4_mega_moe = _calls.fp8_fp4_mega_moe
