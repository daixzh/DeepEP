# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Native W8A8 training hooks and autograd ABI."""

import sys

from .._prepared_w8a8 import (
    PreparedSharedW8A8Weights, PreparedW8A8Weight, _ordered_pairs,
    prepare_shared_weights as prepare_shared_weights,
)

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from ._gate_up import callback_gate_up, finish_shared_forward, shared_buffer, start_shared_forward
from .validation import (
    collective_check,
    resolve_weight_grad_dtype,
    training_clamp,
    validate_output_storage,
    validate_weight_grad_out as _validate_weight_grad_out,
)
from .._w8a8_training import TrainingOps, _check_routed_forward_pair, _shared_backward_pairs

# Keep hooks local to this extension, including those overridden by framework adapters.
_training = TrainingOps(sys.modules[__name__], native=True)
_quantize = _training._quantize
_block_quant = _training._block_quant
_shared_matmul = _training._shared_matmul
_saved_gate_up_planes = _training._saved_gate_up_planes
_validate_rebuilt_dispatch = _training._validate_rebuilt_dispatch
validate_inputs = _training.validate_inputs
_weight_directions = _training._weight_directions
_shared_operand = _training._shared_operand
_canonical_shared_weights = _training._canonical_shared_weights
_shared_weight_operand = _training._shared_weight_operand
_shared_w1_transposed = _training._shared_w1_transposed
shared_expert_backward = _training.shared_expert_backward
enqueue_shared_backward = _training.enqueue_shared_backward
enqueue_shared_forward = _training.enqueue_shared_forward
_provided_weights = _training._provided_weights
_shared_forward_inputs = _training._shared_forward_inputs
validate_shared = _training.validate_shared


@torch.no_grad()
def _prepare_local_weight(weight, stream, weight_quant, legacy, *, need_forward, need_dgrad):
    return _training._prepare_local_weight(
        weight, stream, weight_quant, legacy, need_forward=need_forward, need_dgrad=need_dgrad,
    )


def prepare_weights(w1, w2, weight_quant, *, phase="both"):
    return _training.prepare_weights(w1, w2, weight_quant, phase=phase)


def _token_operand(x):
    rows = x.T.contiguous()
    tail = -x.shape[0] % 64
    return _shared_operand(torch.nn.functional.pad(rows, (0, tail)) if tail else rows)


def _separate_forward(state, output):
    if len(state) == 8:
        state = (*state[:4], *_shared_operand(state[0]), *state[4:])
    return (*state, output)


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, prepared, legacy):
    return _training._launch_forward(
        owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, prepared, legacy,
    )


def _prepare_backward(ctx, dy, caller):
    owner = ctx.owner
    try:
        contiguous_dy = dy.contiguous()
        if contiguous_dy is not dy:
            dy.record_stream(caller)
            ctx.allocations.remember((contiguous_dy,))
    except (TypeError, ValueError, RuntimeError) as failure:
        # Match the other ranks' existing first-plan rendezvous even if the local copy fails.
        if owner._w8a8_backward_plan is None:
            collective_check(owner.group, "W8A8 backward plan", str(failure) or type(failure).__name__)
        raise
    plan = owner._prepare_w8a8_backward(contiguous_dy)
    return plan, contiguous_dy


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, prepared,
        weight_grad_dtype, weight_grad_out, prepared_shared, backward_weights_provider=None, legacy_weights=None, *extra,
    ):
        return _training.forward(
            ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, prepared, weight_grad_dtype,
            weight_grad_out, prepared_shared, backward_weights_provider, legacy_weights, extra,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None, shared_dy=None):
        return _training.backward(ctx, dy, _counts, shared_dy)


def _check_prepared(prepared, forward_shapes, device):
    for operand, (experts, n, k) in zip(prepared, forward_shapes):
        shape = (experts, k, n) if operand.forward_row_major else (experts, n, k)
        if (
            operand.forward_pair is None
            or tuple(operand.forward_pair[0].shape) != shape
            or operand.forward_pair[0].device != device
        ):
            raise ValueError("Prepared routed weights must match the local layer shape and device")
        if operand.forward_row_major and operand.forward_pair[1].shape != (experts, k // 64, n, 2):
            raise ValueError("Row-major routed weights require [E,K/64,N,2] forward scales")


def _check_outputs(match, inputs, y, stats, e, weight_grad_out):
    if y.requires_grad:
        raise ValueError("y must be separate storage without an existing autograd history")
    if stats is not None:
        match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
    return validate_output_storage(inputs, y, stats, collect_ranges=weight_grad_out is not None)


def _gradient_outputs(weight_grad_out, weight_grad_dtype, weights, prepared, allow_shared, inputs, y, stats, input_ranges):
    # Routed MXFP8 planes are additional dW exclusions. A provider may
    # supply dgrad later, so only check planes present in this call.
    routed = (t for w in (prepared or ()) for t in w.forward_pair + (w.dgrad_pair or ()))
    return _validate_weight_grad_out(
        weight_grad_out, weight_grad_dtype, weights, routed,
        allow_shared,
        input_ranges=input_ranges,
    )


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None, *,
        weight_grad_dtype=None, weight_grad_out=None, prepared_shared=None, backward_weights_provider=None,
        shared_x=None, shared_out=None):
    return _training.run(
        y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1, sw2, prepared,
        weight_grad_dtype=weight_grad_dtype, weight_grad_out=weight_grad_out,
        prepared_shared=prepared_shared, backward_weights_provider=backward_weights_provider,
        shared_x=shared_x, shared_out=shared_out,
    )
