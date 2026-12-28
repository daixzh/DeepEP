# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe.validation import collective_check


def test_output_and_stats_aliases_rejected_before_launch(backend):
    b = backend.buffer
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    with pytest.raises(ValueError, match="alias"):
        api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=b.topk_idx[0])
    with pytest.raises(ValueError, match="overlap"):
        api.fp8_fp4_mega_moe(y, *weights(), b, x=y)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("bad", [-1, 4, 0])
def test_collective_routing_preflight_rejects_bad_ids(backend, bad):
    backend.buffer.topk_idx.data[0, 1] = bad
    with pytest.raises(ValueError, match="rank=0.*token=0"):
        backend.buffer.validate_inputs(17)


def test_collective_remote_error_and_bs_mismatch(backend):
    def mismatched(output, value, **kwargs):
        output[:] = [value, (None, 96)]

    backend.dist.all_gather_object = mismatched
    with pytest.raises(ValueError, match="ranks disagree.*rank=1: 96"):
        collective_check(backend.buffer.group, "prepare", None, 17)

    def failed(output, value, **kwargs):
        output[:] = [value, ("out of memory", 17)]

    backend.dist.all_gather_object = failed
    with pytest.raises(ValueError, match="rank=1: out of memory"):
        collective_check(backend.buffer.group, "prepare", None, 17)


def test_timer_disabled_and_destroyed_buffer_fail_explicitly(backend):
    backend.ext.timer_enabled = False
    with pytest.raises(RuntimeError, match="DEEPEP_MEGAMOE_TIMER"):
        backend.buffer.allocate_timer()
    backend.buffer.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), backend.buffer)


def test_fp8_weights_remain_nd_without_fp4_format_cast(backend):
    pair = (Tensor(np.zeros((1, 128, 128)), "float8_e4m3fn"), Tensor(np.full((1, 128, 2, 2), 127), "float8_e8m0fnu"))
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair):
        assert weight is pair[0]
        np.testing.assert_array_equal(scale.data, pair[1].data)
    assert not any(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events)


@pytest.mark.parametrize("row_major", [False, True])
@pytest.mark.parametrize("shared_precision", [None, "bf16", "mxfp8"])
def test_full_w8_inference_uses_original_forward_abi(backend, monkeypatch, row_major, shared_precision):
    from deep_ep_experimental.megamoe._flexbal import api as flex

    for name in ("npu_api", "require_native", "_MegaRuntime"):
        monkeypatch.setattr(flex, name, getattr(api, name))
    monkeypatch.setattr(sys.modules["torch"], "Tensor", Tensor, raising=False)
    shared_mx = tuple(object() for _ in range(4))
    quantize = Mock(side_effect=[shared_mx[:2], shared_mx[2:]])
    monkeypatch.setitem(sys.modules, flex.__package__ + "._w8a8", SimpleNamespace(_shared_operand=quantize))
    x = Tensor(np.zeros((17, 1024)), "bfloat16")
    y = Tensor(np.empty_like(x.data), x.dtype)
    counts = Tensor([12, 22], "int32")
    plan = Mock()
    plan.forward.return_value = (y, counts)
    ext = SimpleNamespace(
        build_mode="full",
        buffer_size=Mock(return_value=2 << 20),
        training_udma_qps=lambda: 32,
        ffts_config=lambda: 123,
        Plan=Mock(return_value=plan),
    )
    monkeypatch.setattr(flex, "_extension", lambda: ext)
    options = dict(num_shared_experts=1, shared_precision=shared_precision) if shared_precision else {}
    b = api.SymmBuffer(
        backend.buffer.group,
        4,
        17,
        2,
        1024,
        256,
        mma_type="fp8xfp8",
        forward_dispatch="udma",
        forward_combine="udma",
        **options,
    )
    try:
        assert type(b) is flex.SymmBuffer and b._training_api is None
        ext.buffer_size.assert_called_once_with(2, 2, 17, 2, 1024, False)
        b.prepare(17)
        assert ext.Plan.call_args.args[1:8] == (256, 2, 2, 2, 17, False, int(bool(shared_precision)))

        def pair(n, k):
            w = Tensor(np.zeros((2, k, n) if row_major else (2, n, k)), "float8_e4m3fn")
            return w, Tensor(np.full((2, n, k // 64, 2), 127), "float8_e8m0fnu")

        a, d = pair(512, 1024), pair(1024, 256)
        l1, l2 = api.transform_weights_for_mega_moe(a, d, layout="legacy", keep_planar=False, legacy_batch_size=17)
        assert l1[0] is a[0] and l2[0] is d[0]
        assert l1[1].shape == (2, 512, 16, 2) and l2[1].shape == (2, 1024, 4, 2)
        sw1 = Tensor(np.zeros((1, 512, 1024)), "bfloat16") if shared_precision else None
        sw2 = Tensor(np.zeros((1, 1024, 256)), "bfloat16") if shared_precision else None
        result = api.mega_moe(
            x,
            b.topk_idx,
            b.topk_weights,
            l1,
            l2,
            b,
            out=y,
            shared_l1_weights=sw1,
            shared_l2_weights=sw2,
            activation_clamp=10,
        )
        assert result == (y, counts)
        expected_mx = shared_mx if shared_precision == "mxfp8" else ()
        plan.forward.assert_called_once_with(
            x,
            None,
            b.topk_idx,
            b.topk_weights,
            a[0],
            d[0],
            l1[1],
            l2[1],
            None,
            sw1,
            sw2,
            None,
            None,
            y,
            False,
            10.0,
            expected_mx,
            3,
        )
        with pytest.raises(ValueError, match="activation_clamp"):
            api.mega_moe(x, b.topk_idx, b.topk_weights, l1, l2, b, activation_clamp=float("nan"))
        if shared_precision:
            with pytest.raises(ValueError, match="original BF16"):
                api.fp8_fp4_mega_moe(y, l1, l2, b, sw1, sw2)
        else:
            stats = Tensor([0, 0], "int32")
            assert api.fp8_fp4_mega_moe(y, l1, l2, b, cumulative_local_expert_recv_stats=stats) is None
            assert plan.forward.call_args.args[14:] == (False, None, (), 3)
            assert stats.tolist() == [12, 22]
    finally:
        b.destroy()


def test_store_group_public_configuration_and_prepare_without_process_group(backend, monkeypatch):
    from deep_ep._store import StoreGroup

    stages = []
    group = StoreGroup(None, 0, 2, prefix="api-test")

    def gather(value, stage):
        stages.append(stage)
        return [value, value]

    group.all_gather = gather

    def forbidden(*args, **kwargs):
        pytest.fail("Store API accessed a ProcessGroup")

    monkeypatch.setattr(backend.dist, "get_world_size", forbidden)
    monkeypatch.setattr(backend.dist, "all_gather_object", forbidden)
    buffer = api.SymmBuffer(group, 4, 17, 2, 1024, 256)
    buffer.topk_idx.data[:] = [0, 1]
    buffer.topk_weights.data[:] = [0.4, 0.6]
    buffer.validate_inputs(17)
    buffer.prepare(17)
    buffer.destroy()
    assert stages == [
        "check:configuration",
        "check:input allocation",
        "check:input preflight",
        "check:prepare",
        "check:prepare BS=17",
    ]


def test_store_group_ep256_with_eight_bf16_experts_per_rank(backend, monkeypatch):
    group = api.StoreGroup(None, 255, 256, prefix="ep256", bf16=True)
    monkeypatch.setattr(group, "all_gather", lambda value, stage: [value] * group.size())
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = dict(mma_type="bf16xbf16", need_grad=True, max_recv_tokens=128)
    with pytest.raises(ValueError, match="num_experts"):
        api.SymmBuffer(group, 256 * 9, 17, 2, 1024, 256, **options)
    for mma_type in ("fp8xfp4", "fp8xfp8"):
        with pytest.raises(ValueError, match="world_size"):
            api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, mma_type=mma_type)
    buf = api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, **options)
    try:
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 2, 256, 8, 128, True)
    finally:
        buf.destroy()


@pytest.mark.parametrize("world,homes,width", [(8, 8, 8), (32, 16, 4), (64, 8, 8), (128, 4, 8)])
def test_bf16_sizing_uses_plan_topology(backend, monkeypatch, world, homes, width):
    group = api.StoreGroup(None, 0, world, prefix="bf16", bf16=True)
    monkeypatch.setattr(group, "all_gather", lambda value, stage: [value] * group.size())
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    buf = api.SymmBuffer(
        group,
        world * homes * 2,
        32,
        16,
        1536,
        1536,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=1024,
        ranks_per_node=width,
    )
    try:
        backend.ext.bf16_buffer_size.assert_called_once_with(
            32, 1536, 1536, 16, world, homes * 2, 1024, True, ranks_per_node=width
        )
    finally:
        buf.destroy()


@pytest.mark.parametrize("bits", range(8))
def test_bf16_window_uses_buffer_options(backend, monkeypatch, bits):
    group = api.StoreGroup(None, 0, 8, prefix="features", bf16=True)
    monkeypatch.setattr(group, "all_gather", lambda value, stage: [value] * group.size())
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    backend.ext.training_udma_qps = lambda: 8
    options = api._TrainingOptions(bool(bits & 1), bool(bits & 2), bool(bits & 4))
    buf = api.SymmBuffer(
        group,
        128,
        32,
        16,
        1536,
        1536,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=1024,
        ranks_per_node=4,
        udma_stages=31,
        gmm1_save_type="none",
        _training_options=options,
    )
    try:
        expected = options._asdict() if bits else {}
        backend.ext.bf16_buffer_size.assert_called_once_with(
            32, 1536, 1536, 16, 8, 16, 1024, True, ranks_per_node=4, **expected
        )
        assert buf._training_options == options
    finally:
        buf.destroy()


def test_non_finite_route_weights_and_bad_capacity_fail_before_launch(backend):
    backend.buffer.topk_weights.data[2, 0] = np.nan
    with pytest.raises(ValueError, match="token=2.*finite"):
        backend.buffer.validate_inputs(17)
    with pytest.raises(ValueError, match="prepare.*BS"):
        backend.buffer.prepare(18)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_plan_allocation_failure_is_collective_and_retryable(backend):
    plan_type = backend.ext.Plan

    def fail(*args):
        raise RuntimeError("workspace allocation failed")

    backend.ext.Plan = fail
    with pytest.raises(ValueError, match="rank=0: workspace allocation failed"):
        backend.buffer.prepare(17)
    assert backend.buffer._plan is None and backend.buffer._plan_bs is None
    backend.ext.Plan = plan_type
    backend.buffer.prepare(17)
    assert backend.buffer._plan_bs == 17


@pytest.mark.parametrize("need_grad,capacity", [(False, None), (False, 80), (True, 80), (True, None)])
def test_bf16_receive_capacity(backend, need_grad, capacity):
    args = (backend.buffer.group, 8, 17, 3, 1024, 256)
    backend.ext.bf16_enabled = True
    backend.ext._inference_max_recv_tokens = Mock(return_value=102)
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = {} if capacity is None else {"max_recv_tokens": capacity}
    if need_grad and capacity is None:
        with pytest.raises(ValueError, match="max_recv_tokens"):
            api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=True, **options)
        backend.ext._inference_max_recv_tokens.assert_not_called()
        backend.ext.bf16_buffer_size.assert_not_called()
        return

    buf = api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=need_grad, **options)
    try:
        if capacity is None:
            backend.ext._inference_max_recv_tokens.assert_called_once_with(17, 2, 3, 4)
            assert buf.max_recv_tokens == 102
        else:
            backend.ext._inference_max_recv_tokens.assert_not_called()
            assert buf.max_recv_tokens == capacity
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 3, 2, 4, buf.max_recv_tokens, need_grad)
    finally:
        buf.destroy()


@pytest.mark.parametrize("tokens", [16384, 16385, 49152, 65536])
def test_bf16_large_source_capacity_reaches_native(backend, tokens):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    buf = api.SymmBuffer(
        backend.buffer.group,
        4,
        tokens,
        2,
        1024,
        256,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=4 * tokens,
    )
    try:
        assert buf.num_max_tokens_per_rank == tokens
        backend.ext.bf16_buffer_size.assert_called_once_with(tokens, 1024, 256, 2, 2, 2, 4 * tokens, True)
    finally:
        buf.destroy()


@pytest.mark.parametrize("tokens", [0, 65537])
def test_bf16_invalid_source_capacity_fails_before_native(backend, tokens):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    with pytest.raises(ValueError, match=r"num_max_tokens_per_rank.*\[1, 65536\]"):
        api.SymmBuffer(
            backend.buffer.group,
            4,
            tokens,
            2,
            1024,
            256,
            mma_type="bf16xbf16",
            need_grad=True,
            max_recv_tokens=128,
        )
    backend.ext.bf16_buffer_size.assert_not_called()
