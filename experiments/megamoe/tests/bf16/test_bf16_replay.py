"""CPU coverage for BF16 training options, saved inputs and replica ownership."""

from importlib import import_module
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

autograd = import_module("deep_ep_experimental.megamoe._balanced_autograd")
balancing = import_module("deep_ep_experimental.megamoe.balancing")


def capture_options(monkeypatch, *, world=8, homes=8, width=4, schedule=0, shared_pipeline=True, **kwargs):
    """Use the public constructor, stopping just before device allocation."""
    captured = {}
    native = SimpleNamespace(
        bf16_forward_schedule=schedule,
        bf16_shared_pipeline=shared_pipeline,
        balance_protocol=4,
        max_balance_ep_ranks=128,
        bf16_balance_buffer_size=lambda *a: 0,
        rank_planner_window_bytes=0,
        rank_window_size=lambda *a: 0,
    )

    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)
        if stage == "balanced configuration":
            captured["signature"] = signature

    class Stop(Exception):
        pass

    def allocate(*args, **config):
        captured.update(config)
        raise Stop

    monkeypatch.setattr(balancing, "collective_check", check)
    monkeypatch.setattr(balancing.api, "_extension", lambda: native)
    monkeypatch.setattr(balancing.api, "SymmBuffer", allocate)
    group = balancing.StoreGroup(None, 0, world, prefix="options", bf16=True)
    settings = dict(
        num_experts=world * homes,
        num_max_tokens_per_rank=8192,
        num_topk=16,
        hidden=1536,
        intermediate_hidden=1536,
        replica_slots=homes,
        max_recv_tokens=151552,
        planner="moonep_rank_proportional",
        ranks_per_node=width,
        gmm1_save_type="none",
    )
    settings.update(kwargs)
    with pytest.raises(Stop):
        balancing.BalancedBF16Buffer(group, **settings)
    return captured


@pytest.mark.parametrize(
    "world,homes,width", [(8, 8, 8), (8, 32, 8), (16, 32, 8), (32, 16, 4), (64, 8, 8), (128, 4, 8), (128, 8, 0)]
)
def test_replay_without_relay(monkeypatch, world, homes, width):
    config = capture_options(monkeypatch, world=world, homes=homes, width=width, source_replay=True)
    assert config["_training_options"] == (True, False, False)
    assert not config["save_dispatched_x"]


def test_training_options_are_independent(monkeypatch):
    import itertools

    signatures = set()
    for flags in itertools.product((False, True), repeat=3):
        options = balancing.api._TrainingOptions(*flags)
        config = capture_options(monkeypatch, **options._asdict())
        assert config["_training_options"] == options
        assert config["save_dispatched_x"] == (not options.source_replay)
        assert config["udma_stages"] == (31 if any(flags) else None)
        signatures.add(config["signature"])
    assert len(signatures) == 8


@pytest.mark.parametrize("flag", ["source_replay", "expert_backward_pipeline", "x_relay"])
def test_schedule_one_rejects_training_options(monkeypatch, flag):
    with pytest.raises(ValueError, match="interleaved BF16 wheel"):
        capture_options(monkeypatch, schedule=1, **{flag: True})


def test_rank_planner_options_coexist_with_replay(monkeypatch):
    flags = dict(source_replay=True, expert_backward_pipeline=True, x_relay=True)
    default = capture_options(monkeypatch, **flags)
    v4 = capture_options(monkeypatch, planner_mode="device_v4", **flags)
    local = capture_options(monkeypatch, locality_quota=True, **flags)
    assert len({cfg["signature"] for cfg in (default, v4, local)}) == 3
    for cfg in (default, v4, local):
        assert cfg["_training_options"] == (True, True, True)
        assert cfg["udma_stages"] == 31 and not cfg["save_dispatched_x"]


def test_default_and_shared_replay_compatibility(monkeypatch):
    assert capture_options(monkeypatch, schedule=1)["save_dispatched_x"]
    shared = dict(fuse_shared_and_redispatch=True, schedule=1, gmm1_save_type="bf16")
    assert not capture_options(monkeypatch, **shared)["save_dispatched_x"]
    assert not any(capture_options(monkeypatch, **shared, redispatch_x=True)["_training_options"])
    assert capture_options(monkeypatch, **shared, redispatch_x=False)["save_dispatched_x"]


@pytest.mark.parametrize(
    "invalid",
    [
        dict(world=8, homes=64),
        dict(world=128, homes=16),
        dict(planner_mode="unknown"),
        dict(locality_quota=1),
        dict(planner="tile"),
        dict(need_grad=False),
        dict(fuse_shared_and_redispatch=True),
        dict(redispatch_x="off"),
        dict(udma_stages=0),
        dict(gmm1_save_type="bf16"),
        dict(gradient_return="staged"),
        dict(replica_weight_udma=True),
        dict(expert_backward_pipeline=1),
        dict(x_relay="off"),
        dict(source_replay="off"),
        dict(x_relay=True, width=0),
        dict(x_relay=True, width=8),
        dict(x_relay=True, width=3),
        dict(expert_backward_pipeline=True, fuse_shared_and_redispatch=True),
    ],
)
def test_incompatible_options_rejected_before_allocation(monkeypatch, invalid):
    with pytest.raises(ValueError):
        capture_options(monkeypatch, **{"source_replay": True, **invalid})


@pytest.mark.parametrize("bits", range(8))
def test_source_snapshot_and_replica_lifetime(monkeypatch, bits):
    """Exercise actual autograd with a small CPU double for the device calls."""
    import threading

    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    replay, pipeline, relay = bool(bits & 1), bool(bits & 2), bool(bits & 4)
    options = balancing.api._TrainingOptions(replay, pipeline, relay)
    runtime = SimpleNamespace(ensure_alive=lambda: None, use_bf16_caller_stream=lambda: None)
    buffer = SimpleNamespace(
        _runtime=runtime, _lock=threading.Lock(), _device=torch.device("cpu"), save_dispatched_x=not replay
    )
    x = torch.full((2, 4), 5, dtype=torch.bfloat16, requires_grad=True)
    p = torch.ones((2, 1), requires_grad=True)
    w1, w2 = (torch.full((1, 4, 4), val, dtype=x.dtype, requires_grad=True) for val in (2, 3))
    scratch = tuple(torch.empty((1 if replay else 2, 4, 4), dtype=x.dtype) for _ in range(2))
    restored = []

    def restore(a, b, mapping, u, v):
        restored.append(True)
        u.copy_(a)
        v.copy_(b)

    owner = SimpleNamespace(
        _buffer=buffer,
        _sequence=1,
        _get_shared_execution_weights=lambda a, b, compact: scratch,
        _balance=SimpleNamespace(
            base_offset=16,
            restore_replica_weights=restore,
            rank_control=lambda *args: torch.tensor(0),
            aic_workers=32,
            publish_weights=lambda *a: None,
            make_forward_descriptor=lambda *a: torch.ones(1),
        ),
        hidden=4,
        home_experts=1,
        replica_slots=1,
        physical_slots=2,
        planner="moonep_rank_proportional",
        in_kernel_backward_restore=True,
    )
    ids = torch.zeros((2, 1), dtype=torch.int32)
    mapping = torch.tensor([[0, 1]], dtype=torch.int32)

    def forward(out, src, ids, p, u, v, cap, limit, mode, timer, save_x, desc, shared, **kwargs):
        assert save_x != replay and (desc is None) == replay and not shared
        assert kwargs.get("compact_replica_weights", False) == replay
        assert torch.equal(u[:1], w1) and torch.equal(v[:1], w2)
        return SimpleNamespace(
            y=out.copy_(src),
            counts=ids,
            saved_state=torch.empty(0),
            dispatch_output=src.detach().clone() + 1 if save_x else None,
        )

    def backward(dy, p, u, v, counts, saved, dispatch, *args, **kwargs):
        # Tile reduction returns home gradients even when execution uses all physical slots.
        assert args[-3] is mapping and args[-1] == owner.home_experts
        assert kwargs.get("source_replay", False) == replay
        assert kwargs.get("restore_replicas_in_kernel", False) == (not replay and not pipeline)
        assert torch.all(dispatch == (5 if replay else 6))
        assert torch.equal(u[:1], w1) and torch.equal(v[:1], w2)
        return SimpleNamespace(
            dx=dy.clone(), dtopk_weights=torch.ones_like(p), dw1=torch.ones_like(w1), dw2=torch.ones_like(w2)
        )

    def run():
        execution = autograd.prepare_execution(
            owner, True, mapping, w1, w2, direct_home=replay, preload_replicas=replay
        )
        assert execution[0] is scratch[0] and execution[1] is scratch[1]
        call = balancing._BalancedCall(8, 0.0, "none", True, execution, direct_home=replay, training=options)
        native = SimpleNamespace(forward=forward, backward=backward)
        return autograd.BalancedBF16Function.apply(owner, native, call, ids, mapping, x, p, w1, w2, torch.empty_like(x))

    from replay_checks import check_training

    owner.source_replay, owner.expert_backward_pipeline, owner.x_relay = options
    y = run()
    check_training(y, owner)
    with torch.no_grad():
        x.zero_()
        for t in scratch:
            t.zero_()
    loss = y.float().sum()
    loss.backward(retain_graph=True)
    loss.backward()
    assert len(restored) == (3 if replay else 2 if pipeline else 0)
    for tensor in (x, p, w1, w2):
        assert torch.all(tensor.grad == 2)


@pytest.mark.parametrize("world", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("compact,pipeline", [(True, False), (False, True), (True, True)])
def test_shared_options_are_collective(monkeypatch, world, compact, pipeline):
    settings = dict(fuse_shared_and_redispatch=True, expert_backward_pipeline=pipeline, world=world)
    config = capture_options(monkeypatch, compact_replica_weights=compact, **settings)
    assert not config["save_dispatched_x"]
    assert config["udma_stages"] == 31
    assert config["_training_options"] == balancing.api._TrainingOptions(False, pipeline, False)
    if compact:
        assert config["signature"] != capture_options(monkeypatch, **settings)["signature"]
    if pipeline:
        a = capture_options(monkeypatch, expert_backward_stages=["swiglu", "dw"], **settings)
        b = capture_options(monkeypatch, expert_backward_stages=["dx"], **settings)
        assert a["signature"] != b["signature"]


@pytest.mark.parametrize(
    "invalid",
    [
        dict(shared_pipeline=False),
        dict(schedule=1),
        dict(redispatch_x=False),
        dict(async_dispatch=True),
        dict(source_replay=True),
        dict(x_relay=True),
        dict(replica_weight_udma=True),
        dict(udma_stages=1),
        dict(gmm1_save_type="bf16"),
        dict(gradient_return="staged"),
        dict(expert_backward_stages=["dw", "dw"]),
        dict(expert_backward_stages=[]),
        dict(expert_backward_stages="dx"),
        dict(expert_backward_stages=["invalid"]),
        dict(expert_backward_stages=["dx"], expert_backward_pipeline=False),
        dict(compact_replica_weights=1),
        dict(compact_replica_weights=True, fuse_shared_and_redispatch=False),
    ],
)
def test_shared_pipeline_contract(monkeypatch, invalid):
    settings = dict(fuse_shared_and_redispatch=True, expert_backward_pipeline=True)
    with pytest.raises(ValueError):
        capture_options(monkeypatch, **{**settings, **invalid})


@pytest.mark.parametrize("replicas", [False, True])
@pytest.mark.parametrize("compact,mask", [(c, m) for c in (False, True) for m in range(int(not c), 8)])
def test_shared_replay_order_and_gradients(monkeypatch, compact, replicas, mask):
    """Use the public forward and real autograd with CPU stand-ins for the planner and kernels."""
    import threading
    from deep_ep_experimental.megamoe import _bf16

    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    owner = object.__new__(balancing.BalancedBF16Buffer)
    owner.hidden = owner.intermediate_hidden = 64
    owner.fuse_shared_and_redispatch = owner.redispatch_x = owner.need_grad = True
    owner.gmm1_save_type = "none"
    owner.gradient_return = "tile"
    owner.planner = "moonep_rank_proportional"
    monkeypatch.setattr(balancing.api, "_extension", lambda: SimpleNamespace(bf16_forward_schedule=0))
    owner._sequence = 0
    owner.home_experts = owner.replica_slots = 1
    owner.physical_slots = 2
    owner.max_recv_tokens = 16
    owner.dispatch_rebuilder = None
    owner.in_kernel_backward_restore = False
    owner.compact_replica_weights = compact
    stages = [name for i, name in enumerate(("swiglu", "dw", "dx")) if mask & (1 << i)]
    owner._expert_backward_mask = balancing._expert_mask(bool(mask), stages or None)
    owner._validate_inputs = lambda *a, **kw: None
    owner._buffer = SimpleNamespace(
        _runtime=SimpleNamespace(ensure_alive=lambda: None, use_bf16_caller_stream=lambda: None),
        _lock=threading.Lock(),
        _device=torch.device("cpu"),
        save_dispatched_x=False,
        _training_options=balancing.api._TrainingOptions(False, bool(mask), False),
    )
    owner.topk_idx = torch.zeros((2, 1), dtype=torch.int32)
    events = []

    def plan(bs, outputs, signature, weights):
        events.append("admit")
        outputs[1][0, 1] = 1 if replicas else -1
        return SimpleNamespace(is_identity=not replicas)

    def restore(a, b, mapping, u, v):
        assert replicas and mapping[0, 1] == 1
        events.append("restore")
        u.copy_(a)
        v.copy_(b)

    def descriptor(mapping, ready, *, stream_weights):
        assert not compact and stream_weights
        return torch.ones(1)

    owner._rank_plan = plan
    owner._balance = SimpleNamespace(
        base_offset=16,
        aic_workers=32,
        restore_replica_weights=restore,
        rank_outputs=lambda ids: (ids, torch.zeros((1, 2), dtype=torch.int32), None),
        rank_control=lambda *args: torch.tensor(0),
        make_forward_descriptor=descriptor,
        publish_weights=lambda *a: pytest.fail("direct shared weights must not be republished"),
    )

    def forward(out, src, ids, p, u, v, cap, limit, mode, timer, save_x, desc, shared, **kw):
        events.append("forward")
        assert not save_x and (desc is not None) == (replicas and not compact)
        assert len(shared) == 5 and shared[0].shape == (2, 128)
        assert kw["shared_activation_clamp"] == 0 and limit == 10
        # Both online paths read Home directly. Only preloading skips the descriptor.
        assert kw["compact_replica_weights"]
        assert u.size(0) == v.size(0) == owner.replica_slots
        assert all(w.size(0) == owner.home_experts for w in kw["home_weights"])
        assert "planner_status" not in kw
        shared[4].copy_(shared[0])
        return SimpleNamespace(y=out.copy_(src), counts=ids, saved_state=torch.empty(0), dispatch_output=None)

    def backward(dy, p, u, v, counts, saved, dispatch, *args, **kw):
        events.append("backward")
        assert dispatch.shape == dy.shape == (2, 64)
        assert kw["source_replay"] and kw["shared_activation_clamp"] == 0
        assert not kw.get("restore_replicas_in_kernel", False)
        assert kw.get("expert_backward_mask", 7) == (mask or 7)
        assert kw["compact_replica_weights"]
        assert u.size(0) == v.size(0) == owner.replica_slots
        assert len(args) == (7 if replicas else 4)
        a, b = kw["home_weights"]
        assert torch.all(a == dispatch[0, 0]) and torch.all(b == dispatch[0, 0])
        if replicas:
            assert torch.equal(u[-1:], a) and torch.equal(v[-1:], b)
        sx, _, _, _, ds1, ds2, sdy, sdx = kw["shared"]
        assert sx.shape == (2, 128) and sx[0, 0] == dispatch[0, 0] + 2
        ds1.fill_(1)
        ds2.fill_(1)
        sdx.copy_(sdy)
        if replicas:
            grads = kw.get("weight_grad_out", (torch.empty_like(a), torch.empty_like(b)))
        else:
            assert "weight_grad_out" not in kw
            grads = [t.new_empty((2, *t.shape[1:])) for t in (a, b)]
        for grad in grads:
            grad.fill_(1)
            grad[1:].fill_(99)
        return SimpleNamespace(dx=dy.clone(), dtopk_weights=torch.ones_like(p), dw1=grads[0], dw2=grads[1])

    native = SimpleNamespace(forward=forward, backward=backward)
    monkeypatch.setattr(_bf16, "prepare_plan", lambda *a: native)
    runs = []
    for value in (3, 5):

        def operand(*shape, val=value):
            return torch.full(shape, val, dtype=torch.bfloat16, requires_grad=True)

        owner.x = operand(2, 64)
        owner.topk_weights = torch.ones(2, 1, requires_grad=True)
        w1, w2 = operand(1, 128, 64), operand(1, 64, 64)
        sx, sw1, sw2 = operand(2, 128, val=value + 2), operand(1, 128, 128), operand(1, 128, 64)
        destinations = tuple(torch.zeros_like(t) for t in (w1, w2, sw1, sw2)) if value == 5 else None
        out, sout = balancing.balanced_bf16_mega_moe(
            torch.empty_like(owner.x),
            w1,
            w2,
            owner,
            shared_x=sx,
            shared_l1_weights=sw1,
            shared_l2_weights=sw2,
            activation_clamp=10.0,
            shared_activation_clamp=0.0,
            weight_grad_out=destinations,
        )
        assert out.grad_fn.call.training.source_replay is False
        assert out.grad_fn.call.direct_home
        assert out.grad_fn.call.compact_replica_weights is compact
        if compact:
            assert out.grad_fn.call.execution is None
        runs.append((out, sout, (owner.x, owner.topk_weights, sx), (w1, w2, sw1, sw2), destinations))
    for out, sout, inputs, weights, destinations in reversed(runs):
        (out.float().sum() + sout.float().sum()).backward()
        assert all(torch.all(t.grad == 1) for t in inputs)
        if destinations:
            assert all(t.grad is None for t in weights)
            assert all(torch.all(t == 1) and t._version > 0 for t in destinations)
        else:
            assert all(torch.all(t.grad == 1) for t in weights)
    assert (
        events
        == (["admit"] + ["restore"] * int(compact and replicas) + ["forward"]) * 2
        + (["restore"] * int(replicas) + ["backward"]) * 2
    )


def test_replay_runners_require_the_optimized_path(monkeypatch):
    from test_balanced_mega_moe import arguments
    from test_mega_moe import make_buffer, parse_args
    import deep_ep_experimental.megamoe as moe

    monkeypatch.setenv("WORLD_SIZE", "8")
    shape = "--hidden 1536 --ffn 1536 --seq 512 --topk 16".split()
    options = shape + "--home 8 --replica-slots 8 --proportional --save none --expect-schedule 0".split()
    assert not arguments(options).source_replay
    shared = options + ["--fuse-shared-and-redispatch", "--compact-replica-weights"]
    assert arguments(shared).training == {"compact_replica_weights": True}
    selected = arguments(shared + ["--expert-backward-pipeline", "--expert-backward-stages", "swiglu", "dw"])
    assert selected.training["expert_backward_stages"] == ("swiglu", "dw")
    with pytest.raises(SystemExit):
        arguments(shared + ["--x-relay"])
    options.append("--source-replay")
    assert arguments(options).source_replay
    with pytest.raises(SystemExit):
        arguments(options + ["--fuse-shared-and-redispatch"])
    command = [
        "0,1,2,3,4,5,6,7",
        *shape,
        "--expert-per-rank",
        "8",
        "--api",
        "balanced",
        "--source-replay",
        "--expert-backward-pipeline",
        "--save-gmm1-output",
        "none",
    ]
    args = parse_args(command + ["--skip", "performance", "--atk"])
    assert args.atk and parse_args(command + ["--skip", "precision"]).api == "balanced"
    monkeypatch.setattr(moe, "BalancedBF16Buffer", lambda *a, **kw: kw)
    config = make_buffer(None, None, args, 8)
    assert config["save_dispatched_x"] and config["udma_stages"] == 31
    assert config["replica_slots"] == 8 and config["planner"] == "moonep_rank_proportional"
    with pytest.raises(SystemExit):
        parse_args(command + ["--inference"])
    assert config["source_replay"] and config["expert_backward_pipeline"] and not config["x_relay"]
    with pytest.raises(SystemExit):
        parse_args(command + ["--x-relay"])
    with pytest.raises(SystemExit):
        arguments(options + ["--x-relay"])


def test_balanced_replay_rejects_silent_fallback(monkeypatch):
    import deep_ep_experimental.megamoe as moe
    from perf_compare import fused_forward

    monkeypatch.setattr(moe, "balanced_bf16_mega_moe", lambda *a, **kw: None)
    x = torch.zeros((2, 4))
    with pytest.raises(AssertionError, match="did not select"):
        fused_forward(
            SimpleNamespace(),
            x,
            None,
            None,
            None,
            None,
            8,
            save_gmm1_output="none",
            swiglu_limit=0,
            api="balanced",
            collect_counts=False,
        )


def test_logical_counts_include_remote_replicas(monkeypatch):
    from replay_checks import logical_counts

    buffer = SimpleNamespace(
        rank=0,
        world_size=2,
        group=object(),
        home_experts=2,
        physical_slots=4,
        last_counts=torch.tensor([3, 4, 5, 0], dtype=torch.int32),
        last_plan=SimpleNamespace(mapping=torch.tensor([[0, 1, 3, -1], [2, 3, 0, -1]])),
    )

    def reduce(totals, group):
        assert group is buffer.group and totals.tolist() == [3, 4, 0, 5]
        totals.add_(torch.tensor([7, 0, 2, 3]))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert logical_counts(buffer).tolist() == [10, 4]
    buffer.last_counts[3] = 1
    with pytest.raises(AssertionError, match="unmapped"):
        logical_counts(buffer)


def test_feature_settings_keep_legacy_redispatch(monkeypatch):
    import deep_ep_experimental.megamoe as moe
    from test_balanced_mega_moe import arguments, run_path

    monkeypatch.setenv("WORLD_SIZE", "8")
    options = (
        "--seq 512 --hidden 1536 --ffn 1536 --topk 16 --home 8 --replica-slots 8 "
        "--proportional --save none --expect-schedule 0 --ranks-per-node 4"
    ).split()
    group = SimpleNamespace(size=lambda: 8)

    class Stop(Exception):
        pass

    def capture(group, **kw):
        assert kw["planner"] == "moonep_rank_proportional"
        assert kw["save_dispatched_x"] == bool(flags)
        for key in ("source_replay", "expert_backward_pipeline", "x_relay"):
            assert kw.get(key, False) == ("--" + key.replace("_", "-") in flags)
        raise Stop

    monkeypatch.setattr(moe, "BalancedBF16Buffer", capture)
    for flags in ([], ["--source-replay"], ["--expert-backward-pipeline"], ["--x-relay"]):
        with pytest.raises(Stop):
            run_path(torch, group, arguments(options + flags), True, {}, (), None)


@pytest.mark.parametrize("sparse_lanes", [0, 4])
@pytest.mark.parametrize("use_context", [False, True])
def test_native_plan_receives_each_buffers_options(monkeypatch, sparse_lanes, use_context):
    import itertools
    from unittest.mock import Mock

    bf16 = import_module("deep_ep_experimental.megamoe._bf16")
    constructor = Mock()
    constructor.return_value._context = object()
    native = SimpleNamespace(BF16Plan=constructor, megamoe_workspace_address=lambda _: 4096)
    monkeypatch.setattr(balancing.api, "_extension", lambda: native)
    monkeypatch.setattr(bf16, "require_native", lambda _: native)
    context = object() if use_context else None
    stages = balancing.api._encode_udma_stages_with_sparse(31, sparse_lanes)
    assert stages == (0x4000001F if sparse_lanes else 31)
    b = SimpleNamespace(
        hidden=1536,
        intermediate_hidden=1536,
        num_topk=16,
        num_experts=128,
        topk_weights=torch.empty(0),
        x=torch.empty(8, 1536),
        need_grad=True,
        max_recv_tokens=1024,
        ranks_per_node=4,
        group=SimpleNamespace(size=lambda: 8),
        _runtime=SimpleNamespace(native=SimpleNamespace(capacity=1 << 28), rank=0, world_size=8, _bf16_context=context),
        _plan_key=None,
        _udma_stages=31,
        _launch_udma_stages=stages,
        _udma_qps=32,
    )
    for index, flags in enumerate(itertools.product((False, True), repeat=3), 1):
        b._training_options = balancing.api._TrainingOptions(*flags)
        for _ in range(2):
            bf16.prepare_plan(b, 8, 0.0, "none")
        assert constructor.call_count == index
        expected = dict(udma_stages=stages, udma_qps=32, **b._training_options.native_kwargs())
        if context is not None:
            expected["context"] = context
        assert constructor.call_args.kwargs == expected
        if context is None:
            context = constructor.return_value._context
        assert b._runtime._bf16_context is context


@pytest.mark.parametrize("schedule", [0, 1])
@pytest.mark.parametrize("explicit", [False, True])
def test_nonshared_legacy_redispatch_never_enables_source_replay(monkeypatch, schedule, explicit):
    options = capture_options(monkeypatch, schedule=schedule, redispatch_x=explicit)
    assert not any(options["_training_options"])
    assert options["save_dispatched_x"]


def test_legacy_environment_is_diagnostic_only(monkeypatch):
    monkeypatch.setenv("HY4_P0_RELAY", "x")
    with pytest.warns(FutureWarning, match="is ignored"):
        config = capture_options(monkeypatch)
    assert not any(config["_training_options"])
    assert config["save_dispatched_x"]


@pytest.mark.parametrize(
    "h,ffn,topk", [(256, 512, 1), (2048, 2048, 8), (3584, 1792, 8), (4096, 8192, 32), (1536, 1536, 7)]
)
def test_training_with_independent_dimensions_and_topk(monkeypatch, h, ffn, topk):
    from itertools import product

    for values in product((False, True), repeat=3):
        flags = balancing.api._TrainingOptions(*values)
        cfg = capture_options(monkeypatch, hidden=h, intermediate_hidden=ffn, num_topk=topk, **flags._asdict())
        assert cfg["_training_options"] == flags
        assert cfg["save_dispatched_x"] is (not flags.source_replay)
