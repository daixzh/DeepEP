"""Host-only contracts for the common buffer code and the two W8A8 extensions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, validation
from deep_ep_experimental.megamoe._flexbal import api as flex
from deep_ep_experimental.megamoe._native import api as native, validation as native_validation


@pytest.mark.parametrize("module", [native, flex])
def test_w8a8_private_hooks_are_per_extension(backend, monkeypatch, module):
    other = native if module is flex else flex
    other_call = Mock(side_effect=AssertionError("wrong extension"))
    launch = Mock()
    monkeypatch.setattr(module, "_run", launch)
    monkeypatch.setattr(other, "_run", other_call)
    args = tuple(object() for _ in range(6))
    assert module.mega_moe(*args) is launch.return_value
    assert launch.call_args.args == args
    other_call.assert_not_called()


@pytest.mark.parametrize("module", [native, flex])
def test_plan_cache_and_captured_workspace_ownership(backend, monkeypatch, module):
    for name in ("npu_api", "require_native", "_MegaRuntime"):
        monkeypatch.setattr(module, name, getattr(api, name))
    ext = backend.ext
    plan = Mock(side_effect=lambda *args: SimpleNamespace(
        workspace_tensor=object(), disable_compute_replay=Mock(), compute_replay_enabled=False))
    ext.Plan = plan
    monkeypatch.setattr(module, "_extension", lambda: ext)
    owner = module.SymmBuffer(backend.buffer.group, 4, 17, 2, 1024, 256, 1, "fp8xfp8")
    try:
        owner.prepare(17)
        first = owner._plan
        owner._prepare(17, capturing=True)
        assert plan.call_count == 1 and owner._graph_plans[17] is first
        owner.prepare(13)
        assert plan.call_args.args[-1] is None
        first.disable_compute_replay.assert_called_once()
        second = owner._plan
        owner.prepare(11)
        assert plan.call_args.args[-1] is second.workspace_tensor
        owner.prepare(17)
        assert plan.call_count == 3 and owner._plan is first
        first.compute_replay_enabled = True
        with pytest.raises(RuntimeError, match="graph capture"):
            owner._prepare(17, capturing=True)
    finally:
        owner.destroy()
    assert not owner._graph_plans and owner._plan is None


@pytest.mark.parametrize("module", [native, flex])
def test_unbalanced_configuration_collective_keeps_its_abi(backend, monkeypatch, module):
    class Checked(Exception):
        pass

    def check(group, stage, error, signature):
        assert stage == "configuration" and error is None
        expected = (4, 17, 2, 1024, 256, 0, "fp8xfp8", "swiglu", 2, 120, True, "bf16", None,
                    False, True, "bf16", False, "mxfp8", 0, False, False)
        if module is flex:
            expected += (False,)
        assert signature == expected
        raise Checked()

    monkeypatch.setattr(module, "_extension", lambda: backend.ext)
    monkeypatch.setattr(module, "collective_check", check)
    with pytest.raises(Checked):
        module.SymmBuffer(backend.buffer.group, 4, 17, 2, 1024, 256, 0, "fp8xfp8",
                          need_grad=True, ranks_per_node=2)


def test_storage_validation_keeps_error_priority():
    # Native validates cumulative stats first. FlexBal rejects an output
    # with existing history before looking at the stats buffer.
    t = SimpleNamespace(requires_grad=True, untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 32))
    with pytest.raises(ValueError, match="Cumulative stats"):
        native_validation.validate_output_storage((t,), t, t, collect_ranges=False)
    with pytest.raises(ValueError, match="autograd history"):
        validation.validate_flexbal_outputs((t,), t, t, collect_ranges=False)
