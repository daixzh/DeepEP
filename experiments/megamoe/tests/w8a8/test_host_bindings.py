"""Check the positional protocol of both W8A8 extensions without importing CANN."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


W8A8 = Path(__file__).resolve().parents[2] / "csrc/w8a8"


def _arguments(code, method):
    block = code.split(f'.def("{method}",', 1)[1].split(".def", 1)[0].split(";", 1)[0]
    return re.findall(r'py::arg\("(\w+)"\)', block)


@pytest.mark.parametrize("variant,inference", [("native", False), ("flexbal", False), ("flexbal", True)])
def test_extension_protocol(variant, inference):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("A C++ preprocessor is required to check the selected pybind API")
    flags = [f"-DDEEPEP_MEGAMOE_BUILD_INFERENCE={int(inference)}"]
    flexbal = variant == "flexbal"
    if flexbal:
        flags.append("-DDEEPEP_MEGAMOE_W8A8_FLEXBAL=1")
    entry = (W8A8 / variant / "bindings.cpp").read_text(encoding="utf-8")
    assert f"deepep::megamoe_{variant}::RegisterW8A8Plans(module)" in entry
    header = (W8A8 / "common/w8a8_bindings.hpp").read_text(encoding="utf-8")
    # Only the registration body is needed. Omit the SDK and PyTorch headers.
    body = re.sub(r"^#(?:pragma once|include .*?)$", "", header, flags=re.MULTILINE)
    code = subprocess.run(
        [compiler, "-E", "-P", "-x", "c++", *flags, "-"],
        input=body, text=True, stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout
    assert 'module.attr("api_protocol") = 16' in code
    assert code.count('module.def("buffer_size",') == int(inference)
    assert ('.def_readonly("offsets",' in code) == flexbal
    assert ('.def("forward",' in code) == inference
    if inference:
        assert _arguments(code, "forward")[-4:] == ["shared_mx", "udma_stages", "shared_x", "shared_out"]
    forward = ("x ids p w1 w2 s1 s2 out limit save_gate_up save_dispatched_x capture_timer fp32_topk "
               "inputs shared dispatch_bf16 udma_stages")
    backward = ("dy packed_p dispatch scales maps offsets compressed weight_pairs limit capture_timer inputs "
                "shared recompute_shared source_replay token_pair dispatch_bf16 udma_stages "
                "transpose_weight_grad fp32_weight_grad weight_grad_out")
    if flexbal:
        forward += " replica home planner planner_inputs proportional fixed_owner"
        backward += (" balance_map balance_offset balance_epoch replica home_weights flexbal_fast_path "
                     "route_weights_from_maps")
    assert _arguments(code, "training_forward") == forward.split()
    assert _arguments(code, "backward") == (backward + " token_pitch_rows").split()
    assert code.count('py::arg("udma_stages") = MegaMoeTransport::kW8A8Default') == 2
    assert 'py::arg("fp32_weight_grad") = true' in code
    assert 'py::arg("token_pitch_rows") = 0' in code
