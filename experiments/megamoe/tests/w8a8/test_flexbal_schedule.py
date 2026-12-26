"""Exercise the actual FlexBal dY / X schedules on a host C++17 compiler."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "csrc"
FLEX = CSRC / "w8a8" / "flexbal"


def _run_device_fixture(tmp_path, fixture, *, product=False):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")
    command = [compiler] if compiler else [zig, "c++"]
    # Mirror the FlexBal target and its quoted includes without a device build.
    common = Path("kernels/mega_moe/common")
    shutil.copytree(FLEX / common, tmp_path / common)
    for name in ("mega_moe_transport.hpp", "mega_moe_flexbal_training.hpp", "mega_moe_balance_layout.hpp"):
        shutil.copyfile(CSRC / common / name, tmp_path / common / name)
    command.append("-DDEEPEP_MEGAMOE_W8A8_FLEXBAL=1")
    command.extend(["-iquote", str(HERE.parents[3]), "-I" + str(tmp_path), "-I" + str(FLEX)])
    if product:
        command.append("-DDEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY=1")
    # Zig c++ -O2 sets NDEBUG. Host fixtures require assertions.
    command.extend(["-std=c++17", "-O2", "-UNDEBUG", str(HERE / f"{fixture}_test.cpp"), "-o", str(exe)])
    subprocess.run(command, check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=45)


def test_backward_dy_pipe(tmp_path):
    _run_device_fixture(tmp_path, "dy_pipe")


@pytest.mark.parametrize("product", [False, True])
def test_replica_dy_dispatch(tmp_path, product):
    """Run the actual W2/dY scheduler with host event and publication checks."""
    stage = FLEX / "kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    start = source.index("__aicore__ inline uint32_t FusedTrain::DispatchTiles(")
    end = source.index("\n}", start) + 2
    (tmp_path / "dispatch_tiles.inc").write_text(source[start:end], encoding="utf-8")
    start = source.rindex("const uint32_t home =", 0, source.index("const bool interleaveW2 ="))
    # Bound both slices by W2/dY operations, independent of surrounding replay and AIV0 work.
    plan = "PrepareWavePlans();"
    end = source.index(plan, start) + len(plan)
    dispatch = source.index("if (interleaveW2) {", end)
    last_call = source.index("DispatchTiles(0U, a.experts, 0U);", dispatch)
    finish = source.index("}", last_call) + 1
    (tmp_path / "dispatch_passes.inc").write_text(source[start:end] + "\n" + source[dispatch:finish], encoding="utf-8")
    _run_device_fixture(tmp_path, "replica_dy", product=product)
