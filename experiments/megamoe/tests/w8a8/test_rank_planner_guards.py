"""Run the rank planner's logical-column and V4 fallback regressions on CPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_rank_planner_uses_logical_columns_and_preserves_failed_v4_starts():
    kernel = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe/moonep_rank.cpp"
    source = kernel.read_text(encoding="utf-8")
    assert "SourceQuotaSlice(logicalExperts, quota_workers, quota_lane)" in source
    # Neither failed seed may overwrite the zero transfer words before the
    # ordinary solve. Keep the joins even when all workers skip the polish.
    starts = source.index("useGreedy = !MegaMoeBalance::InitV4Groups(")
    v4 = source[starts:source.index("if (useGreedy) {", starts)]
    assert v4.count("if (!useGreedy && active && wid == 0)") == 2
    assert "AscendC::SyncAll<true>();" in v4[v4.index("RANK_STAMP(EXPERT_ALLOC);"):]


@pytest.mark.parametrize("w8a8", [False, True], ids=["bf16", "w8a8"])
def test_rank_planner_guards(tmp_path, w8a8):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("C++17 compiler required")
    source = Path(__file__).with_name("rank_planner_guards_test.cpp")
    csrc = source.parents[2] / "csrc"
    flags = ["-DDEEPEP_MEGAMOE_W8A8_FLEXBAL=1"] if w8a8 else []
    exe = tmp_path / ("planner.exe" if os.name == "nt" else "planner")
    cmd = [compiler] if compiler else [zig, "c++"]
    subprocess.run(
        [*cmd, "-std=c++17", "-O2", "-UNDEBUG", *flags, f"-I{csrc}", str(source), "-o", str(exe)],
        check=True, timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=30)
