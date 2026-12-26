"""Verify the W8A8 include trees without requiring the device toolchain."""

from pathlib import Path


def test_w8a8_include_trees(staged_sources):
    root = Path(__file__).resolve().parents[2]
    src = root / "csrc"
    core = root.parents[1] / "csrc"
    for variant in ("native", "flexbal"):
        tree = staged_sources / variant
        kernels = tree / "kernels/mega_moe"
        assert (kernels / "moonep_rank.cpp").exists() == (variant == "flexbal")
        assert (kernels / "common/moonep_rank_barrier.hpp").exists() == (variant == "flexbal")
        for layer in ("common", variant):
            base = src / "w8a8" / layer
            for path in base.rglob("*"):
                if path.suffix in (".h", ".hpp", ".cpp"):
                    assert (tree / path.relative_to(base)).read_bytes() == path.read_bytes()
        for base, relative in (
            (core, "kernels/common/mega_moe_wave_math.hpp"),
            (src, "kernels/mega_moe/stage/mega_moe_send_mask.hpp"),
        ):
            assert (tree / relative).read_bytes() == (base / relative).read_bytes()


def test_single_source_planner(staged):
    src = Path(__file__).resolve().parents[2] / "csrc"
    for name in (
        "balance.cpp", "balance.hpp", "kernels/mega_moe/mega_moe_balance.cpp",
        "kernels/mega_moe/moonep_rank.cpp", "kernels/mega_moe/common/mega_moe_balance_layout.hpp",
        "kernels/mega_moe/common/moonep_placement_v4.hpp", "kernels/mega_moe/common/moonep_rank_layout.hpp",
    ):
        assert (staged / name).read_bytes() == (src / name).read_bytes()
