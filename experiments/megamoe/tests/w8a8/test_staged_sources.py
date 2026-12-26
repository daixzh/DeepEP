"""Guard the production W8A8 include trees and ABI-specific header selection."""

from pathlib import Path
import re

import pytest

from experiments.megamoe.tests.w8a8._sources import read_source


CSRC = Path(__file__).resolve().parents[2] / "csrc"


@pytest.mark.parametrize("variant", ["native", "flexbal"])
def test_w8a8_include_trees(w8a8_includes, variant):
    roots = w8a8_includes[variant]
    layers = (CSRC / "w8a8" / variant, CSRC / "w8a8/common", CSRC)
    assert [d for d in roots if d in layers] == list(layers)
    for root in roots:
        if CSRC / "w8a8" in root.parents:
            assert any(root == layer or layer in root.parents for layer in layers[:2])
    for header, expected in (
        ("context_upload.hpp", CSRC),
        ("kernels/mega_moe/mega_moe_wave_a8w8.hpp", layers[0]),
        ("kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp", layers[0]),
        ("kernels/mega_moe/stage/mega_moe_token_dispatch.hpp", layers[1]),
        ("kernels/mega_moe/stage/mega_moe_w8a8_dispatch_backward.hpp", layers[1]),
        ("kernels/mega_moe/common/mega_moe_balance_layout.hpp", CSRC),
        ("kernels/mega_moe/common/mega_moe_workspace.hpp", layers[1]),
        ("kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp", layers[1]),
        ("kernels/common/mega_moe_peer_rows.hpp", layers[1]),
    ):
        assert next(d / header for d in roots if (d / header).is_file()) == expected / header


def test_single_source_planner():
    for name in (
        "balance.cpp", "balance.hpp", "kernels/mega_moe/mega_moe_balance.cpp",
        "kernels/mega_moe/moonep_rank.cpp", "kernels/mega_moe/common/mega_moe_balance_layout.hpp",
        "kernels/mega_moe/common/moonep_placement_v4.hpp", "kernels/mega_moe/common/moonep_rank_layout.hpp",
    ):
        assert (CSRC / name).is_file()
        assert not (CSRC / "w8a8/flexbal" / name).exists()


@pytest.mark.parametrize("variant", ["native", "flexbal"])
def test_no_cross_abi_shadowing(w8a8_includes, variant):
    # Walk local includes from the actual translation units. A quoted include
    # can silently choose a same-directory BF16 header before the first -I.
    roots = w8a8_includes[variant]
    layers = (CSRC / "w8a8" / variant, CSRC / "w8a8/common", CSRC)
    pending = list(layers[0].rglob("*.cpp"))
    if variant == "flexbal":
        pending.extend(CSRC / path for path in (
            "balance.cpp", "kernels/mega_moe/mega_moe_balance.cpp", "kernels/mega_moe/moonep_rank.cpp",
        ))
    visited = set()
    while pending:
        source = pending.pop()
        if source in visited:
            continue
        visited.add(source)
        text = read_source(source, variant=variant)
        for delimiter, name in re.findall(r'^\s*#\s*include\s*(["<])([^">]+)', text, re.M):
            paths = [source.parent, *roots] if delimiter == '"' else roots
            match = next(((d / name).resolve() for d in paths if (d / name).is_file()), None)
            if match is None or CSRC not in match.parents:
                continue
            layer = next(d for d in layers if d in match.parents)
            relative = match.relative_to(layer)
            expected = next(d / relative for d in layers if (d / relative).is_file())
            assert match == expected, f"{source.name} includes {name}, expected {expected}"
            pending.append(match)
    assert layers[0] / "kernels/mega_moe/mega_moe_wave_a8w8.hpp" in visited
    assert layers[1] / "kernels/mega_moe/common/mega_moe_workspace.hpp" in visited
