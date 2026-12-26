"""Read the selected W8A8 source for checks that inspect individual lines."""

from pathlib import Path
import re


W8A8 = Path(__file__).resolve().parents[2] / "csrc/w8a8"
_ABI = "DEEPEP_MEGAMOE_W8A8_FLEXBAL"


def read_source(path, *, variant=None):
    """Follow the variant-first include order. Leave all other feature guards intact."""
    if variant is None and path.is_relative_to(W8A8):
        layer, *name = path.relative_to(W8A8).parts
        if layer in ("native", "flexbal"):
            variant = layer
            if not path.is_file():
                path = W8A8.joinpath("common", *name)
    text = path.read_text(encoding="utf-8")
    if variant is None or _ABI not in text:
        return text
    assert variant in ("native", "flexbal")
    result = []
    active = True
    stack = []
    for line in text.splitlines(keepends=True):
        directive = re.match(r"^\s*#\s*(if|ifdef|ifndef|else|elif|endif)\b(.*)", line)
        if directive:
            kind, condition = directive.groups()
            if kind.startswith("if"):
                select = condition.strip() == _ABI
                stack.append((active, select))
                if select:
                    assert kind in ("ifdef", "ifndef"), line
                    active = active and ((variant == "flexbal") == (kind == "ifdef"))
                    continue
            elif kind == "endif":
                active, selected = stack.pop()
                if selected:
                    continue
            elif stack[-1][1]:
                assert kind == "else", line
                active = stack[-1][0] and not active
                continue
        if active:
            result.append(line)
    assert not stack, path
    return "".join(result)
