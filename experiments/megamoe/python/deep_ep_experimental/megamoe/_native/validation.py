# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Native storage checks and the original validation import surface."""

from deep_ep._store import StoreGroup
from ..validation import (
    _collective_check,
    _storage_range,
    check_routing,
    resolve_weight_grad_dtype,
    training_clamp,
    validate_weight_grad_out,
)


def collective_check(group, stage, error, signature=None):
    return _collective_check(group, stage, error, signature, StoreGroup)


def validate_output_storage(inputs, y, stats, *, collect_ranges):
    """Check whole-storage identity and retain byte ranges only for explicit dW outputs."""
    tensors = (*inputs, y) if stats is None else (*inputs, y, stats)
    if collect_ranges:
        ranges = [_storage_range(t) for t in tensors]
        bases = [start for start, _ in ranges]
    else:
        ranges = []
        bases = [t.untyped_storage().data_ptr() for t in tensors]

    # Only outputs need distinct storage. Inputs may be views of the same slab.
    if stats is not None:
        counts = bases.pop()
        if counts in bases:
            raise ValueError("Cumulative stats must not alias inputs or output")
    output = bases.pop()
    if output in bases:
        raise ValueError("y must not overlap input storage")
    return ranges
