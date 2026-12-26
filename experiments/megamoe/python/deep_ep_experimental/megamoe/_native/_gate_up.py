"""Resolve the selected W8A8 quantizer when the framework supplies Gate/Up."""

from .. import _gate_up
from .._gate_up import callback_gate_up, call_shared_forward, shared_buffer


def start_shared_forward(provider, x, w1, w2, save, limit):
    return _gate_up.start_shared_forward(call_shared_forward, provider, x, w1, w2, save, limit)


def finish_shared_forward(finish, out, width, mode, limit):
    return _gate_up.finish_shared_forward(pack_external, finish, out, width, mode, limit)


def pack_external(raw, limit):
    from ._w8a8 import _quantize

    return _gate_up.pack_external(_quantize, raw, limit)
