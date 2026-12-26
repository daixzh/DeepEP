"""Keep framework imports and instrumentation bound to the original training module."""

import sys

from ._flexbal import _w8a8 as _implementation

sys.modules[__name__] = _implementation
