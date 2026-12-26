"""Guard the host contracts shared across three independently compiled device ABIs."""

from pathlib import Path


CSRC = Path(__file__).resolve().parents[2] / "csrc"


def source(path):
    return "".join((CSRC / path).read_text(encoding="utf-8").split())


def test_shared_launch_headers_resolve_by_abi(w8a8_includes):
    for variant in ("native", "flexbal"):
        includes = w8a8_includes[variant]
        for parent, header in (
            (CSRC, "shared_bf16_launch.hpp"),
            (CSRC / "w8a8/common", "shared_bf16_mx.hpp"),
            (CSRC / "w8a8" / variant, "shared_bf16.hpp"),
        ):
            assert next(d / header for d in includes if (d / header).is_file()) == parent / header


def test_shared_input_layout_and_stream_ownership():
    layout = source("shared_bf16_launch.hpp")
    assert "h=separate?x.size(1):like.size(1)" in layout
    assert "m*f<=UINT32_MAX/2&&h*f<=UINT32_MAX/2&&m*h<=UINT32_MAX" in layout
    assert "tensor.scalar_type()==dtype&&tensor.sizes()==shape" in layout
    assert "record(tensor);returnreinterpret_cast<uint64_t>(tensor.data_ptr())" in layout
    bf16 = source("shared_bf16.hpp")
    mx = source("w8a8/common/shared_bf16_mx.hpp")
    assert "args.megatron=shared::SetLayout(args,tensors,like,limit,recompute,separate,true)" in bf16
    assert "NPUCachingAllocator::recordStream(tensor.storage().data_ptr(),c10_npu::getCurrentNPUStream())" in bf16
    assert "transpose=SetLayout(args,tensors,like,limit,recompute,separate,mx)" in mx
    assert "inputs.RecordIfForeign(tensor)" in mx
    assert "tensors[0].is_same(tensors[base])" in mx


def test_shared_backward_uses_variant_specific_flags_and_scratch():
    native = source("w8a8/native/shared_bf16.hpp")
    flex = source("w8a8/flexbal/shared_bf16.hpp")
    assert "kNative=true;" in native and "kNative=false;" in flex
    assert "(args.quantizeBackwardTokens?3:2)*groups" in native
    assert "MegaMoeImpl::SharedBackwardWaveCounters(args)" in flex
    mx = source("w8a8/common/shared_bf16_mx.hpp")
    assert "Policy::BackwardCounters(args,mx)" in mx
    assert "if(!Policy::kNative||!mx){args.dxUp=" in mx
    assert "useArena=!Policy::kNative&&useRoutedQuantizedX&&blocks>0" in mx
    assert "Policy::kNative?useRoutedQuantizedDy:!separate&&replaySource!=0" in mx
    assert "args.waitSharedFeatures=quantizeBackwardTokens&&(!useRoutedQuantizedDy||recompute||m%256||h%256)" in mx
