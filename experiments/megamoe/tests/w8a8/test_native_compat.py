"""CPU guards for numerical and layout parity across the two W8A8 ABIs.

The fast FlexBal wheel uses its ordinary entry for flexbal=False. The
standalone Native wheel has its own schedules and must consume the same
operands. These checks compare just the relevant source-level contracts.
"""

from pathlib import Path
import re
import unittest

if __name__ == "__main__" and not __package__:
    from _sources import read_source
else:
    from experiments.megamoe.tests.w8a8._sources import read_source


CSRC = Path(__file__).resolve().parents[2] / "csrc"
KERNEL = Path("kernels/mega_moe")
NATIVE = CSRC / "w8a8/native"
FLEXBAL = CSRC / "w8a8/flexbal"
SHARED_MX = CSRC / "w8a8/common/shared_bf16_mx.hpp"


def code(path):
    source = re.sub(r"//[^\n]*", "", read_source(path))
    return re.sub(r"\s+", "", source)


def math_ops(path, function):
    """Compare vector arithmetic, excluding memory accesses and scheduling."""
    source = re.sub(r"//[^\n]*", "", read_source(path))
    body = re.search(r"\bvoid\s+" + function + r"\(.*?\n    }", source, re.S)[0]
    return re.findall(r"Reg::((?:Div|Mul|Cast)[^;]*);", re.sub(r"\s+", "", body))


class NativeCompat(unittest.TestCase):
    def test_fused_weight_uses_fp32_activation(self):
        # BF16(H*p) and BF16(BF16(H)*p) can differ by one ULP. Check both
        # the full-vector and tail-vector paths before the final BF16 store.
        header = KERNEL / "epilogue/activation/swiglu_activation.hpp"
        for root in (CSRC, FLEXBAL):
            source = code(root / header)
            for mask in ("fullMask", "tailComputeMask"):
                self.assertIn(
                    f"{mask},params.clampLimit);ifconstexpr(FuseTopkWeight){{"
                    f"AscendC::Reg::Mul(outputFp32Reg,outputFp32Reg,weightReg,{mask});",
                    source,
                )

    def test_backward_weighting_and_recompute(self):
        header = KERNEL / "epilogue/block_epilogue_swiglu_w8a8_backward.hpp"
        for name in ("ComputeForwardAux", "ComputeContiguousGrad", "ComputeSwigluGradImpl", "ComputeSwigluRecompute"):
            with self.subTest(name=name):
                expected = math_ops(FLEXBAL / header, name)
                self.assertTrue(expected)
                self.assertEqual(math_ops(NATIVE / header, name), expected)

    def test_shared_forward_and_recompute_keep_parent_pitch(self):
        host = code(SHARED_MX)
        self.assertIn("args.rowMajorForward=tensors.at(index+1).dim()==3;", host)
        self.assertIn("args.mxW1=forwardWeight(2*f,h);", host)
        self.assertIn("args.mxW2=forwardWeight(h,f);", host)
        for root in (NATIVE, FLEXBAL):
            self.assertIn('#include"shared_bf16_mx.hpp"', code(root / "shared_bf16.hpp"))
            stage = code(root / KERNEL / "stage/mega_moe_shared_bf16.hpp")
            self.assertIn("rowMajor?2U*s.f:s.f", stage)
            self.assertIn("s.mxW1.data+s.f,s.mxW1.scale+2U*s.f", stage)
            self.assertIn("if(s.rowMajorForward)MxProjections<Rebuild,Row>", stage)
            forward = code(root / KERNEL / "mega_moe_wave_a8w8.hpp")
            self.assertIn("if(s.rowMajorForward)project(MegaMoeTrainW8A8::Row{});", forward)

    def test_shared_dx_accepts_planes_and_interleaved_rows(self):
        self.assertIn("args.interleavedDgrad?operand(h,2*f):operand(2*h,f);", code(SHARED_MX))
        for root in (NATIVE, FLEXBAL):
            stage = code(root / KERNEL / "stage/mega_moe_shared_bf16.hpp")
            self.assertIn("uint64_t(plane)*s.f*(s.interleavedDgrad?1U:s.h)", stage)
            schedule = code(root / KERNEL / "stage/mega_moe_w8a8_schedule_backward.hpp")
            self.assertIn("MegaMoeSharedBF16::DxWeight(s,1U)", schedule)
            self.assertIn("p0.layoutB=p1.layoutB=tla::MakeLayout<Data,Col>(2U*s.f,s.h)", schedule)
            self.assertIn("p0.layoutMxScaleB=p1.layoutMxScaleB=tla::MakeMxScaleLayout<Scale,Col,true>(s.f/16U,s.h)",
                          schedule)


if __name__ == "__main__":
    unittest.main()
