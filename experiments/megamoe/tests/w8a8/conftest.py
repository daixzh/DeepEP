"""Stage the production W8A8 include trees once for host tests without CANN."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def staged_sources(tmp_path_factory):
    if not shutil.which("cmake"):
        pytest.skip("CMake is required to stage the kernel sources")
    tmp_path = tmp_path_factory.mktemp("w8a8_sources")
    project = tmp_path / "CMakeLists.txt"
    project.write_text(
        'cmake_minimum_required(VERSION 3.20)\n'
        'project(w8a8_sources NONE)\n'
        'include("${MEGAMOE}/cmake/W8A8.cmake")\n'
        'foreach(variant IN ITEMS native flexbal)\n'
        '    megamoe_stage_w8a8_sources("${variant}" "${CMAKE_CURRENT_BINARY_DIR}/${variant}")\n'
        'endforeach()\n',
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build), f"-DMEGAMOE={ROOT.as_posix()}"], check=True, timeout=120)
    return build


@pytest.fixture(scope="session")
def staged(staged_sources):
    """Include root of the FlexBal training ABI."""
    return staged_sources / "flexbal"
