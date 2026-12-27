"""Use the production W8A8 include order for host tests without CANN."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def w8a8_includes(tmp_path_factory):
    if not shutil.which("cmake"):
        pytest.skip("CMake is required to inspect the kernel include paths")
    project = tmp_path_factory.mktemp("w8a8_includes")
    (project / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.20)\n'
        'project(w8a8_includes NONE)\n'
        'include("${MEGAMOE}/cmake/W8A8.cmake")\n'
        'foreach(variant IN ITEMS native flexbal)\n'
        '    megamoe_w8a8_include_dirs("${variant}" dirs)\n'
        '    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${variant}.txt" "${dirs};${MEGAMOE}/../../csrc")\n'
        'endforeach()\n',
        encoding="utf-8",
    )
    build = project / "build"
    subprocess.run(["cmake", "-S", str(project), "-B", str(build), f"-DMEGAMOE={ROOT.as_posix()}"],
                   check=True, timeout=120)
    return {
        name: [Path(d).resolve() for d in (build / f"{name}.txt").read_text(encoding="utf-8").split(";")]
        for name in ("native", "flexbal")
    }
