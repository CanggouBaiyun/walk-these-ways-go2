"""Check patched PyTorch architecture parsing without importing PyTorch."""

import argparse
import ast
import collections
import os
from pathlib import Path
import subprocess
import tempfile
from typing import List, Optional
import warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source.resolve()
    extension = source / "torch/utils/cpp_extension.py"
    tree = ast.parse(extension.read_text())
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_get_cuda_arch_flags"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {
        "Optional": Optional, "List": List, "os": os,
        "collections": collections, "warnings": warnings,
    }
    exec(compile(module, str(extension), "exec"), namespace)
    previous = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        for architecture, code in (("8.6", "86"), ("9.0a", "90a"), ("12.0", "120")):
            os.environ["TORCH_CUDA_ARCH_LIST"] = architecture + "+PTX"
            flags = set(namespace["_get_cuda_arch_flags"]())
            expected = {
                f"-gencode=arch=compute_{code},code=sm_{code}",
                f"-gencode=arch=compute_{code},code=compute_{code}",
            }
            if flags != expected:
                raise AssertionError((architecture, flags))
        os.environ["TORCH_CUDA_ARCH_LIST"] = "99.0"
        try:
            namespace["_get_cuda_arch_flags"]()
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported architectures must still be rejected")
    finally:
        if previous is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous

    cmake_source = source / "cmake/Modules_CUDA_fix/upstream/FindCUDA/select_compute_arch.cmake"
    with tempfile.TemporaryDirectory() as temp_dir:
        check_file = Path(temp_dir) / "check.cmake"
        check_file.write_text(
            'set(CUDA_VERSION "12.8")\n'
            f'include("{cmake_source.as_posix()}")\n'
            'CUDA_SELECT_NVCC_ARCH_FLAGS(flags "12.0+PTX")\n'
            'if(NOT "${flags}" MATCHES "compute_120,code=sm_120")\n'
            '  message(FATAL_ERROR "Missing native SM120 flag: ${flags}")\n'
            'endif()\n'
            'if(NOT "${flags}" MATCHES "compute_120,code=compute_120")\n'
            '  message(FATAL_ERROR "Missing PTX flag: ${flags}")\n'
            'endif()\n'
        )
        subprocess.run(["cmake", "-P", str(check_file)], check=True)
    print("PASS: CMake and CUDA extension flags support SM120; existing architecture checks preserved")


if __name__ == "__main__":
    main()
