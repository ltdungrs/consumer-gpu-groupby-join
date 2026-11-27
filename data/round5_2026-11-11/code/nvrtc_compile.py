# -*- coding: utf-8 -*-
"""
Minimal ctypes wrapper around NVRTC (NVIDIA Runtime Compiler), for P10 (round 4,
2026-11-11). Compiles CUDA C++ device source directly to PTX via the standalone NVRTC
library -- invoked here via raw ctypes, NOT through cupy.RawKernel/cupy's JIT wrapper.
See toolchain_check.py for why this is the viable device-compilation path on this
machine (no nvcc.exe driver program available without a system-level CUDA Toolkit
install).
"""
import ctypes
import os

_NVRTC_DIR = r"C:\Users\ltdun\AppData\Local\Programs\Python\Python311\Lib\site-packages\nvidia\cuda_nvrtc\bin"
# nvrtc64_120_0.dll dynamically loads nvrtc-builtins64_129.dll from the same folder at
# COMPILE time (not at DLL-load time) -- Windows' default search does not always find
# it via os.add_dll_directory alone for this delay-load pattern, so PATH is also
# extended explicitly. Read-only PATH mutation of THIS process only, not a system change.
os.add_dll_directory(_NVRTC_DIR)
os.environ["PATH"] = _NVRTC_DIR + os.pathsep + os.environ.get("PATH", "")
_nvrtc = ctypes.WinDLL(os.path.join(_NVRTC_DIR, "nvrtc64_120_0.dll"))


class NvrtcError(RuntimeError):
    pass


def compile_to_ptx(source_code: str, program_name: str = "kernel.cu", arch="compute_75"):
    """Compiles CUDA C++ device source to PTX text. Returns (ptx_bytes, log_text)."""
    prog = ctypes.c_void_p()
    src_bytes = source_code.encode("utf-8")
    r = _nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, program_name.encode(), 0, None, None)
    if r != 0:
        raise NvrtcError(f"nvrtcCreateProgram failed with code {r}")

    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
    compile_result = _nvrtc.nvrtcCompileProgram(prog, 1, opts)

    log_size = ctypes.c_size_t()
    _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    log_buf = ctypes.create_string_buffer(log_size.value)
    _nvrtc.nvrtcGetProgramLog(prog, log_buf)
    log_text = log_buf.value.decode(errors="replace")

    if compile_result != 0:
        _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise NvrtcError(f"nvrtcCompileProgram failed with code {compile_result}, log: {log_text}")

    ptx_size = ctypes.c_size_t()
    _nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx_buf = ctypes.create_string_buffer(ptx_size.value)
    _nvrtc.nvrtcGetPTX(prog, ptx_buf)

    _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value, log_text
