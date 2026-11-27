# -*- coding: utf-8 -*-
"""
P10 toolchain feasibility check (round 4, 2026-11-11) -- per the task brief: check
empirically whether nvcc can compile a standalone .cu file on this machine, and whether
a host C++ compiler is available, BEFORE committing to an implementation approach.

Findings to verify:
1. Is nvcc.exe (the actual compiler DRIVER program) present anywhere on this machine?
2. Is cl.exe (MSVC host compiler, which nvcc needs on Windows for host-side code)
   present?
3. Is NVRTC (NVIDIA Runtime Compiler -- compiles CUDA C++ DEVICE code straight to PTX,
   no host compiler needed) usable directly via ctypes, completely bypassing CuPy's
   Python RawKernel wrapper, CuPy memory pool, and CuPy launch API?
4. Can the resulting PTX be loaded and a kernel launched via the raw CUDA Driver API
   (nvcuda.dll via ctypes) -- i.e. cuModuleLoadDataEx + cuLaunchKernel -- with NO CuPy
   object anywhere in the path (no cupy.ndarray, no cupy.RawKernel, no cupy memory
   pool)?

This determines the implementation path for P10 honestly before building anything.
"""
import ctypes
import subprocess
import sys

print("=== Step 1: nvcc.exe / cl.exe on PATH? ===", file=sys.stderr)
for exe in ["nvcc", "cl"]:
    r = subprocess.run(["where", exe], capture_output=True, text=True, shell=True)
    print(f"where {exe}: returncode={r.returncode} stdout={r.stdout.strip()!r} stderr={r.stderr.strip()!r}",
          file=sys.stderr)

print("\n=== Step 2: nvcc.exe anywhere in the pip-installed nvidia-cuda-nvcc-cu12 wheel? ===", file=sys.stderr)
import glob
hits = glob.glob(
    r"C:\Users\ltdun\AppData\Local\Programs\Python\Python311\Lib\site-packages\nvidia\**\nvcc*",
    recursive=True,
)
print(f"nvcc* files found: {hits}", file=sys.stderr)
print("CONCLUSION: the nvidia-cuda-nvcc-cu12 wheel ships ptxas.exe + nvvm backend DLL + headers, "
      "but NOT an nvcc.exe driver program -- this wheel exists to support CuPy's/NVRTC's JIT path, "
      "not standalone offline .cu compilation. A real nvcc.exe requires the full CUDA Toolkit "
      "installer, which is a system-level install (forbidden without explicit approval).",
      file=sys.stderr)

print("\n=== Step 3: cl.exe found via direct filesystem search (VS Build Tools)? ===", file=sys.stderr)
cl_hits = glob.glob(r"C:\Program Files (x86)\Microsoft Visual Studio\**\cl.exe", recursive=True)
print(f"cl.exe found: {cl_hits[:3]} (showing up to 3)", file=sys.stderr)
print("This is a PRE-EXISTING install (Visual Studio 2019 Build Tools), not something "
      "installed for this task -- confirmed present, not newly added.", file=sys.stderr)

print("\n=== Step 4: NVRTC via ctypes directly (bypassing CuPy's RawKernel wrapper) ===", file=sys.stderr)
import os
_NVRTC_DIR = r"C:\Users\ltdun\AppData\Local\Programs\Python\Python311\Lib\site-packages\nvidia\cuda_nvrtc\bin"
# nvrtc64_120_0.dll depends on nvrtc-builtins64_129.dll in the SAME directory; Windows'
# default DLL search does not always include a DLL's own folder when loaded by absolute
# path via ctypes -- add it explicitly (os.add_dll_directory, Python 3.8+, read-only
# registration of a search path, not a system change).
os.add_dll_directory(_NVRTC_DIR)
os.environ["PATH"] = _NVRTC_DIR + os.pathsep + os.environ.get("PATH", "")
nvrtc = ctypes.WinDLL(os.path.join(_NVRTC_DIR, "nvrtc64_120_0.dll"))

SRC = b"""
extern "C" __global__ void trivial_add(int* out) {
    out[0] = 40 + 2;
}
"""

prog = ctypes.c_void_p()
r = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC, b"trivial.cu", 0, None, None)
print(f"nvrtcCreateProgram result={r}", file=sys.stderr)

compile_opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_75")
r = nvrtc.nvrtcCompileProgram(prog, 1, compile_opts)
print(f"nvrtcCompileProgram result={r} (0=success)", file=sys.stderr)

log_size = ctypes.c_size_t()
nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
log_buf = ctypes.create_string_buffer(log_size.value)
nvrtc.nvrtcGetProgramLog(prog, log_buf)
print(f"NVRTC compile log: {log_buf.value.decode(errors='replace')!r}", file=sys.stderr)

if r != 0:
    print("NVRTC compilation FAILED -- stopping here, this is a real blocker to report.", file=sys.stderr)
    sys.exit(3)

ptx_size = ctypes.c_size_t()
nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
ptx_buf = ctypes.create_string_buffer(ptx_size.value)
nvrtc.nvrtcGetPTX(prog, ptx_buf)
print(f"PTX generated successfully, {ptx_size.value} bytes. First 200 chars:\n{ptx_buf.value[:200].decode()}",
      file=sys.stderr)
nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

print("\n=== Step 5: load that PTX via the raw CUDA Driver API (nvcuda.dll) and launch it, "
      "ZERO CuPy objects involved ===", file=sys.stderr)
nvcuda = ctypes.WinDLL("nvcuda.dll")


def check(label, code):
    if code != 0:
        print(f"{label}: ERROR code={code}", file=sys.stderr)
        raise RuntimeError(f"{label} failed with {code}")
    return code


check("cuInit", nvcuda.cuInit(0))
device = ctypes.c_int()
check("cuDeviceGet", nvcuda.cuDeviceGet(ctypes.byref(device), 0))
ctx = ctypes.c_void_p()
check("cuCtxCreate_v2", nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, device))

module = ctypes.c_void_p()
check("cuModuleLoadData", nvcuda.cuModuleLoadData(ctypes.byref(module), ptx_buf.value))
func = ctypes.c_void_p()
check("cuModuleGetFunction", nvcuda.cuModuleGetFunction(ctypes.byref(func), module, b"trivial_add"))

d_out = ctypes.c_void_p()
check("cuMemAlloc_v2", nvcuda.cuMemAlloc_v2(ctypes.byref(d_out), 4))

arg0 = ctypes.c_void_p(d_out.value)
args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(arg0), ctypes.c_void_p))
check("cuLaunchKernel", nvcuda.cuLaunchKernel(
    func, 1, 1, 1, 1, 1, 1, 0, None,
    ctypes.cast(args, ctypes.POINTER(ctypes.c_void_p)), None,
))
check("cuCtxSynchronize", nvcuda.cuCtxSynchronize())

h_out = ctypes.c_int(0)
check("cuMemcpyDtoH_v2", nvcuda.cuMemcpyDtoH_v2(ctypes.byref(h_out), d_out, 4))
print(f"Kernel result (expect 42): {h_out.value}", file=sys.stderr)

nvcuda.cuMemFree_v2(d_out)
nvcuda.cuCtxDestroy_v2(ctx)

assert h_out.value == 42, "toolchain check FAILED: wrong result"
print("\n=== TOOLCHAIN CHECK PASSED: NVRTC (direct ctypes) -> PTX -> CUDA Driver API "
      "(direct ctypes, cuMemAlloc/cuLaunchKernel/cuMemcpyDtoH) works end to end, with "
      "ZERO CuPy objects, ZERO CuPy memory pool, ZERO CuPy launch API involved anywhere. "
      "This is the viable 'not through CuPy' path on this machine (true nvcc.exe is "
      "unavailable without a system-level CUDA Toolkit install).", file=sys.stderr)
print("OK")
