# -*- coding: utf-8 -*-
"""
Minimal ctypes wrapper around the raw CUDA Driver API (nvcuda.dll), for P10
(round 4, 2026-11-11) -- deliberately bypasses CuPy entirely: no cupy.ndarray, no
CuPy memory pool, no CuPy launch API anywhere. Every memory allocation (device AND
pinned-host), every H2D/D2H copy, every stream, and every kernel launch below goes
through the OS-shipped nvcuda.dll directly via ctypes.

This is the "not through CuPy" path identified by the round-3/4 toolchain check
(toolchain_check.py): a real, standalone nvcc.exe is unavailable on this machine
without a system-level CUDA Toolkit install (confirmed absent, see that script's
output); NVRTC (also used internally by CuPy, but invoked here directly, with zero
CuPy objects in the path) compiles device kernel source to PTX, and this module loads/
runs that PTX purely via the CUDA Driver API.
"""
import ctypes

nvcuda = ctypes.WinDLL("nvcuda.dll")

CUDA_SUCCESS = 0

# cuStreamCreate flags
CU_STREAM_DEFAULT = 0
CU_STREAM_NON_BLOCKING = 1

# cuMemHostAlloc flags
CU_MEMHOSTALLOC_PORTABLE = 0x01


class CudaError(RuntimeError):
    pass


def check(label, code):
    if code != CUDA_SUCCESS:
        raise CudaError(f"{label} failed with CUDA error code {code}")
    return code


def init():
    check("cuInit", nvcuda.cuInit(0))


def device_get(ordinal=0):
    device = ctypes.c_int()
    check("cuDeviceGet", nvcuda.cuDeviceGet(ctypes.byref(device), ordinal))
    return device


def ctx_create(device):
    ctx = ctypes.c_void_p()
    check("cuCtxCreate_v2", nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, device))
    return ctx


def ctx_destroy(ctx):
    nvcuda.cuCtxDestroy_v2(ctx)


def ctx_synchronize():
    check("cuCtxSynchronize", nvcuda.cuCtxSynchronize())


def mem_alloc(nbytes):
    """Device memory allocation (equivalent of cudaMalloc)."""
    ptr = ctypes.c_void_p()
    check("cuMemAlloc_v2", nvcuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)))
    return ptr


def mem_free(ptr):
    nvcuda.cuMemFree_v2(ptr)


def mem_alloc_host(nbytes):
    """Pinned (page-locked) host memory allocation -- required for true async
    H2D/D2H transfer overlap with compute (non-pinned memory cannot be transferred
    asynchronously by the DMA engine)."""
    ptr = ctypes.c_void_p()
    check("cuMemHostAlloc", nvcuda.cuMemHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes),
                                                   CU_MEMHOSTALLOC_PORTABLE))
    return ptr


def mem_free_host(ptr):
    nvcuda.cuMemFreeHost(ptr)


def memset_d8(ptr, value, nbytes):
    check("cuMemsetD8_v2", nvcuda.cuMemsetD8_v2(ptr, ctypes.c_ubyte(value), ctypes.c_size_t(nbytes)))


def stream_create(non_blocking=True):
    stream = ctypes.c_void_p()
    flags = CU_STREAM_NON_BLOCKING if non_blocking else CU_STREAM_DEFAULT
    check("cuStreamCreate", nvcuda.cuStreamCreate(ctypes.byref(stream), flags))
    return stream


def stream_destroy(stream):
    nvcuda.cuStreamDestroy_v2(stream)


def stream_synchronize(stream):
    check("cuStreamSynchronize", nvcuda.cuStreamSynchronize(stream))


def memcpy_htod_async(dst_device_ptr, src_host_ptr, nbytes, stream):
    check("cuMemcpyHtoDAsync_v2", nvcuda.cuMemcpyHtoDAsync_v2(
        dst_device_ptr, src_host_ptr, ctypes.c_size_t(nbytes), stream))


def memcpy_dtoh_async(dst_host_ptr, src_device_ptr, nbytes, stream):
    check("cuMemcpyDtoHAsync_v2", nvcuda.cuMemcpyDtoHAsync_v2(
        dst_host_ptr, src_device_ptr, ctypes.c_size_t(nbytes), stream))


def memcpy_dtoh(dst_host_ptr, src_device_ptr, nbytes):
    check("cuMemcpyDtoH_v2", nvcuda.cuMemcpyDtoH_v2(dst_host_ptr, src_device_ptr, ctypes.c_size_t(nbytes)))


def module_load_data(ptx_bytes):
    module = ctypes.c_void_p()
    check("cuModuleLoadData", nvcuda.cuModuleLoadData(ctypes.byref(module), ptx_bytes))
    return module


def module_get_function(module, name_bytes):
    func = ctypes.c_void_p()
    check("cuModuleGetFunction", nvcuda.cuModuleGetFunction(ctypes.byref(func), module, name_bytes))
    return func


def launch_kernel(func, grid, block, args, stream=None, shared_mem_bytes=0):
    """args: a list of ctypes objects (e.g. c_void_p for pointers, c_int for ints);
    each is passed as a pointer-to-the-value, matching the CUDA Driver API's
    kernel-params convention."""
    arg_ptrs = (ctypes.c_void_p * len(args))()
    keepalive = []
    for i, a in enumerate(args):
        keepalive.append(a)
        arg_ptrs[i] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
    check("cuLaunchKernel", nvcuda.cuLaunchKernel(
        func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        shared_mem_bytes, stream,
        ctypes.cast(arg_ptrs, ctypes.POINTER(ctypes.c_void_p)), None,
    ))
    return keepalive  # caller must keep this alive until the launch is known to be queued


def event_create():
    evt = ctypes.c_void_p()
    check("cuEventCreate", nvcuda.cuEventCreate(ctypes.byref(evt), 0))
    return evt


def event_record(evt, stream=None):
    check("cuEventRecord", nvcuda.cuEventRecord(evt, stream))


def event_synchronize(evt):
    check("cuEventSynchronize", nvcuda.cuEventSynchronize(evt))


def event_elapsed_ms(start_evt, end_evt):
    ms = ctypes.c_float()
    check("cuEventElapsedTime", nvcuda.cuEventElapsedTime(ctypes.byref(ms), start_evt, end_evt))
    return ms.value


def event_destroy(evt):
    nvcuda.cuEventDestroy_v2(evt)
