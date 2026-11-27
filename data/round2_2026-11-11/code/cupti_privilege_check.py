# -*- coding: utf-8 -*-
"""
Fix 5e read-only empirical check (round 2, 2026-11-11): does THIS machine's NVIDIA
driver (591.86) already allow a non-admin process to enable GPU hardware performance
counters (the exact permission Nsight Compute needs), or is it restricted?

This does NOT install or change anything about Nsight -- it loads the CUDA driver API
(nvcuda.dll, already present as part of the display driver, nothing new) and the CUPTI
runtime library (cupti64_2025.2.1.dll, from the already-installed pip wheel
nvidia-cuda-cupti-cu12, a local/portable wheel -- not Nsight Compute, no admin-gated
installer involved), creates a normal CUDA context (same thing CuPy already does for
every benchmark in this file), and attempts ONE event-group enable call via the legacy
CUPTI Events API. If GPU performance counters are restricted to admin, this call
returns CUPTI_ERROR_INSUFFICIENT_PRIVILEGES (code 35); if unrestricted, it returns
CUPTI_SUCCESS (0) or fails for an unrelated reason (reported honestly either way).
No setting is changed by this script -- it only reads the current permission outcome.
"""
import ctypes
import sys

nvcuda = ctypes.WinDLL("nvcuda.dll")
cupti = ctypes.WinDLL(
    r"C:\Users\ltdun\AppData\Local\Programs\Python\Python311\Lib\site-packages\nvidia\cuda_cupti\bin\cupti64_2025.2.1.dll"
)

CUcontext = ctypes.c_void_p
CUdevice = ctypes.c_int


def check(label, code):
    print(f"{label}: result code = {code}", file=sys.stderr)
    return code


# --- CUDA driver init + context (same thing CuPy does under the hood) ---
r = nvcuda.cuInit(0)
check("cuInit", r)

device = CUdevice()
r = nvcuda.cuDeviceGet(ctypes.byref(device), 0)
check("cuDeviceGet", r)

ctx = CUcontext()
r = nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, device)
check("cuCtxCreate_v2", r)

# --- CUPTI: enumerate event domains for this device ---
CUpti_EventDomainID = ctypes.c_uint32
num_domains = ctypes.c_uint32(0)
r = cupti.cuptiDeviceGetNumEventDomains(device, ctypes.byref(num_domains))
check("cuptiDeviceGetNumEventDomains", r)
print(f"num_domains = {num_domains.value}", file=sys.stderr)

if num_domains.value == 0:
    print("RESULT: no event domains enumerable -- cannot complete the enable-level check "
          "(legacy CUPTI Events API may be unsupported on this Turing GPU/CUPTI version "
          "combination; NVIDIA deprecated it in favor of the Profiler Target API for "
          "Volta+). Not a privilege-restriction signal by itself.", file=sys.stderr)
    sys.exit(2)

domains_buf = (CUpti_EventDomainID * num_domains.value)()
size = ctypes.c_size_t(ctypes.sizeof(domains_buf))
r = cupti.cuptiDeviceEnumEventDomains(device, ctypes.byref(size), domains_buf)
check("cuptiDeviceEnumEventDomains", r)

domain0 = domains_buf[0]
print(f"domain0 = {domain0}", file=sys.stderr)

# --- enumerate events in domain0, take the first one ---
CUpti_EventID = ctypes.c_uint32
num_events = ctypes.c_uint32(0)
r = cupti.cuptiEventDomainGetNumEvents(domain0, ctypes.byref(num_events))
check("cuptiEventDomainGetNumEvents", r)
print(f"num_events in domain0 = {num_events.value}", file=sys.stderr)

if num_events.value == 0:
    print("RESULT: domain0 has 0 events -- cannot complete the enable-level check.", file=sys.stderr)
    sys.exit(2)

events_buf = (CUpti_EventID * num_events.value)()
esize = ctypes.c_size_t(ctypes.sizeof(events_buf))
r = cupti.cuptiEventDomainEnumEvents(domain0, ctypes.byref(esize), events_buf)
check("cuptiEventDomainEnumEvents", r)

event0 = events_buf[0]
print(f"event0 id = {event0}", file=sys.stderr)

# --- create an event group, add event0, and try to ENABLE it (the privilege-gated call) ---
CUpti_EventGroup = ctypes.c_void_p
group = CUpti_EventGroup()
r = cupti.cuptiEventGroupCreate(ctx, ctypes.byref(group), ctypes.c_uint32(0))
check("cuptiEventGroupCreate", r)

r = cupti.cuptiEventGroupAddEvent(group, CUpti_EventID(event0))
check("cuptiEventGroupAddEvent", r)

r = cupti.cuptiEventGroupEnable(group)
check("cuptiEventGroupEnable (THE PRIVILEGE-GATED CALL)", r)

if r == 35:
    print("RESULT: CUPTI_ERROR_INSUFFICIENT_PRIVILEGES (35) -- GPU performance counters "
          "ARE restricted to admin on this machine. Nsight would need the same admin "
          "grant; 'blocked, correctly not escalated' conclusion STANDS UNCHANGED.", file=sys.stderr)
elif r == 0:
    print("RESULT: CUPTI_SUCCESS (0) -- GPU performance counters are NOT restricted for "
          "this non-admin process. Nsight Compute profiling may work with zero privilege "
          "change if it were installed -- P12 feasibility should be RE-EXAMINED.", file=sys.stderr)
else:
    print(f"RESULT: unexpected CUPTI result code {r} (neither SUCCESS nor "
          f"INSUFFICIENT_PRIVILEGES) -- inconclusive for the privilege question, report "
          f"the raw code honestly.", file=sys.stderr)

cupti.cuptiEventGroupDestroy(group)
nvcuda.cuCtxDestroy_v2(ctx)
