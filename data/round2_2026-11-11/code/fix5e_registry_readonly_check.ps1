# Fix 5e (round 2, 2026-11-11) -- READ-ONLY registry inspection for an NVIDIA
# Windows-driver equivalent of the Linux kernel module parameter
# NVreg_RestrictProfilingToAdminUsers (which gates GPU hardware performance counter
# access for non-admin processes -- exactly what Nsight Compute/Systems needs).
# This script only READS existing registry values; it changes nothing.
Get-ChildItem -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}" -ErrorAction SilentlyContinue | ForEach-Object {
  $props = Get-ItemProperty -Path $_.PSPath -ErrorAction SilentlyContinue
  if ($props.ProviderName -like "*NVIDIA*" -or $props.DriverDesc -like "*NVIDIA*") {
    Write-Output "=== GPU driver registry key: $($_.PSChildName) ==="
    Write-Output "DriverDesc = $($props.DriverDesc)"
    $props.PSObject.Properties | Where-Object { $_.Name -like "*Profil*" -or $_.Name -like "*PerfCount*" -or $_.Name -like "*RmProfiling*" -or $_.Name -like "*NVreg*" -or $_.Name -like "*Admin*" } | ForEach-Object { Write-Output "$($_.Name) = $($_.Value)" }
    Write-Output "(no match above means: no such value exists under this key)"
  }
}
Write-Output "=== Other known NVIDIA driver registry locations checked ==="
$paths = @(
  "HKLM:\SOFTWARE\NVIDIA Corporation\Global\NVTweak",
  "HKLM:\SOFTWARE\NVIDIA Corporation\Global",
  "HKLM:\SOFTWARE\NVIDIA Corporation\NvControlPanel2\Client"
)
foreach ($p in $paths) {
  Write-Output "--- $p ---"
  if (Test-Path $p) {
    (Get-ItemProperty -Path $p -ErrorAction SilentlyContinue).PSObject.Properties | Where-Object { $_.Name -notlike "PS*" } | ForEach-Object { Write-Output "$($_.Name) = $($_.Value)" }
  } else {
    Write-Output "(path not found)"
  }
}
