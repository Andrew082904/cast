# Run this once as Administrator to prevent GPU timeout resets during long inference
# Right-click → "Run with PowerShell" → Yes to UAC

New-ItemProperty -Path 'HKLM:\System\CurrentControlSet\Control\GraphicsDrivers' -Name 'TdrDelay' -Value 60 -PropertyType DWORD -Force
New-ItemProperty -Path 'HKLM:\System\CurrentControlSet\Control\GraphicsDrivers' -Name 'TdrDdiDelay' -Value 60 -PropertyType DWORD -Force

Write-Host "TDR delay set to 60 seconds. Reboot to apply." -ForegroundColor Green
Read-Host "Press Enter to exit"
