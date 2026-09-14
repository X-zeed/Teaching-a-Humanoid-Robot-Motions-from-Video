@echo off
title G1 - stop training
echo Stopping the watchdog, the keep-awake helper, and Isaac Sim...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | Where-Object { $_.CommandLine -like '*m3_watchdog*' -or $_.CommandLine -like '*keep_awake*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
taskkill /F /IM kit.exe >nul 2>&1
timeout /t 4 /nobreak >nul
tasklist /FI "IMAGENAME eq kit.exe" | find /I "kit.exe" >nul && (echo Isaac Sim is STILL running.) || (echo Stopped. Checkpoints are kept - training resumes from the newest one.)
echo.
echo ---- press any key to close ----
pause >nul
