@echo off
title G1 - train policy
setlocal

set /p CLIP="Motion name [MOVE2]: "
if "%CLIP%"=="" set CLIP=MOVE2

set /p ENVS="Parallel robots [1024]: "
if "%ENVS%"=="" set ENVS=1024

echo.
echo Starting training for %CLIP% with %ENVS% robots.
echo It resumes from the newest checkpoint and restarts itself if the machine dies.
echo Progress: https://wandb.ai/billwachi2550-/g1-video2motion
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0m3_watchdog.ps1" -RunName "%CLIP%" -NumEnvs %ENVS%

echo.
echo ---- watchdog stopped. press any key to close ----
pause >nul
