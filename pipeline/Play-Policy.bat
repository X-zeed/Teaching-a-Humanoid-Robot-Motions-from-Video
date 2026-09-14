@echo off
title G1 - play trained policy
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0m3_play.ps1"
echo.
echo ---- window closed. press any key to exit ----
pause >nul
