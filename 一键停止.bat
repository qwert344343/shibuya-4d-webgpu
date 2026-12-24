@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"
title Shibuya-4D WebGPU - 一键停止

set "PORT=5173"
set "STOPPED=0"
set "SEEN_PIDS= "

echo ========================================================
echo   Shibuya-4D WebGPU 物理仿真沙盘 - 一键停止服务
echo ========================================================

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%PORT% .*LISTENING"') do (
    if not "%%P"=="0" (
        echo !SEEN_PIDS! | findstr /C:" %%P " >nul
        if errorlevel 1 (
            set "SEEN_PIDS=!SEEN_PIDS!%%P "
            echo [停止] 正在结束端口 %PORT% 的服务进程 PID=%%P ...
            taskkill /PID %%P /T /F >nul 2>nul
            if not errorlevel 1 set "STOPPED=1"
        )
    )
)

taskkill /FI "WINDOWTITLE eq Shibuya-4D WebGPU Server*" /T /F >nul 2>nul
if not errorlevel 1 set "STOPPED=1"

if "!STOPPED!"=="1" (
    echo [成功] Shibuya-4D 本地服务已完全停止，端口 %PORT% 已释放。
) else (
    echo [提示] 当前未检测到正在运行的 Shibuya-4D 服务（端口 %PORT% 空闲）。
)

ping 127.0.0.1 -n 3 >nul
exit /b 0
