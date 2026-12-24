@echo off
chcp 65001 >nul
setlocal EnableExtensions

cd /d "%~dp0"
title Shibuya-4D WebGPU - 一键启动

set "PORT=5173"
set "URL=http://localhost:%PORT%/"
set "NO_OPEN=0"
if /I "%~1"=="--no-open" set "NO_OPEN=1"

echo ========================================================
echo   Shibuya-4D WebGPU 物理仿真沙盘 - 一键启动服务
echo ========================================================

where node >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Node.js，请先安装 Node.js 18+ 后重试。
    pause
    exit /b 1
)

if not exist "%~dp0node_modules\vite\bin\vite.js" (
    echo [提示] 未检测到依赖包，正在自动执行 npm install ...
    call npm install
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络或 npm 配置。
        pause
        exit /b 1
    )
)

node -e "const n=require('net');const s=n.createConnection({host:'127.0.0.1',port:%PORT%},()=>{s.end();process.exit(0)});s.on('error',()=>process.exit(1));" >nul 2>nul
if not errorlevel 1 (
    echo [提示] 服务已在端口 %PORT% 运行中，正在打开默认浏览器...
    if "%NO_OPEN%"=="0" start "" "%URL%"
    ping 127.0.0.1 -n 3 >nul
    exit /b 0
)

echo [1/2] 正在启动本地 WebGPU 服务 (端口 %PORT%)...
start "Shibuya-4D WebGPU Server" /min cmd /c "cd /d ""%~dp0"" && node node_modules\vite\bin\vite.js --port %PORT% --strictPort --host"

echo [2/2] 正在等待服务就绪 (%URL%)...
node -e "const h=require('http');let n=0;(function poll(){h.get('http://127.0.0.1:%PORT%/',r=>{r.resume();process.exit(0)}).on('error',()=>{if(++n>45)process.exit(1);setTimeout(poll,350)})})()" >nul 2>nul
if errorlevel 1 (
    echo [错误] 服务在预期时间内未就绪，请检查端口 %PORT% 是否被占用或查看最小化窗口日志。
    pause
    exit /b 1
)

echo [成功] 服务已启动！访问地址: %URL%
echo [提示] 如需关闭服务，请双击目录内的「一键停止.bat」。
if "%NO_OPEN%"=="0" (
    echo [打开] 正在使用系统默认浏览器打开页面...
    start "" "%URL%"
)

ping 127.0.0.1 -n 3 >nul
exit /b 0
