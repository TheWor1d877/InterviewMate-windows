@echo off
rem 安装/卸载 WSL 登录保活（用户级，无需管理员）
rem 用法：install-keepalive.cmd install | remove
setlocal
set "VBS_SRC=%~dp0wsl-keepalive.vbs"
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\wsl-keepalive.vbs"

if /i "%~1"=="install" goto install
if /i "%~1"=="remove" goto remove
echo Usage: install-keepalive.cmd install ^| remove
exit /b 1

:install
if not exist "%VBS_SRC%" (
  echo [keepalive] Script not found: "%VBS_SRC%"
  exit /b 1
)
copy /y "%VBS_SRC%" "%STARTUP%" >nul
echo [keepalive] Installed to startup. Takes effect at next logon.
echo [keepalive] Starting now for current session...
start "" wscript.exe //B "%STARTUP%"
exit /b 0

:remove
if exist "%STARTUP%" del "%STARTUP%"
echo [keepalive] Removed from startup. Current keepalive session left running;
echo [keepalive] it ends with logoff, or kill wsl.exe in Task Manager.
exit /b 0