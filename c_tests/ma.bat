@echo off
setlocal
if "%~1"=="" goto usage
if not "%~2"=="" goto usage

if not defined ARMOS_TOOLCHAIN set "ARMOS_TOOLCHAIN=%~dp0..\toolchains\aarch64-buildroot-linux-gnu-windows-x64"
set "toolchain=%ARMOS_TOOLCHAIN%\bin\aarch64-buildroot-linux-gnu"
set "source_file=%~1.s"
if not exist "%source_file%" (
    echo Source not found: "%source_file%" >&2
    exit /b 1
)

set "link_flags="
findstr /r /c:"^[ 	]*_start[ 	]*:" "%source_file%" >nul
if not errorlevel 1 set "link_flags=-nostdlib"
"%toolchain%-gcc.exe" "%source_file%" -static -march=armv8-a -pthread %link_flags% -o "%~1"
if errorlevel 1 exit /b %errorlevel%

if not "%BUILD_LISTINGS%"=="1" exit /b 0
"%toolchain%-objdump.exe" -d "%~1" > "%~1.txt"
exit /b %errorlevel%

:usage
echo Usage: %~nx0 source-basename >&2
exit /b 2
