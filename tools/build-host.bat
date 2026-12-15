@echo off
setlocal
where py >nul 2>nul
if errorlevel 1 (
    python "%~dp0build-host.py" --windows-launcher armos %*
) else (
    py -3 "%~dp0build-host.py" --windows-launcher armos %*
)
exit /b %errorlevel%
