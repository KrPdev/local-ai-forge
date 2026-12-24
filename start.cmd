@echo off
setlocal
rem Local AI Forge needs Python 3.11 or newer, and nothing else. Arguments are passed on: start.cmd demo
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
for %%P in ("py -3" "python" "python3") do (
  %%~P -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && (
    title Local AI Forge
    %%~P -m local_ai_forge %*
    goto finished
  )
)
echo Python 3.11 or newer was not found on this computer.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then start this file again.
pause
exit /b 9
:finished
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if "%~1"=="" pause
exit /b %CODE%
