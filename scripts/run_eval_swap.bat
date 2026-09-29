@echo off
rem Swap the agent model out of VRAM, run the isoquant transforms + evaluation, then restore it.
rem Extra args are passed through, e.g.:  run_eval_swap.bat --ppl-only
cd /d "%~dp0.."
".venv\Scripts\python.exe" scripts\run_eval_swap.py %*
set RC=%ERRORLEVEL%
echo.
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
echo.
if %RC%==0 (echo Exit code: %RC% (ok)) else (echo Exit code: %RC%)
pause
