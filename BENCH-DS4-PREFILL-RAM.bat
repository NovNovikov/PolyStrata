@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"
set "SCRIPT=%~dp0tools\ds4_prefill_ram_diagnose.py"
set "CONFIG=%~dp0strata-deepseek-v4.1-1214-gsq-rco-iq1-m.json"
set "EXE=%~dp0engines\strata-upstream\build-ds4-prefill-diag-129\strata-dsv41.exe"
if not defined DS4_DIAG_RESULTS_BASE set "DS4_DIAG_RESULTS_BASE=L:\Temp"
set "RUNROOT=%DS4_DIAG_RESULTS_BASE%\ds4-prefill-ram-%RANDOM%-%RANDOM%"
if not exist "%PY%" (echo ERROR: Python not found: %PY% & pause & exit /b 1)
if not exist "%SCRIPT%" (echo ERROR: Diagnostic script not found: %SCRIPT% & pause & exit /b 1)
if not exist "%CONFIG%" (echo ERROR: DeepSeek config not found: %CONFIG% & pause & exit /b 1)
if not exist "%EXE%" (echo ERROR: Diagnostic executable not found: %EXE% & pause & exit /b 1)
for %%P in (strata-dsv41.exe strata-poly.exe strata.exe) do (
    tasklist /FI "IMAGENAME eq %%P" /NH 2>nul | find /I "%%P" >nul
    if not errorlevel 1 (
        echo ERROR: %%P is running. Close model servers before this test.
        echo No process was stopped.
        pause
        exit /b 1
    )
)
if exist "%RUNROOT%" (echo ERROR: Results directory exists: %RUNROOT% & pause & exit /b 1)
set "DS4_YOCO="
set "STRATA_DS4_PROMPT_SKIP="
set "DS4_SPEC_Q="
set "DS4_PROF="
set "DS4_PROF_SYNC="
set "DS4_TRACE="
set "DS4_PREFILL_DIAG="
set "DS4_COPY_GB="
echo One model load, one series, three rounds of identical-token comparisons.
echo DSpark stays unloaded; expert swaps and expert VRAM borrowing are disabled.
echo The test keeps the engine RAM guard and refuses incomplete placement or missing flow diagnostics.
echo It does not modify the working config or model profile.
echo Results: %RUNROOT%
"%PY%" -u "%SCRIPT%" --config "%CONFIG%" --exe "%EXE%" --out "%RUNROOT%" --rounds 3 --engine-diag --yoco-off --spec-prefetch-off --no-expert-cache
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo ERROR: Test failed or RAM placement was not fully verified. Partial results: %RUNROOT%
if "%RESULT%"=="0" echo Test finished. Results: %RUNROOT%
pause
exit /b %RESULT%
