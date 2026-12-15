@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"
set "SCRIPT=%~dp0tools\ds4_prefill_diagnose.py"
set "CONFIG=%~dp0strata-deepseek-v4.1-1214-gsq-rco-iq1-m.json"
set "EXE=%~dp0engines\strata-upstream\build-ds4-prefill-diag-129\strata-dsv41.exe"
if not defined DS4_DIAG_RESULTS_BASE set "DS4_DIAG_RESULTS_BASE=L:\Temp"
set "RUNROOT=%DS4_DIAG_RESULTS_BASE%\ds4-prefill-diag-%RANDOM%-%RANDOM%"

if not exist "%PY%" (echo ERROR: Python environment not found: %PY% & pause & exit /b 1)
if not exist "%SCRIPT%" (echo ERROR: Diagnostic script not found. & pause & exit /b 1)
if not exist "%CONFIG%" (echo ERROR: DeepSeek 1214 config not found. & pause & exit /b 1)
if not exist "%EXE%" (echo ERROR: Diagnostic engine is not built: %EXE% & pause & exit /b 1)
for %%P in (strata-dsv41.exe strata-poly.exe strata.exe) do (
    tasklist /FI "IMAGENAME eq %%P" /NH 2>nul | find /I "%%P" >nul
    if not errorlevel 1 (
        echo ERROR: %%P is already running. Close model servers before this test.
        echo No process was stopped.
        pause
        exit /b 1
    )
)
if exist "%RUNROOT%" (echo ERROR: Results directory already exists: %RUNROOT% & pause & exit /b 1)
mkdir "%RUNROOT%" || (echo ERROR: Cannot create results directory. & pause & exit /b 1)

rem Clear only the knobs this test compares. The config itself is never changed.
set "DS4_YOCO="
set "STRATA_DS4_PROMPT_SKIP="
set "DS4_SPEC_Q="
set "DS4_PROF="
set "DS4_PROF_SYNC="
set "DS4_TRACE="
set "DS4_PREFILL_DIAG="

echo Preparing one expert-profile snapshot for every arm...
"%PY%" -c "import json,pathlib,shutil,sys; c=json.load(open(sys.argv[1],encoding='utf-8-sig')); a=c['args']; p=pathlib.Path(a[a.index('--pack')+1])/'expert-profile.bin'; p=pathlib.Path(a[a.index('--expert-profile')+1]) if '--expert-profile' in a else p; p=p if p.is_absolute() else pathlib.Path(c.get('cwd') or '.')/p; shutil.copyfile(p,sys.argv[2]); print('Profile snapshot:',p)" "%CONFIG%" "%RUNROOT%\profile-seed.bin"
if errorlevel 1 (echo ERROR: Could not copy the initial profile. Results: %RUNROOT% & pause & exit /b 1)

echo.
echo Full DeepSeek prefill diagnostic: five arms, three repetitions each.
echo Each arm loads the model separately. This can take 30-90 minutes or longer.
echo No existing server or working model profile will be stopped or changed.
echo The diagnostic engine uses the current DeepSeek config and its own executable.
echo Results: %RUNROOT%
echo.

call :run "01-baseline" ""
if errorlevel 1 goto failed
call :run "02-profile" "--engine-diag --profile --trace"
if errorlevel 1 goto failed
call :run "03-yoco-off" "--engine-diag --profile --trace --yoco-off"
if errorlevel 1 goto failed
call :run "04-prefetch-off" "--engine-diag --profile --trace --spec-prefetch-off"
if errorlevel 1 goto failed
call :run "05-cache-off" "--engine-diag --profile --trace --no-expert-cache"
if errorlevel 1 goto failed

echo.
echo DONE. Results: %RUNROOT%
echo Use the same input IDs and profile snapshot for the comparisons.
echo Full A+B and forced-split A+B are separate cases; no tail time is obtained by subtraction.
pause
exit /b 0

:run
set "ARM=%~1"
echo.
echo ===== %ARM% =====
"%PY%" -u "%SCRIPT%" --config "%CONFIG%" --exe "%EXE%" --initial-profile "%RUNROOT%\profile-seed.bin" --out "%RUNROOT%\%ARM%" --rounds 3 %~2
if errorlevel 1 exit /b 1
if /I not "%ARM%"=="01-baseline" (
    fc /b "%RUNROOT%\01-baseline\input-ids.json" "%RUNROOT%\%ARM%\input-ids.json" >nul
    if errorlevel 1 (
        echo ERROR: Input token IDs differ between arms. Comparison invalid.
        exit /b 1
    )
)
exit /b 0

:failed
echo.
echo FAILED. Completed and partial results are preserved in %RUNROOT%
pause
exit /b 1
