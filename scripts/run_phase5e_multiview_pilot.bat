@echo off
setlocal

set PHASE5E_ROOT=outputs\phase5e_A0_C9_robustness_and_multiview
set MULTIVIEW_ROOT=%PHASE5E_ROOT%\multiview_pilot500

python generate_phase5e_multiview_A0_dataset.py --out-dir %MULTIVIEW_ROOT% --samples 500 --directions 0,15,30,45,60,75,90 --freq-start 1 --freq-end 200 --freq-step 1 --workers 4 --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5e_multiview_training.py --root %MULTIVIEW_ROOT% --out-dir %PHASE5E_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python build_phase5e_report.py --root %PHASE5E_ROOT% --phase5d-root outputs\phase5d_single_layup_A0_C9_validation
if errorlevel 1 exit /b %errorlevel%

echo Phase5e multi-view pilot complete. Report: %PHASE5E_ROOT%\phase5e_report.md
