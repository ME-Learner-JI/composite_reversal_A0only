@echo off
setlocal

set PHASE5C_ROOT=outputs\phase5c_single_layup_A0_C9
set PHASE5D_ROOT=outputs\phase5d_single_layup_A0_C9_validation
set PHASE5E_ROOT=outputs\phase5e_A0_C9_robustness_and_multiview

python build_phase5e_report.py --root %PHASE5E_ROOT% --phase5d-root %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

python run_phase5e_D_eff_consistent_ablation.py --phase5c-root %PHASE5C_ROOT% --out-dir %PHASE5E_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python make_phase5e_repeated_stratified_splits.py --phase5c-root %PHASE5C_ROOT% --out-dir %PHASE5E_ROOT%
if errorlevel 1 exit /b %errorlevel%

python run_phase5e_repeated_C9_validation.py --phase5c-root %PHASE5C_ROOT% --out-dir %PHASE5E_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5e_learning_curve_fixed_gate.py --phase5c-root %PHASE5C_ROOT% --out-dir %PHASE5E_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python build_phase5e_report.py --root %PHASE5E_ROOT% --phase5d-root %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

echo Phase5e non-SAFE analysis complete. Report: %PHASE5E_ROOT%\phase5e_report.md
