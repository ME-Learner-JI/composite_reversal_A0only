@echo off
setlocal

set PHASE5C_ROOT=outputs\phase5c_single_layup_A0_C9
set PHASE5D_ROOT=outputs\phase5d_single_layup_A0_C9_validation

python audit_phase5d_code_and_outputs.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

python audit_phase5d_D_eff.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

python audit_phase5d_stiffness_split.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_C9_validation.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_single_target_probe.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_target_parameterization.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_learning_curve.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --train-sizes 500,1000,1500,2100 --models ridge,A0PolarFourierNet --target full_C9 --resume
if errorlevel 1 exit /b %errorlevel%

python build_phase5d_report.py --root %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

echo Phase5d complete. Report: %PHASE5D_ROOT%\phase5d_report.md
