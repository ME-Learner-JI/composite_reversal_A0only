@echo off
setlocal

set PHASE5C_ROOT=outputs\phase5c_single_layup_A0_C9
set PHASE5D_ROOT=outputs\phase5d_single_layup_C9_scaling_and_transfer

python audit_phase5c_stiffness_grouped_split.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT%\split_audit
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_learning_curve.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --train-sizes 500,1000,1500,2100 --models ridge,A0PolarFourierNet --target full_C9 --resume
if errorlevel 1 exit /b %errorlevel%

python run_phase5d_C9_models.py --root %PHASE5C_ROOT% --out-dir %PHASE5D_ROOT% --target full_C9 --models ridge,kernel_ridge,pls,extra_trees,A0PolarFourierNet --inputs raw_k,k_cp_cg_derivatives,raw_fourier_D_eff_anisotropy,combined_all --resume
if errorlevel 1 exit /b %errorlevel%

python build_phase5d_report.py --root %PHASE5D_ROOT%
if errorlevel 1 exit /b %errorlevel%

echo Phase5d complete. Report: %PHASE5D_ROOT%\phase5d_report.md
