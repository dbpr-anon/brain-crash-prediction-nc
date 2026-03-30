@echo off
rem =============================================================================
rem  run_all.bat — analyses_additional supplementary analysis runner (Windows)
rem =============================================================================
rem  Runs all four supplementary analyses in sequence:
rem    1. Sex-stratified RF+RFECV+SHAP pipeline (Male)
rem    2. Sex-stratified RF+RFECV+SHAP pipeline (Female)
rem    3. Demographics-only baseline model
rem    4. Global grey-matter sensitivity analysis
rem
rem  REQUIREMENT: neuro_crash_features.xlsx must be in the data/ folder.
rem  The scripts look for it at data/neuro_crash_features.xlsx.
rem
rem  Usage:
rem    cd code-availability-nc
rem    runners\run_all.bat
rem
rem  To run specific analyses only, pass their names as arguments:
rem    run_all.bat sex_male sex_female
rem    run_all.bat baseline sensitivity
rem =============================================================================

setlocal enabledelayedexpansion

rem Change to the repo root (one level above the runners/ directory)
cd /d "%~dp0.."

rem Check data file is present
if not exist "data\neuro_crash_features.xlsx" (
    echo [ERROR] data\neuro_crash_features.xlsx not found.
    echo   Place the data file at: data\neuro_crash_features.xlsx
    exit /b 1
)

echo ============================================================
echo   code-availability-nc -- supplementary analysis runner
echo   Start: %date% %time%
echo ============================================================

rem Determine which analyses to run
if "%~1"=="" (
    set ANALYSES=sex_male sex_female baseline sensitivity
) else (
    set ANALYSES=%*
)

rem Run each requested analysis
for %%A in (%ANALYSES%) do (
    if "%%A"=="sex_male" (
        echo.
        echo ------------------------------------------------------------
        echo   STARTING: Sex-stratified pipeline -- MALE
        echo   %date% %time%
        echo ------------------------------------------------------------
        python pipeline\sex_stratified_pipeline.py --sex male
        if errorlevel 1 ( echo [ERROR] sex_male failed. & exit /b 1 )
        echo   DONE: sex_male
    ) else if "%%A"=="sex_female" (
        echo.
        echo ------------------------------------------------------------
        echo   STARTING: Sex-stratified pipeline -- FEMALE
        echo   %date% %time%
        echo ------------------------------------------------------------
        python pipeline\sex_stratified_pipeline.py --sex female
        if errorlevel 1 ( echo [ERROR] sex_female failed. & exit /b 1 )
        echo   DONE: sex_female
    ) else if "%%A"=="baseline" (
        echo.
        echo ------------------------------------------------------------
        echo   STARTING: Demographics-only baseline model
        echo   %date% %time%
        echo ------------------------------------------------------------
        python pipeline\baseline_pipeline.py
        if errorlevel 1 ( echo [ERROR] baseline failed. & exit /b 1 )
        echo   DONE: baseline
    ) else if "%%A"=="sensitivity" (
        echo.
        echo ------------------------------------------------------------
        echo   STARTING: Global GM sensitivity analysis
        echo   %date% %time%
        echo ------------------------------------------------------------
        python pipeline\sensitivity_pipeline.py
        if errorlevel 1 ( echo [ERROR] sensitivity failed. & exit /b 1 )
        echo   DONE: sensitivity
    ) else (
        echo [WARN] Unknown analysis: %%A ^(skipping^)
    )
)

echo.
echo ============================================================
echo   All requested analyses complete.
echo   End: %date% %time%
echo ============================================================
endlocal
