@echo off
setlocal enabledelayedexpansion

set "REPO=%~dp0"
if "%REPO:~-1%"=="\" set "REPO=%REPO:~0,-1%"
set "DIST=%REPO%\dist\ModelatorDesktop"
set "STAGE=%REPO%\dist\_nsh_stage"
if "%CARGO_TARGET_DIR%"=="" set "CARGO_TARGET_DIR=%REPO%\desktop\target"
set "KEEP_PY=0"
set "RELEASE_MODE=0"
set "APP_VERSION="

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--keep-python" (
    set "KEEP_PY=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--release" (
    set "RELEASE_MODE=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--version" (
    set "APP_VERSION=%~2"
    shift
    shift
    goto :parse_args
)
shift
goto :parse_args

:args_done

where nsh >nul 2>&1
if errorlevel 1 (
    set "PATH=%LOCALAPPDATA%\nsh\bin;%PATH%"
)
where nsh >nul 2>&1
if errorlevel 1 (
    echo [error] nsh CLI not found. Install from https://nsh.dev ^(irm https://nsh.dev/install.ps1 ^| iex^)
    exit /b 1
)

echo === [1/4] Packaging Native Shell Windows Desktop App ===
if exist "%STAGE%" rmdir /S /Q "%STAGE%"
pushd "%REPO%\desktop"
if "%APP_VERSION%"=="" (
    call nsh package --target windows --out "%STAGE%"
) else (
    call nsh package --target windows --app-version "%APP_VERSION%" --out "%STAGE%"
)
if errorlevel 1 (
    popd
    echo [error] nsh package failed
    exit /b 1
)
popd

echo === [2/4] Assembling Self-Contained Portable Folder: %DIST% ===
if "%RELEASE_MODE%"=="1" (
    if "%KEEP_PY%"=="0" (
        if exist "%DIST%" rmdir /S /Q "%DIST%"
    )
)
if not exist "%DIST%" mkdir "%DIST%"
robocopy "%STAGE%\Modelator" "%DIST%" /E /NFL /NDL /NJH /NJS /NC /NS >nul
if errorlevel 8 (
    echo [error] failed copying packaged NSH app
    exit /b 1
)

echo === [3/4] Copying Bundled Server, Engine DLLs, and Data Tables ===
robocopy "%REPO%\server" "%DIST%\server" /E /XD __pycache__ .pytest_cache /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NC /NS >nul
if errorlevel 8 (
    echo [error] failed copying server/
    exit /b 1
)

if not exist "%DIST%\build" mkdir "%DIST%\build"
if exist "%REPO%\build\modelator.dll" copy /Y "%REPO%\build\modelator.dll" "%DIST%\build\" >nul
if exist "%REPO%\build\modelator.exe" copy /Y "%REPO%\build\modelator.exe" "%DIST%\build\" >nul

if not exist "%DIST%\build_m5" mkdir "%DIST%\build_m5"
if exist "%REPO%\build_m5\m5.dll" copy /Y "%REPO%\build_m5\m5.dll" "%DIST%\build_m5\" >nul
if exist "%REPO%\build_m5\m5.exe" copy /Y "%REPO%\build_m5\m5.exe" "%DIST%\build_m5\" >nul

if not exist "%DIST%\build_mg" mkdir "%DIST%\build_mg"
if exist "%REPO%\build_mg\mg.dll" copy /Y "%REPO%\build_mg\mg.dll" "%DIST%\build_mg\" >nul
if exist "%REPO%\build_mg\mg.exe" copy /Y "%REPO%\build_mg\mg.exe" "%DIST%\build_mg\" >nul

if not exist "%DIST%\data" mkdir "%DIST%\data"
if exist "%REPO%\data\m5_hot_counts.bin" copy /Y "%REPO%\data\m5_hot_counts.bin" "%DIST%\data\" >nul
if exist "%REPO%\data\m5_draft_vocab.bin" copy /Y "%REPO%\data\m5_draft_vocab.bin" "%DIST%\data\" >nul

if exist "%REPO%\LICENSE" copy /Y "%REPO%\LICENSE" "%DIST%\" >nul
if exist "%REPO%\THIRD_PARTY_NOTICES.md" copy /Y "%REPO%\THIRD_PARTY_NOTICES.md" "%DIST%\" >nul

if "%RELEASE_MODE%"=="0" (
    if exist "%REPO%\modelator.json" (
        if not exist "%DIST%\modelator.json" copy /Y "%REPO%\modelator.json" "%DIST%\modelator.json" >nul
    )
) else (
    if exist "%DIST%\modelator.json" del /F /Q "%DIST%\modelator.json"
)

echo === [4/4] Building Isolated Portable Python Runtime ===
set "PY=%MODELATOR_PY%"
if "%PY%"=="" set "PY=%REPO%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%KEEP_PY%"=="1" (
    if exist "%DIST%\runtime\python\python.exe" (
        echo Keeping existing portable Python runtime ^(--keep-python^).
        goto :done_py
    )
)
"%PY%" "%REPO%\server\pack_portable_python.py" "%DIST%\runtime\python"
if errorlevel 1 (
    echo [error] failed building portable Python runtime
    exit /b 1
)

:done_py
if exist "%STAGE%" rmdir /S /Q "%STAGE%"
echo.
echo [ok] Portable Modelator Desktop built at:
echo      %DIST%\Modelator.exe
endlocal
