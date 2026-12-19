@echo off
REM Build the Muse Glimmer 1.5 + DFlash-2 engine (build_mg\mg.exe and build_mg\mg.dll).
setlocal enabledelayedexpansion
cd /d %~dp0
where cl >nul 2>nul
if errorlevel 1 (
  if "%VCVARS%"=="" (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
      for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
  )
  if "!VCVARS!"=="" ( echo build_mg.bat: Visual Studio C++ build tools not found; set VCVARS & exit /b 1 )
  call "!VCVARS!" >nul || exit /b 1
)
if "%CUDA_PATH%"=="" ( echo build_mg.bat: CUDA_PATH is not set & exit /b 1 )
set "PATH=%CUDA_PATH%\bin;%PATH%"
if "%OUTDIR%"=="" set OUTDIR=build_mg
if not exist %OUTDIR%\obj mkdir %OUTDIR%\obj
if "%CUDA_ARCH%"=="" set CUDA_ARCH=86 120
set ARCH=
for %%a in (%CUDA_ARCH%) do set ARCH=!ARCH! -gencode arch=compute_%%a,code=sm_%%a
set COMMON=-O3 -lineinfo -std=c++17 -Xcompiler "/O2 /EHsc /MD /arch:AVX2" %ARCH% -Isrc\mg -diag-suppress 550,177
for %%f in (src\mg\mg_engine.cu src\mg\mg_load.cpp src\mg\mg_main.cpp src\mg\mg_capi.cpp) do (
  echo compiling %%f
  nvcc %COMMON% --threads 0 -c %%f -o %OUTDIR%\obj\%%~nf.obj || exit /b 1
)
nvcc %COMMON% %OUTDIR%\obj\mg_engine.obj %OUTDIR%\obj\mg_load.obj %OUTDIR%\obj\mg_main.obj -o %OUTDIR%\mg.exe -lcudart_static || exit /b 1
echo built %OUTDIR%\mg.exe
nvcc %COMMON% --shared %OUTDIR%\obj\mg_engine.obj %OUTDIR%\obj\mg_load.obj %OUTDIR%\obj\mg_capi.obj -o %OUTDIR%\mg.dll -lcudart_static || exit /b 1
echo built %OUTDIR%\mg.dll
endlocal
