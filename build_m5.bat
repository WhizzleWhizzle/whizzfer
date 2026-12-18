@echo off
REM Build the Mistral 5 Nano engine test driver (build_m5\m5.exe). Same requirements as build.bat.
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
  if "!VCVARS!"=="" ( echo build_m5.bat: Visual Studio C++ build tools not found; set VCVARS & exit /b 1 )
  call "!VCVARS!" >nul || exit /b 1
)
if "%CUDA_PATH%"=="" ( echo build_m5.bat: CUDA_PATH is not set & exit /b 1 )
set "PATH=%CUDA_PATH%\bin;%PATH%"
if "%OUTDIR%"=="" set OUTDIR=build_m5
if not exist %OUTDIR%\obj mkdir %OUTDIR%\obj
if "%CUDA_ARCH%"=="" set CUDA_ARCH=86 120
set ARCH=
for %%a in (%CUDA_ARCH%) do set ARCH=!ARCH! -gencode arch=compute_%%a,code=sm_%%a
set COMMON=-O3 -lineinfo -std=c++17 -Xcompiler "/O2 /EHsc /MD /arch:AVX2" %ARCH% -Isrc\m5 -diag-suppress 550,177
for %%f in (src\m5\m5_engine.cu src\m5\m5_cpu.cpp src\m5\m5_load.cpp src\m5\m5_main.cpp src\m5\m5_capi.cpp) do (
  echo compiling %%f
  nvcc %COMMON% --threads 0 -c %%f -o %OUTDIR%\obj\%%~nf.obj || exit /b 1
)
nvcc %COMMON% %OUTDIR%\obj\m5_engine.obj %OUTDIR%\obj\m5_cpu.obj %OUTDIR%\obj\m5_load.obj %OUTDIR%\obj\m5_main.obj -o %OUTDIR%\m5.exe -lcudart_static || exit /b 1
echo built %OUTDIR%\m5.exe
nvcc %COMMON% --shared %OUTDIR%\obj\m5_engine.obj %OUTDIR%\obj\m5_cpu.obj %OUTDIR%\obj\m5_load.obj %OUTDIR%\obj\m5_capi.obj -o %OUTDIR%\m5.dll -lcudart_static || exit /b 1
echo built %OUTDIR%\m5.dll
endlocal
