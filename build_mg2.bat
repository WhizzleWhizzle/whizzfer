@echo off
setlocal
call "D:\VisualStudio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
set "PATH=D:\Tools\cuda-13.4-win\bin;%PATH%"
if not exist D:\Repos\modelator\build_mg2 mkdir D:\Repos\modelator\build_mg2
cd /d D:\Repos\modelator

set ARCH=-gencode=arch=compute_120a,code=sm_120a
if "%1"=="release" set ARCH=-gencode=arch=compute_120a,code=sm_120a -gencode=arch=compute_86,code=sm_86
set NVFLAGS=-O3 -std=c++17 --use_fast_math -lineinfo %ARCH% -Isrc\mg2 -Xcompiler "/O2 /arch:AVX2 /EHsc /MD" -diag-suppress 550,177

if not exist build_mg2\mg2_load.obj (
    echo [1/4] Compiling mg2_load.cpp ...
    cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /Isrc\mg2 /I"D:\Tools\cuda-13.4-win\include" ^
        /c src\mg2\mg2_load.cpp /Fobuild_mg2\mg2_load.obj || exit /b 1
)

if "%1"=="gemm" goto build_gemm
if "%1"=="release" goto build_gemm
if not exist build_mg2\mg2_gemm.obj goto build_gemm
goto skip_gemm
:build_gemm
echo [2/4] Compiling mg2_gemm.cu (cached EXL3 GEMM kernels) ...
nvcc %NVFLAGS% -c src\mg2\mg2_gemm.cu -o build_mg2\mg2_gemm.obj || exit /b 1
:skip_gemm

if "%1"=="test" (
    echo [test] Compiling mg2_test_exl3.cu ...
    nvcc %NVFLAGS% src\mg2\mg2_test_exl3.cu build_mg2\mg2_load.obj -o build_mg2\mg2_test_exl3.exe -lcudart_static || exit /b 1
    echo [test] Built build_mg2\mg2_test_exl3.exe
)

echo [3/5] Compiling mg2_engine.cu + mg2_main.cpp + mg2_capi.cpp ...
nvcc %NVFLAGS% -c src\mg2\mg2_engine.cu -o build_mg2\mg2_engine.obj || exit /b 1
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /Isrc\mg2 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\mg2\mg2_main.cpp /Fobuild_mg2\mg2_main.obj || exit /b 1
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /Isrc\mg2 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\mg2\mg2_capi.cpp /Fobuild_mg2\mg2_capi.obj || exit /b 1

echo [4/5] Linking build_mg2\mg2.exe ...
nvcc %NVFLAGS% build_mg2\mg2_engine.obj build_mg2\mg2_gemm.obj build_mg2\mg2_load.obj build_mg2\mg2_main.obj -o build_mg2\mg2.exe -lcudart_static || exit /b 1

echo [5/5] Linking build_mg2\mg2.dll ...
nvcc %NVFLAGS% -shared build_mg2\mg2_engine.obj build_mg2\mg2_gemm.obj build_mg2\mg2_load.obj build_mg2\mg2_capi.obj -o build_mg2\mg2.dll -lcudart_static || exit /b 1
echo [done] Built build_mg2\mg2.exe and build_mg2\mg2.dll
endlocal
