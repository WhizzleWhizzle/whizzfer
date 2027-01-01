@echo off
setlocal
call "D:\VisualStudio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
set "PATH=D:\Tools\cuda-13.4-win\bin;%PATH%"
if not exist D:\Repos\modelator\build_q35 mkdir D:\Repos\modelator\build_q35
cd /d D:\Repos\modelator

set ARCH=-gencode=arch=compute_120a,code=sm_120a -gencode=arch=compute_86,code=sm_86
set NVFLAGS=-O3 -std=c++17 --use_fast_math -lineinfo %ARCH% -Isrc\q35 -Isrc\mg2 -Isrc -Xcompiler "/O2 /arch:AVX2 /EHsc /MD" -diag-suppress 550,177
set CLFLAGS=/nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /Isrc\q35 /Isrc\mg2 /Isrc /I"D:\Tools\cuda-13.4-win\include"

echo [1/5] Compiling shared loaders (gguf.cpp + mg2_load.cpp) ...
if not exist build_q35\gguf.obj (
    cl %CLFLAGS% /c src\gguf.cpp /Fobuild_q35\gguf.obj || exit /b 1
)
if not exist build_q35\mg2_load.obj (
    cl %CLFLAGS% /c src\mg2\mg2_load.cpp /Fobuild_q35\mg2_load.obj || exit /b 1
)

echo [2/5] Reusing or compiling EXL3 GEMM kernels (mg2_gemm.obj) ...
set GEMM_OBJ=build_mg2\mg2_gemm.obj
if not exist %GEMM_OBJ% (
    nvcc %NVFLAGS% -c src\mg2\mg2_gemm.cu -o build_q35\mg2_gemm.obj || exit /b 1
    set GEMM_OBJ=build_q35\mg2_gemm.obj
)

echo [3/5] Compiling q35_engine.cu + q35_main.cpp + q35_capi.cpp ...
nvcc %NVFLAGS% -c src\q35\q35_engine.cu -o build_q35\q35_engine.obj || exit /b 1
cl %CLFLAGS% /c src\q35\q35_main.cpp /Fobuild_q35\q35_main.obj || exit /b 1
cl %CLFLAGS% /c src\q35\q35_capi.cpp /Fobuild_q35\q35_capi.obj || exit /b 1

echo [4/5] Linking build_q35\q35.exe ...
nvcc %NVFLAGS% build_q35\q35_engine.obj %GEMM_OBJ% build_q35\gguf.obj build_q35\mg2_load.obj build_q35\q35_main.obj -o build_q35\q35.exe -lcudart_static || exit /b 1

echo [5/5] Linking build_q35\q35.dll ...
nvcc %NVFLAGS% -shared build_q35\q35_engine.obj %GEMM_OBJ% build_q35\gguf.obj build_q35\mg2_load.obj build_q35\q35_capi.obj -o build_q35\q35.dll -lcudart_static || exit /b 1

echo [done] Built build_q35\q35.exe and build_q35\q35.dll
endlocal
