@echo off
setlocal
call "D:\VisualStudio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
set "PATH=D:\Tools\cuda-13.4-win\bin;%PATH%"
if not exist D:\Repos\modelator\build_ds41 mkdir D:\Repos\modelator\build_ds41
cd /d D:\Repos\modelator

echo [1/4] Compiling ds41_load.cpp, ds41_io.cpp, ds41_cpu.cpp, ds41_main.cpp, ds41_capi.cpp ...
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\ds41\ds41_load.cpp /Fobuild_ds41\ds41_load.obj || exit /b 1
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\ds41\ds41_io.cpp /Fobuild_ds41\ds41_io.obj || exit /b 1
cl /nologo /O2 /Ob2 /Ot /Oi /fp:fast /arch:AVX2 /EHsc /MD /std:c++17 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\ds41\ds41_cpu.cpp /Fobuild_ds41\ds41_cpu.obj || exit /b 1
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\ds41\ds41_main.cpp /Fobuild_ds41\ds41_main.obj || exit /b 1
cl /nologo /O2 /Ob2 /arch:AVX2 /EHsc /MD /std:c++17 /I"D:\Tools\cuda-13.4-win\include" ^
    /c src\ds41\ds41_capi.cpp /Fobuild_ds41\ds41_capi.obj || exit /b 1

echo [2/4] Compiling ds41_engine.cu (sm_86 + sm_120) ...
nvcc -O3 -std=c++17 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_120,code=sm_120 ^
    -Xcompiler "/O2 /arch:AVX2 /EHsc /MD" ^
    -c src\ds41\ds41_engine.cu -o build_ds41\ds41_engine.obj || exit /b 1

echo [3/4] Linking build_ds41\ds41_run.exe and build_ds41\ds41.dll ...
link /nologo /OUT:build_ds41\ds41_run.exe ^
    build_ds41\ds41_engine.obj build_ds41\ds41_load.obj build_ds41\ds41_io.obj ^
    build_ds41\ds41_cpu.obj build_ds41\ds41_main.obj ^
    /LIBPATH:"D:\Tools\cuda-13.4-win\lib\x64" cudart.lib cublas.lib || exit /b 1
link /nologo /DLL /OUT:build_ds41\ds41.dll ^
    build_ds41\ds41_engine.obj build_ds41\ds41_load.obj build_ds41\ds41_io.obj ^
    build_ds41\ds41_cpu.obj build_ds41\ds41_capi.obj ^
    /LIBPATH:"D:\Tools\cuda-13.4-win\lib\x64" cudart.lib cublas.lib || exit /b 1

echo [4/4] BUILD SUCCEEDED: build_ds41\ds41_run.exe + build_ds41\ds41.dll
