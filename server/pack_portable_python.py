"""Build a clean, relocatable portable Python 3.12 runtime for the Modelator Desktop bundle.

Usage:
    .venv\\Scripts\\python.exe server\\pack_portable_python.py dist\\ModelatorDesktop\\runtime\\python
"""
import argparse
import os
import shutil
import subprocess
import sys

STDLIB_SKIP_DIRS = {
    "site-packages",
    "test",
    "tests",
    "idlelib",
    "tkinter",
    "turtledemo",
    "ensurepip",
    "venv",
    "lib2to3",
    "pydoc_data",
    "__pycache__",
}

DLL_SKIP_PREFIXES = ("tcl", "tk", "_tkinter", "libcrypto-3-x64.pdb")

# Dev / benchmark / unused heavy packages in .venv that the bundled inference server does not need
SITE_SKIP_PREFIXES = (
    "llvmlite",
    "numba",
    "pip",
    "setuptools",
    "wheel",
    "_distutils_hack",
    "distutils-precedence",
    "pkg_resources",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "hf_xet",
    "huggingface_hub",
    "torch",
    "torchaudio",
    "torchvision",
    "triton",
    "scipy",
    "matplotlib",
    "sympy",
    "mpmath",
    "mypy",
    "ruff",
    "black",
    "__pycache__",
)


def ignore_pycache(directory, names):
    return [n for n in names if n == "__pycache__" or n.endswith(".pyc") or n.endswith(".pyo")]


def copy_tree_clean(src, dst, skip_top=()):
    os.makedirs(dst, exist_ok=True)
    skip_lower = {s.lower() for s in skip_top}
    for entry in os.scandir(src):
        low = entry.name.lower()
        if low in skip_lower or low == "__pycache__" or low.endswith((".pyc", ".pyo")):
            continue
        target = os.path.join(dst, entry.name)
        if entry.is_dir(follow_symlinks=False):
            shutil.copytree(entry.path, target, ignore=ignore_pycache, dirs_exist_ok=True)
        else:
            shutil.copy2(entry.path, target)


def build_runtime(out_dir: str) -> None:
    out_dir = os.path.abspath(out_dir)
    base_prefix = os.path.abspath(sys.base_prefix)
    venv_site = os.path.join(os.path.abspath(sys.prefix), "Lib", "site-packages")
    if not os.path.isdir(venv_site):
        raise RuntimeError(f"site-packages not found at {venv_site}")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Core Python binaries & CRT DLLs
    ver_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    for fname in (
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        f"python{ver_tag}.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ):
        src = os.path.join(base_prefix, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_dir, fname))

    # 2. DLLs (extension modules like _ssl, _ctypes, _socket, _hashlib, pyexpat, ...)
    src_dlls = os.path.join(base_prefix, "DLLs")
    dst_dlls = os.path.join(out_dir, "DLLs")
    os.makedirs(dst_dlls, exist_ok=True)
    for entry in os.scandir(src_dlls):
        low = entry.name.lower()
        if entry.is_dir() or low.endswith((".ico", ".pdb", ".cat")):
            continue
        if any(low.startswith(p) for p in DLL_SKIP_PREFIXES):
            continue
        shutil.copy2(entry.path, os.path.join(dst_dlls, entry.name))

    # 3. Standard library (lean)
    src_lib = os.path.join(base_prefix, "Lib")
    dst_lib = os.path.join(out_dir, "Lib")
    copy_tree_clean(src_lib, dst_lib, skip_top=STDLIB_SKIP_DIRS)

    # 4. Required third-party site-packages from .venv
    dst_site = os.path.join(dst_lib, "site-packages")
    os.makedirs(dst_site, exist_ok=True)
    for entry in os.scandir(venv_site):
        low = entry.name.lower()
        if any(low == p or low.startswith(p + "-") or low.startswith(p + ".") for p in SITE_SKIP_PREFIXES):
            continue
        if low.endswith((".pyc", ".pyo")) or low == "__pycache__":
            continue
        target = os.path.join(dst_site, entry.name)
        if entry.is_dir(follow_symlinks=False):
            shutil.copytree(entry.path, target, ignore=ignore_pycache, dirs_exist_ok=True)
        else:
            shutil.copy2(entry.path, target)

    # 5. Write pythonXY._pth so the runtime is 100% isolated & relocatable regardless of host PATH/registry
    pth_path = os.path.join(out_dir, f"python{ver_tag}._pth")
    with open(pth_path, "w", encoding="ascii") as f:
        f.write("Lib\nLib\\site-packages\nDLLs\n.\nimport site\n")

    # 6. Verify isolated import smoke test with clean environment
    py_exe = os.path.join(out_dir, "python.exe")
    smoke = (
        "import sys, ssl, ctypes, json, http.server, urllib.request, "
        "tokenizers, jinja2, numpy, PIL.Image, mistral_common, "
        "mistral_common.tokens.tokenizers.mistral; "
        "print('OK', sys.executable, len(sys.path))"
    )
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "TEMP": os.environ.get("TEMP", out_dir),
        "TMP": os.environ.get("TMP", out_dir),
        "PATH": os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32"),
    }
    proc = subprocess.run([py_exe, "-I", "-u", "-c", smoke], env=clean_env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Portable Python smoke test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")

    total_mb = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, files in os.walk(out_dir)
        for fn in files
    ) / (1024 * 1024)
    print(f"Portable Python runtime built at {out_dir} ({total_mb:.1f} MB)")
    print(f"Smoke test: {proc.stdout.strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", help="Destination directory for portable runtime (e.g. dist/ModelatorDesktop/runtime/python)")
    args = ap.parse_args()
    build_runtime(args.out_dir)


if __name__ == "__main__":
    main()
