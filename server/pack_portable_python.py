"""Build a clean, relocatable portable Python 3.12 runtime for Modelator bundles (Windows & Linux).

Usage:
    Windows: .venv\\Scripts\\python.exe server\\pack_portable_python.py dist\\ModelatorDesktop\\runtime\\python
    Linux:   python3 server/pack_portable_python.py dist/ModelatorDesktop-Linux/runtime/python
"""
import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request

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

# Dev / benchmark / unused heavy packages that the bundled inference server does not need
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

SMOKE_SCRIPT = (
    "import sys, ssl, ctypes, json, http.server, urllib.request, "
    "tokenizers, jinja2, numpy, PIL.Image, mistral_common, "
    "mistral_common.tokens.tokenizers.mistral; "
    "ctx = ssl.create_default_context(); "
    "print('OK', sys.executable, sys.prefix, len(sys.path))"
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


def _dir_size_mb(root: str) -> float:
    total = 0
    for r, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(r, fn)
            if not os.path.islink(p):
                try:
                    total += os.path.getsize(p)
                except OSError:
                    pass
    return total / (1024 * 1024)


def build_windows_runtime(out_dir: str) -> None:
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
    clean_env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "TEMP": os.environ.get("TEMP", out_dir),
        "TMP": os.environ.get("TMP", out_dir),
        "PATH": os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32"),
    }
    proc = subprocess.run([py_exe, "-I", "-u", "-c", SMOKE_SCRIPT], env=clean_env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Portable Python smoke test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")

    print(f"Portable Python runtime built at {out_dir} ({_dir_size_mb(out_dir):.1f} MB)")
    print(f"Smoke test: {proc.stdout.strip()}")


def _find_uv() -> str | None:
    cand = shutil.which("uv")
    if cand:
        return cand
    home = os.path.expanduser("~")
    for rel in (".local/bin/uv", ".cargo/bin/uv"):
        p = os.path.join(home, rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _ensure_standalone_python_linux(py_version: str, cache_root: str) -> tuple[str, str | None]:
    """Ensure a relocatable python-build-standalone CPython tree exists and return (tree_dir, uv_path)."""
    os.makedirs(cache_root, exist_ok=True)
    uv = _find_uv()
    if uv:
        print(f"Fetching relocatable CPython {py_version} via uv ({uv})...")
        subprocess.run(
            [uv, "python", "install", py_version, "--install-dir", cache_root],
            check=True,
        )
        # Find the real installation directory (uv may place a versioned symlink beside the full dir)
        matches = sorted(
            [
                os.path.realpath(os.path.join(cache_root, d))
                for d in os.listdir(cache_root)
                if d.startswith(f"cpython-{py_version}")
            ],
            reverse=True,
        )
        for m in matches:
            if os.path.isfile(os.path.join(m, "bin", "python3")):
                return m, uv
        raise RuntimeError(f"uv installed Python {py_version} into {cache_root}, but bin/python3 was not found")

    # Fallback without uv: download latest python-build-standalone install_only_stripped tarball from GitHub
    arch = platform.machine().lower()
    triple = "aarch64-unknown-linux-gnu" if arch in ("aarch64", "arm64") else "x86_64-unknown-linux-gnu"
    api_url = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
    print(f"Querying {api_url} for CPython {py_version} ({triple})...")
    req = urllib.request.Request(api_url, headers={"User-Agent": "modelator-packager/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    asset = None
    for a in rel.get("assets", []):
        name = a.get("name", "")
        if (
            name.startswith(f"cpython-{py_version}.")
            and triple in name
            and name.endswith("-install_only_stripped.tar.gz")
        ):
            asset = a
            break
    if not asset:
        raise RuntimeError(f"No python-build-standalone asset found for CPython {py_version} ({triple})")

    tar_path = os.path.join(cache_root, asset["name"])
    extract_dir = os.path.join(cache_root, asset["name"].replace(".tar.gz", ""))
    if not os.path.isfile(os.path.join(extract_dir, "python", "bin", "python3")):
        if not os.path.isfile(tar_path):
            print(f"Downloading {asset['name']}...")
            dl_req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "modelator-packager/1.0"})
            with urllib.request.urlopen(dl_req, timeout=180) as r, open(tar_path, "wb") as f:
                shutil.copyfileobj(r, f)
        if os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        os.makedirs(extract_dir, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir)
    return os.path.join(extract_dir, "python"), None


def _rm_path(p: str) -> None:
    if os.path.islink(p) or os.path.isfile(p):
        os.unlink(p)
    elif os.path.isdir(p):
        shutil.rmtree(p)


def build_linux_runtime(out_dir: str, req_file: str | None = None, py_version: str = "3.12") -> None:
    out_dir = os.path.abspath(out_dir)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not req_file:
        req_file = os.path.join(repo_root, "requirements.txt")
    req_file = os.path.abspath(req_file)
    if not os.path.isfile(req_file):
        raise RuntimeError(f"requirements.txt not found at {req_file}")

    cache_root = os.environ.get(
        "MODELATOR_STANDALONE_PY_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "modelator-standalone-py"),
    )
    src_py, uv = _ensure_standalone_python_linux(py_version, cache_root)
    print(f"Using standalone CPython tree: {src_py}")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    def _ignore_standalone(cur_dir: str, names: list[str]) -> list[str]:
        rel = os.path.relpath(cur_dir, src_py).replace("\\", "/")
        skip: list[str] = []
        for n in names:
            if n == "__pycache__" or n.endswith((".pyc", ".pyo", ".a")):
                skip.append(n)
            elif rel == "." and n in ("include", "share", "EXTERNALLY-MANAGED"):
                skip.append(n)
            elif rel == "lib" and (
                n == "pkgconfig"
                or n.startswith(("tcl", "tk", "itcl", "tdbc", "thread", "libtcl", "libtk"))
            ):
                skip.append(n)
            elif rel.startswith("lib/python3.") and "/" not in rel[4:] and (
                (n in STDLIB_SKIP_DIRS and n != "site-packages")
                or n.startswith("config-3.")
                or n == "EXTERNALLY-MANAGED"
            ):
                skip.append(n)
        return skip

    shutil.copytree(src_py, out_dir, symlinks=True, ignore=_ignore_standalone)

    py_bin = os.path.join(out_dir, "bin", "python3")
    if not os.path.exists(py_bin):
        raise RuntimeError(f"Expected {py_bin} after copying standalone Python")

    # Install requirements.txt (+ certifi for universal Linux CA verification) into the portable runtime
    print(f"Installing dependencies from {req_file} into portable runtime...")
    if uv:
        subprocess.run(
            [uv, "pip", "install", "--python", py_bin, "--break-system-packages", "-r", req_file, "certifi"],
            check=True,
        )
    else:
        subprocess.run(
            [py_bin, "-m", "pip", "install", "--no-cache-dir", "--break-system-packages", "-r", req_file, "certifi"],
            check=True,
        )

    # Prune build/dev/GUI bloat to keep the portable bundle lean and relocatable
    for top in ("include", "share", "EXTERNALLY-MANAGED"):
        _rm_path(os.path.join(out_dir, top))

    lib_dir = os.path.join(out_dir, "lib")
    if os.path.isdir(lib_dir):
        for pat in ("pkgconfig", "tcl*", "tk*", "itcl*", "tdbc*", "thread*", "libtcl*", "libtk*", "*.a"):
            for m in glob.glob(os.path.join(lib_dir, pat)):
                _rm_path(m)

    py_lib_dirs = sorted(glob.glob(os.path.join(lib_dir, "python3.*")))
    for pylib in py_lib_dirs:
        if not os.path.isdir(pylib):
            continue
        for skip in STDLIB_SKIP_DIRS:
            if skip != "site-packages":
                _rm_path(os.path.join(pylib, skip))
        for cfg_dir in glob.glob(os.path.join(pylib, "config-3.*")):
            _rm_path(cfg_dir)
        site_dir = os.path.join(pylib, "site-packages")
        if os.path.isdir(site_dir):
            for entry in list(os.scandir(site_dir)):
                low = entry.name.lower()
                if any(low == p or low.startswith(p + "-") or low.startswith(p + ".") for p in SITE_SKIP_PREFIXES):
                    _rm_path(entry.path)

    # Keep only the python binaries/symlinks in bin/ (strip wrapper scripts with build-host shebangs)
    bin_dir = os.path.join(out_dir, "bin")
    keep_bins = {"python", "python3", f"python{py_version}"}
    if os.path.isdir(bin_dir):
        for entry in list(os.scandir(bin_dir)):
            if entry.name not in keep_bins:
                _rm_path(entry.path)

    # Remove all __pycache__ / .pyc / .pyo
    for r, dirs, files in os.walk(out_dir, topdown=True):
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(r, d))
                dirs.remove(d)
        for fn in files:
            if fn.endswith((".pyc", ".pyo")):
                try:
                    os.unlink(os.path.join(r, fn))
                except OSError:
                    pass

    # Verify isolated import smoke test in a clean env (no PYTHONPATH, no user site, no host venv)
    clean_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": out_dir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    proc = subprocess.run([py_bin, "-I", "-u", "-c", SMOKE_SCRIPT], env=clean_env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Portable Linux Python smoke test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")

    print(f"Portable Linux Python runtime built at {out_dir} ({_dir_size_mb(out_dir):.1f} MB)")
    print(f"Smoke test: {proc.stdout.strip()}")


def build_runtime(out_dir: str, req_file: str | None = None, py_version: str = "3.12") -> None:
    if sys.platform == "win32":
        build_windows_runtime(out_dir)
    elif sys.platform.startswith("linux"):
        build_linux_runtime(out_dir, req_file=req_file, py_version=py_version)
    else:
        raise RuntimeError(f"Unsupported platform for portable Python packaging: {sys.platform}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", help="Destination directory for portable runtime (e.g. dist/ModelatorDesktop/runtime/python)")
    ap.add_argument("--requirements", default=None, help="Path to requirements.txt (Linux only; default: repo requirements.txt)")
    ap.add_argument("--python-version", default="3.12", help="CPython minor version to package on Linux (default: 3.12)")
    args = ap.parse_args()
    build_runtime(args.out_dir, req_file=args.requirements, py_version=args.python_version)


if __name__ == "__main__":
    main()
