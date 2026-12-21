//! Native desktop host integration (Windows & Linux) for the Whizzfer desktop application:
//! - Locates & spawns the bundled Python UI/API server (`server/ui_server.py`) attached to a
//!   Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) on Windows or a dedicated process
//!   group + `PR_SET_PDEATHSIG(SIGTERM)` on Linux so all child processes (including CUDA engine
//!   workers) terminate cleanly when the desktop app closes.
//! - Native folder & file pickers (`rfd` on Windows/macOS; `zenity`/`kdialog`/`yad` on Linux),
//!   drive free-space queries, clipboard copy, and file manager / browser open helpers.

use nsh_core::prelude::*;
use serde::Serialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn whizzfer_bonjour_start() -> std::os::raw::c_int;
    fn whizzfer_bonjour_poll_json() -> *mut std::os::raw::c_char;
    fn whizzfer_bonjour_free_str(ptr: *mut std::os::raw::c_char);
}

#[native_module("whizzfer-native")]
fn native(registry: &mut Registry) {
    registry.module::<ServerHost>();
}

struct ManagedServer {
    child: Child,
    port: u32,
    root: String,
    python: String,
    bundled: bool,
    #[cfg(windows)]
    job_handle: isize,
}

impl ManagedServer {
    fn terminate(&mut self) {
        #[cfg(windows)]
        {
            if self.job_handle != 0 {
                unsafe {
                    windows_sys::Win32::System::JobObjects::TerminateJobObject(
                        self.job_handle as windows_sys::Win32::Foundation::HANDLE,
                        0,
                    );
                    windows_sys::Win32::Foundation::CloseHandle(
                        self.job_handle as windows_sys::Win32::Foundation::HANDLE,
                    );
                }
                self.job_handle = 0;
            }
        }
        #[cfg(unix)]
        {
            let pgid = self.child.id() as libc::pid_t;
            if pgid > 0 {
                unsafe {
                    libc::kill(-pgid, libc::SIGTERM);
                }
                for _ in 0..20 {
                    if !matches!(self.child.try_wait(), Ok(None)) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        self.terminate();
    }
}

struct HostState {
    server: Option<ManagedServer>,
    external_port: Option<u32>,
    logs: Arc<Mutex<VecDeque<String>>>,
}

fn state() -> &'static Mutex<HostState> {
    static STATE: OnceLock<Mutex<HostState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(HostState {
            server: None,
            external_port: None,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(256))),
        })
    })
}

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, line: String) {
    if let Ok(mut q) = logs.lock() {
        if q.len() >= 250 {
            q.pop_front();
        }
        q.push_back(line);
    }
}

fn port_open(port: u32) -> bool {
    if port == 0 || port > 65535 {
        return false;
    }
    let addr: SocketAddr = ([127, 0, 0, 1], port as u16).into();
    TcpStream::connect_timeout(&addr, Duration::from_millis(180)).is_ok()
}

fn find_server_layout() -> Option<(PathBuf, PathBuf, bool)> {
    // 1. Explicit WHIZZFER_ROOT override
    if let Ok(env_root) = std::env::var("WHIZZFER_ROOT") {
        let r = PathBuf::from(env_root);
        if let Some((py, bundled)) = find_python_in(&r) {
            if r.join("server").join("ui_server.py").exists() {
                return Some((r, py, bundled));
            }
        }
    }

    // 2. Portable bundle next to current_exe() (including macOS .app/Contents/Resources and parent dirs in dev builds)
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..6 {
            if let Some(dir) = cur {
                candidates.push(dir.clone());
                let res_dir = dir.join("Resources");
                if res_dir.is_dir() {
                    candidates.push(res_dir);
                }
                cur = dir.parent().map(Path::to_path_buf);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        for _ in 0..5 {
            if let Some(dir) = cur {
                candidates.push(dir.clone());
                cur = dir.parent().map(Path::to_path_buf);
            }
        }
    }
    // Common repo path fallback for dev runs
    #[cfg(windows)]
    {
        candidates.push(PathBuf::from(r"D:\Repos\whizzfer"));
        candidates.push(PathBuf::from(r"D:\Repos\modelator"));
    }

    for root in candidates {
        if root.join("server").join("ui_server.py").exists() {
            if let Some((py, bundled)) = find_python_in(&root) {
                return Some((root, py, bundled));
            }
        }
    }
    None
}

fn resolve_config_path(root: &Path) -> PathBuf {
    if let Ok(env_cfg) = std::env::var("WHIZZFER_CONFIG") {
        if !env_cfg.trim().is_empty() {
            return PathBuf::from(env_cfg);
        }
    }
    let local = root.join("whizzfer.json");
    if !root.join(".installed").exists() {
        if local.exists() {
            if std::fs::OpenOptions::new().write(true).open(&local).is_ok() {
                return local;
            }
        } else {
            let probe = root.join(".whizzfer_write_probe");
            if std::fs::write(&probe, b"").is_ok() {
                let _ = std::fs::remove_file(&probe);
                return local;
            }
        }
    }
    // Installed in a read-only location: store config in per-user app data dir
    #[cfg(windows)]
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        let dir = PathBuf::from(la).join("Whizzfer");
        let _ = std::fs::create_dir_all(&dir);
        return dir.join("whizzfer.json");
    }
    #[cfg(not(windows))]
    {
        let base = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".config")));
        if let Some(b) = base {
            let dir = b.join("whizzfer");
            let _ = std::fs::create_dir_all(&dir);
            return dir.join("whizzfer.json");
        }
    }
    local
}

fn find_python_in(root: &Path) -> Option<(PathBuf, bool)> {
    #[cfg(windows)]
    {
        // Portable bundled Python runtime first
        let portable = root.join("runtime").join("python").join("python.exe");
        if portable.exists() {
            return Some((portable, true));
        }
        if let Ok(env_py) = std::env::var("WHIZZFER_PY") {
            let p = PathBuf::from(env_py);
            if p.is_file() {
                return Some((p, false));
            }
        }
        // Repo .venv next
        let venv = root.join(".venv").join("Scripts").join("python.exe");
        if venv.exists() {
            return Some((venv, false));
        }
        if let Ok(ve) = std::env::var("VIRTUAL_ENV") {
            let p = PathBuf::from(ve).join("Scripts").join("python.exe");
            if p.is_file() {
                return Some((p, false));
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        // Portable bundled standalone Python runtime first
        let portable = root.join("runtime").join("python").join("bin").join("python3");
        if portable.exists() {
            return Some((portable, true));
        }
        if let Ok(env_py) = std::env::var("WHIZZFER_PY") {
            let p = PathBuf::from(env_py);
            if p.is_file() {
                return Some((p, false));
            }
        }
        // Repo .venv next
        let venv = root.join(".venv").join("bin").join("python3");
        if venv.exists() {
            return Some((venv, false));
        }
        if let Ok(ve) = std::env::var("VIRTUAL_ENV") {
            let p = PathBuf::from(ve).join("bin").join("python3");
            if p.is_file() {
                return Some((p, false));
            }
        }
        // System python3 on PATH as fallback
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let cand = dir.join("python3");
                if cand.is_file() {
                    return Some((cand, false));
                }
            }
        }
        None
    }
}

#[cfg(windows)]
fn attach_kill_on_close_job(child: &Child) -> isize {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            CloseHandle(job);
            return 0;
        }
        let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if AssignProcessToJobObject(job, proc_handle) == 0 {
            CloseHandle(job);
            return 0;
        }
        job as isize
    }
}

#[derive(Serialize)]
struct StartResult {
    ok: bool,
    url: String,
    port: u32,
    external: bool,
    bundled: bool,
    pid: u32,
    root: String,
    python: String,
    error: String,
}

#[derive(Serialize)]
struct StatusResult {
    running: bool,
    external: bool,
    bundled: bool,
    port: u32,
    pid: u32,
    root: String,
    python: String,
    logs: Vec<String>,
}

/// Native server supervisor and Windows desktop OS integration.
#[module]
pub struct ServerHost;

#[module]
impl ServerHost {
    /// Starts the bundled Whizzfer server (or attaches if already listening on `ui_port`).
    /// Returns JSON `{ ok, url, port, external, bundled, pid, root, python, error }`.
    pub fn start_bundled_server(ui_port: u32) -> String {
        // 0 = default: WHIZZFER_UI_PORT (dev override, e.g. a fake-engine demo server) or 8093.
        let port = if ui_port == 0 {
            std::env::var("WHIZZFER_UI_PORT").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(8093)
        } else {
            ui_port
        };
        let url = format!("http://127.0.0.1:{port}");
        let mut st = match state().lock() {
            Ok(g) => g,
            Err(_) => {
                return serde_json::to_string(&StartResult {
                    ok: false, url, port, external: false, bundled: false, pid: 0,
                    root: String::new(), python: String::new(),
                    error: "internal lock error".into(),
                })
                .unwrap_or_default();
            }
        };

        // Already managed & alive?
        if let Some(ref mut srv) = st.server {
            if matches!(srv.child.try_wait(), Ok(None)) {
                return serde_json::to_string(&StartResult {
                    ok: true, url: format!("http://127.0.0.1:{}", srv.port), port: srv.port,
                    external: false, bundled: srv.bundled, pid: srv.child.id(),
                    root: srv.root.clone(), python: srv.python.clone(), error: String::new(),
                })
                .unwrap_or_default();
            }
            st.server = None;
        }

        // External server already listening on that port?
        if port_open(port) {
            st.external_port = Some(port);
            push_log(&st.logs, format!("[host] attached to running server at {url}"));
            return serde_json::to_string(&StartResult {
                ok: true, url, port, external: true, bundled: false, pid: 0,
                root: String::new(), python: String::new(), error: String::new(),
            })
            .unwrap_or_default();
        }

        let Some((root, python, bundled)) = find_server_layout() else {
            let err = "Could not locate bundled server/ui_server.py and Python runtime.".to_owned();
            push_log(&st.logs, format!("[host] ERROR: {err}"));
            return serde_json::to_string(&StartResult {
                ok: false, url, port, external: false, bundled: false, pid: 0,
                root: String::new(), python: String::new(), error: err,
            })
            .unwrap_or_default();
        };

        let script = root.join("server").join("ui_server.py");
        let config_path = resolve_config_path(&root);
        let mut cmd = Command::new(&python);
        if bundled {
            cmd.arg("-I");
        } else {
            cmd.arg("-s");
        }
        cmd.arg("-u")
            .arg(&script)
            .arg("--port")
            .arg(port.to_string())
            .arg("--no-load")
            .current_dir(&root)
            .env("PYTHONUNBUFFERED", "1")
            .env("WHIZZFER_CONFIG", &config_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                #[cfg(target_os = "linux")]
                {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                }
                Ok(())
            });
        }

        match cmd.spawn() {
            Ok(mut child) => {
                let pid = child.id();
                #[cfg(windows)]
                let job_handle = attach_kill_on_close_job(&child);

                let logs_out = Arc::clone(&st.logs);
                if let Some(stdout) = child.stdout.take() {
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            push_log(&logs_out, line);
                        }
                    });
                }
                let logs_err = Arc::clone(&st.logs);
                if let Some(stderr) = child.stderr.take() {
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            push_log(&logs_err, format!("[stderr] {line}"));
                        }
                    });
                }

                let root_s = root.to_string_lossy().to_string();
                let py_s = python.to_string_lossy().to_string();
                push_log(
                    &st.logs,
                    format!(
                        "[host] started {} server pid={pid} on {url} (root={root_s})",
                        if bundled { "bundled" } else { "repo" }
                    ),
                );
                st.server = Some(ManagedServer {
                    child,
                    port,
                    root: root_s.clone(),
                    python: py_s.clone(),
                    bundled,
                    #[cfg(windows)]
                    job_handle,
                });
                st.external_port = None;

                // Wait briefly for the HTTP port to come up (up to 6 s)
                drop(st);
                for _ in 0..60 {
                    if port_open(port) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }

                serde_json::to_string(&StartResult {
                    ok: true, url, port, external: false, bundled, pid,
                    root: root_s, python: py_s, error: String::new(),
                })
                .unwrap_or_default()
            }
            Err(e) => {
                let err = format!("failed to spawn {}: {e}", python.display());
                push_log(&st.logs, format!("[host] ERROR: {err}"));
                serde_json::to_string(&StartResult {
                    ok: false, url, port, external: false, bundled, pid: 0,
                    root: root.to_string_lossy().to_string(),
                    python: python.to_string_lossy().to_string(),
                    error: err,
                })
                .unwrap_or_default()
            }
        }
    }

    /// Stops the managed bundled server and all of its child engine processes.
    pub fn stop_bundled_server() -> bool {
        if let Ok(mut st) = state().lock() {
            if let Some(mut srv) = st.server.take() {
                push_log(&st.logs, format!("[host] stopping server pid={}", srv.child.id()));
                srv.terminate();
                return true;
            }
        }
        false
    }

    /// Returns JSON `{ running, external, bundled, port, pid, root, python, logs }`.
    pub fn server_status() -> String {
        if let Ok(mut st) = state().lock() {
            let logs: Vec<String> = st
                .logs
                .lock()
                .map(|q| q.iter().cloned().collect())
                .unwrap_or_default();
            if let Some(ref mut srv) = st.server {
                let alive = matches!(srv.child.try_wait(), Ok(None));
                let res = StatusResult {
                    running: alive,
                    external: false,
                    bundled: srv.bundled,
                    port: srv.port,
                    pid: srv.child.id(),
                    root: srv.root.clone(),
                    python: srv.python.clone(),
                    logs,
                };
                if !alive {
                    st.server = None;
                }
                return serde_json::to_string(&res).unwrap_or_default();
            }
            let ext = st.external_port.unwrap_or(0);
            let res = StatusResult {
                running: ext > 0 && port_open(ext),
                external: ext > 0,
                bundled: false,
                port: ext,
                pid: 0,
                root: String::new(),
                python: String::new(),
                logs,
            };
            return serde_json::to_string(&res).unwrap_or_default();
        }
        "{}".to_owned()
    }

    /// Opens the native folder picker dialog. Returns the selected path or `""` if cancelled.
    pub fn pick_folder(title: String, initial_dir: String) -> String {
        #[cfg(not(target_os = "linux"))]
        {
            let mut dlg = rfd::FileDialog::new();
            if !title.is_empty() {
                dlg = dlg.set_title(&title);
            }
            if !initial_dir.is_empty() && Path::new(&initial_dir).is_dir() {
                dlg = dlg.set_directory(&initial_dir);
            }
            dlg.pick_folder()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        }
        #[cfg(target_os = "linux")]
        {
            let start_dir = if !initial_dir.is_empty() && Path::new(&initial_dir).is_dir() {
                Some(initial_dir)
            } else {
                None
            };
            for prog in ["zenity", "yad"] {
                let mut cmd = Command::new(prog);
                cmd.args(["--file-selection", "--directory"]);
                if !title.is_empty() {
                    cmd.arg(format!("--title={title}"));
                }
                if let Some(ref d) = start_dir {
                    let with_slash = if d.ends_with('/') { d.clone() } else { format!("{d}/") };
                    cmd.arg(format!("--filename={with_slash}"));
                }
                if let Ok(out) = cmd.stderr(Stdio::null()).output() {
                    return if out.status.success() {
                        String::from_utf8_lossy(&out.stdout)
                            .trim_end_matches(&['\r', '\n'][..])
                            .to_owned()
                    } else {
                        String::new()
                    };
                }
            }
            let mut cmd = Command::new("kdialog");
            cmd.arg("--getexistingdirectory");
            cmd.arg(start_dir.as_deref().unwrap_or("."));
            if !title.is_empty() {
                cmd.args(["--title", &title]);
            }
            if let Ok(out) = cmd.stderr(Stdio::null()).output() {
                if out.status.success() {
                    return String::from_utf8_lossy(&out.stdout)
                        .trim_end_matches(&['\r', '\n'][..])
                        .to_owned();
                }
            }
            String::new()
        }
    }

    /// Opens the native file picker dialog. `exts` is comma-separated (e.g. `"gguf,gguf_file"`).
    pub fn pick_file(title: String, initial_dir: String, filter_name: String, exts: String) -> String {
        #[cfg(not(target_os = "linux"))]
        {
            let mut dlg = rfd::FileDialog::new();
            if !title.is_empty() {
                dlg = dlg.set_title(&title);
            }
            if !initial_dir.is_empty() {
                let p = Path::new(&initial_dir);
                if p.is_dir() {
                    dlg = dlg.set_directory(p);
                } else if let Some(parent) = p.parent() {
                    if parent.is_dir() {
                        dlg = dlg.set_directory(parent);
                    }
                }
            }
            let ext_list: Vec<&str> = exts
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if !ext_list.is_empty() {
                let label = if filter_name.is_empty() { "Files" } else { &filter_name };
                dlg = dlg.add_filter(label, &ext_list);
            }
            dlg.pick_file()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        }
        #[cfg(target_os = "linux")]
        {
            let start_dir: Option<String> = if !initial_dir.is_empty() {
                let p = Path::new(&initial_dir);
                if p.is_dir() {
                    Some(p.to_string_lossy().to_string())
                } else {
                    p.parent()
                        .filter(|par| par.is_dir())
                        .map(|par| par.to_string_lossy().to_string())
                }
            } else {
                None
            };
            let ext_list: Vec<&str> = exts
                .split(',')
                .map(|s| s.trim().trim_start_matches('.'))
                .filter(|s| !s.is_empty())
                .collect();
            let label = if filter_name.is_empty() { "Files" } else { &filter_name };

            for prog in ["zenity", "yad"] {
                let mut cmd = Command::new(prog);
                cmd.arg("--file-selection");
                if !title.is_empty() {
                    cmd.arg(format!("--title={title}"));
                }
                if let Some(ref d) = start_dir {
                    let with_slash = if d.ends_with('/') { d.clone() } else { format!("{d}/") };
                    cmd.arg(format!("--filename={with_slash}"));
                }
                if !ext_list.is_empty() {
                    let pats: Vec<String> = ext_list.iter().map(|e| format!("*.{e}")).collect();
                    cmd.arg(format!("--file-filter={label} | {}", pats.join(" ")));
                    cmd.arg("--file-filter=All files | *");
                }
                if let Ok(out) = cmd.stderr(Stdio::null()).output() {
                    return if out.status.success() {
                        String::from_utf8_lossy(&out.stdout)
                            .trim_end_matches(&['\r', '\n'][..])
                            .to_owned()
                    } else {
                        String::new()
                    };
                }
            }
            let mut cmd = Command::new("kdialog");
            cmd.arg("--getopenfilename");
            cmd.arg(start_dir.as_deref().unwrap_or("."));
            if !ext_list.is_empty() {
                let pats: Vec<String> = ext_list.iter().map(|e| format!("*.{e}")).collect();
                cmd.arg(format!("{label} ({})", pats.join(" ")));
            }
            if !title.is_empty() {
                cmd.args(["--title", &title]);
            }
            if let Ok(out) = cmd.stderr(Stdio::null()).output() {
                if out.status.success() {
                    return String::from_utf8_lossy(&out.stdout)
                        .trim_end_matches(&['\r', '\n'][..])
                        .to_owned();
                }
            }
            String::new()
        }
    }

    /// Copies UTF-8 text to the Windows clipboard.
    pub fn copy_text(text: String) -> bool {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::DataExchange::{
                CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
            };
            use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
            const CF_UNICODETEXT: u32 = 13;
            let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
            let bytes = wide.len() * 2;
            unsafe {
                if OpenClipboard(std::ptr::null_mut()) == 0 {
                    return false;
                }
                EmptyClipboard();
                let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes);
                if hmem.is_null() {
                    CloseClipboard();
                    return false;
                }
                let ptr = GlobalLock(hmem) as *mut u16;
                if !ptr.is_null() {
                    std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
                    GlobalUnlock(hmem);
                    let ok = !SetClipboardData(CF_UNICODETEXT, hmem).is_null();
                    CloseClipboard();
                    return ok;
                }
                CloseClipboard();
                false
            }
        }
        #[cfg(target_os = "macos")]
        {
            use std::io::Write;
            if let Ok(mut child) = Command::new("pbcopy")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if matches!(child.wait(), Ok(s) if s.success()) {
                    return true;
                }
            }
            false
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use std::io::Write;
            let tools: &[(&str, &[&str])] = &[
                ("wl-copy", &[]),
                ("xclip", &["-selection", "clipboard"]),
                ("xsel", &["--clipboard", "--input"]),
                ("pbcopy", &[]),
            ];
            for (prog, args) in tools {
                if let Ok(mut child) = Command::new(prog)
                    .args(*args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(text.as_bytes());
                    }
                    if matches!(child.wait(), Ok(s) if s.success()) {
                        return true;
                    }
                }
            }
            false
        }
    }

    /// Opens a directory (or parent of a file) in the system file manager.
    pub fn open_folder(path: String) -> bool {
        let p = Path::new(&path);
        let dir = if p.is_file() {
            p.parent().unwrap_or(p)
        } else {
            p
        };
        if !dir.exists() {
            return false;
        }
        #[cfg(windows)]
        {
            Command::new("explorer.exe").arg(dir).spawn().is_ok()
        }
        #[cfg(target_os = "macos")]
        {
            Command::new("open").arg(dir).spawn().is_ok()
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            Command::new("xdg-open")
                .arg(dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
        }
    }

    /// Opens an http(s) URL in the system default browser.
    pub fn open_url(url: String) -> bool {
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return false;
        }
        #[cfg(windows)]
        {
            let mut cmd = Command::new("cmd");
            cmd.args(["/C", "start", "", &url]);
            cmd.creation_flags(0x0800_0000);
            cmd.spawn().is_ok()
        }
        #[cfg(target_os = "macos")]
        {
            Command::new("open").arg(&url).spawn().is_ok()
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            Command::new("xdg-open")
                .arg(&url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
        }
    }

    /// Returns free disk space in gigabytes for the drive/mount containing `path` (or -1.0 if unknown).
    pub fn drive_free_gb(path: String) -> f64 {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
            let mut target = PathBuf::from(&path);
            while !target.exists() {
                if !target.pop() {
                    break;
                }
            }
            let s = if target.as_os_str().is_empty() {
                path
            } else {
                target.to_string_lossy().to_string()
            };
            let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
            let mut avail: u64 = 0;
            let mut total: u64 = 0;
            let mut free: u64 = 0;
            let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
            if ok != 0 {
                return (avail as f64) / (1024.0 * 1024.0 * 1024.0);
            }
            -1.0
        }
        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            let mut target = PathBuf::from(&path);
            while !target.exists() {
                if !target.pop() {
                    break;
                }
            }
            let target = if target.as_os_str().is_empty() {
                PathBuf::from("/")
            } else {
                target
            };
            let Ok(cstr) = CString::new(target.as_os_str().as_bytes()) else {
                return -1.0;
            };
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(cstr.as_ptr(), &mut st) } == 0 {
                let bytes = (st.f_bavail as f64) * (st.f_frsize as f64);
                return bytes / (1024.0 * 1024.0 * 1024.0);
            }
            -1.0
        }
    }

    /// Returns the host OS name ("macos", "windows", "linux").
    pub fn os_name() -> String {
        std::env::consts::OS.to_owned()
    }

    /// Starts native macOS Bonjour (`NWBrowser`) discovery for `_whizzfer._tcp` peers.
    /// Returns JSON `{ ok, supported, error? }`.
    pub fn start_bonjour_scan() -> String {
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe { whizzfer_bonjour_start() };
            if rc != 0 {
                r#"{"ok":true,"supported":true}"#.to_owned()
            } else {
                r#"{"ok":false,"supported":true,"error":"Failed to start NWBrowser"}"#.to_owned()
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            r#"{"ok":false,"supported":false,"denied":false,"peers":[],"error":"NWBrowser Bonjour discovery is only available on macOS"}"#.to_owned()
        }
    }

    /// Polls discovered `_whizzfer._tcp` peers and macOS Local Network Privacy denial status.
    /// Returns JSON `{ ok, supported, running?, denied, peers, error? }`.
    pub fn poll_bonjour_peers() -> String {
        #[cfg(target_os = "macos")]
        {
            unsafe {
                let ptr = whizzfer_bonjour_poll_json();
                if ptr.is_null() {
                    return r#"{"ok":false,"supported":true,"denied":false,"peers":[],"error":"null response"}"#.to_owned();
                }
                let out = std::ffi::CStr::from_ptr(ptr)
                    .to_string_lossy()
                    .into_owned();
                whizzfer_bonjour_free_str(ptr);
                out
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            r#"{"ok":false,"supported":false,"denied":false,"peers":[]}"#.to_owned()
        }
    }

    /// Opens macOS System Settings -> Privacy & Security -> Local Network (no-op on other OSes).
    pub fn open_local_network_settings() -> String {
        #[cfg(target_os = "macos")]
        {
            match Command::new("open")
                .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_LocalNetwork")
                .spawn()
            {
                Ok(_) => r#"{"ok":true,"supported":true}"#.to_owned(),
                Err(e) => serde_json::json!({
                    "ok": false,
                    "supported": true,
                    "error": format!("failed to open System Settings: {e}"),
                })
                .to_string(),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            r#"{"ok":false,"supported":false}"#.to_owned()
        }
    }

    /// Suggests a sensible default destination folder for model downloads.
    pub fn default_models_dir() -> String {
        #[cfg(windows)]
        {
            for cand in [r"F:\LLM", r"E:\LLM", r"D:\LLM"] {
                if Path::new(cand).is_dir() {
                    return cand.to_owned();
                }
            }
            // Pick drive with most free space among D, E, F, C
            let mut best_drive = String::new();
            let mut best_gb = -1.0f64;
            for d in ["E:\\", "F:\\", "D:\\", "C:\\"] {
                let gb = Self::drive_free_gb(d.to_owned());
                if gb > best_gb {
                    best_gb = gb;
                    best_drive = format!("{d}Models");
                }
            }
            if !best_drive.is_empty() {
                return best_drive;
            }
            std::env::var("USERPROFILE")
                .map(|u| format!(r"{u}\Models"))
                .unwrap_or_else(|_| r"C:\Models".to_owned())
        }
        #[cfg(not(windows))]
        {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
            for cand in [format!("{home}/LLM"), format!("{home}/Models"), "/models".to_owned()] {
                if Path::new(&cand).is_dir() {
                    return cand;
                }
            }
            format!("{home}/Models")
        }
    }
}
