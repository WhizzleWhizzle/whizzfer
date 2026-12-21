use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    println!("cargo:rerun-if-changed=src/macos_bonjour.m");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("macos_bonjour.o");
    let lib_path = out_dir.join("libwhizzfer_macos_bonjour.a");

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86_64") => "x86_64",
        _ => "",
    };

    let mut clang = Command::new("clang");
    clang.args([
        "-c",
        "-fobjc-arc",
        "-O2",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "src/macos_bonjour.m",
        "-o",
    ]);
    clang.arg(&obj_path);
    if !arch.is_empty() {
        clang.args(["-arch", arch]);
    }

    let status = clang
        .status()
        .expect("failed to invoke clang for src/macos_bonjour.m");
    assert!(
        status.success(),
        "clang failed compiling src/macos_bonjour.m with status {status}"
    );

    let ar_status = Command::new("ar")
        .arg("crs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libwhizzfer_macos_bonjour.a");
    assert!(
        ar_status.success(),
        "ar failed archiving libwhizzfer_macos_bonjour.a with status {ar_status}"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=whizzfer_macos_bonjour");
    println!("cargo:rustc-link-lib=framework=Network");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
