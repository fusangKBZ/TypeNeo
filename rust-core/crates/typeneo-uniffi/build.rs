use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let contract_udl = manifest_dir.join("../../../contracts/rust_ime_core.udl");
    let local_udl = manifest_dir.join("src/rust_ime_core.udl");

    println!("cargo:rerun-if-changed={}", contract_udl.display());

    let src = fs::read(&contract_udl).expect("failed to read contracts/rust_ime_core.udl");
    let needs_write = fs::read(&local_udl).map(|existing| existing != src).unwrap_or(true);
    if needs_write {
        fs::write(&local_udl, src).expect("failed to sync src/rust_ime_core.udl");
    }

    uniffi::generate_scaffolding("src/rust_ime_core.udl").unwrap();
}
