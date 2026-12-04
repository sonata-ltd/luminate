//! Enable tests using path-only dev-dependencies in a workspace checkout.
//! Cargo excludes this script and those dependencies from the release package.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-cfg=workspace_reference_tests");
}
