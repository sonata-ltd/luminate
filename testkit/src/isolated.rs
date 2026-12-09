//! Tests that read or write process-wide state, each in a process of its
//! own.
//!
//! A few things are process-wide by design: the scene epoch (any scene
//! changing on any thread moves it), the application's filter quality
//! preference, `iced_animate`'s scale factor as the last screenshot set it.
//! A test that counts what one of them caused would see the work of tests
//! running beside it on other threads of the same harness (libtest runs a
//! binary's tests on threads). nextest already runs every test in a process
//! of its own; under `cargo test`, [`run`] re-runs the test alone in a child
//! process of the harness, so the result is the same under both runners.

use std::process::Command;

/// Set in the child process [`run`] starts.
const CHILD: &str = "LUMINATE_TEST_ISOLATED";

/// Whether this process runs one test only: a child [`run`] started, or
/// nextest (one process per test).
pub fn in_own_process() -> bool {
    std::env::var_os(CHILD).is_some()
        || std::env::var("NEXTEST_EXECUTION_MODE").is_ok_and(|mode| mode == "process-per-test")
}

/// Runs `body` in a process that runs no other test: here when this
/// process is one already ([`in_own_process`]), else in a child process of
/// this harness that runs this test alone (its name is its thread's, as
/// libtest names a test's thread).
///
/// # Panics
/// If `body` panics, or the child fails.
pub fn run(body: impl FnOnce()) {
    if in_own_process() {
        body();
        return;
    }
    let thread = std::thread::current();
    let name = thread
        .name()
        .filter(|name| *name != "main")
        .expect("isolated::run is called from a libtest test thread");
    let output = Command::new(std::env::current_exe().expect("the test binary"))
        .args([
            "--exact",
            name,
            "--include-ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("the test binary runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{name} failed in its own process ({}):\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("1 passed"),
        "{name} did not run in its own process:\n{stdout}"
    );
}
