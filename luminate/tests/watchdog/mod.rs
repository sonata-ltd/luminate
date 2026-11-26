//! A process-level timeout for the simulator tests (item 3, B4: a rare,
//! unreproduced spin of the sidebar tests under the wgpu simulator).
//!
//! Each guarded test arms a watchdog thread. If the test has not finished
//! within the limit, the watchdog writes diagnostics straight to the
//! process's stderr (past libtest's capture) and ends the process with a
//! failure:
//! - the test's name, the elapsed time and the redraw counter, read twice
//!   two seconds apart (a rising counter with no end is an endless redraw
//!   loop; a still counter with busy threads is a spin; still and idle is
//!   a wait);
//! - each thread's CPU time over the same two seconds (`/proc/self/task`);
//! - every thread's backtrace, when the process runs under `gdb` with
//!   `LUMINATE_TEST_UNDER_GDB=1` (`tools/stress-widgets.sh`): the watchdog
//!   interrupts itself and `gdb` prints them.
//!
//! The limit is `LUMINATE_TEST_TIMEOUT_SECS`, or [`DEFAULT_TIMEOUT`]: a
//! generous multiple of the slowest run measured under load (see
//! `docs/known-issues.md`). `LUMINATE_TEST_TIMING=1` prints each guarded
//! test's duration, which is how the limit was measured.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The limit per test when `LUMINATE_TEST_TIMEOUT_SECS` is not set.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// Redraw events the guarded tests have sent, all tests together.
static REDRAWS: AtomicU64 = AtomicU64::new(0);

/// Counts one redraw event: the progress counter the diagnostics read.
pub(crate) fn note_redraw() {
    let _ = REDRAWS.fetch_add(1, Ordering::Relaxed);
}

/// Arms the watchdog for the test `name` until the guard is dropped.
pub(crate) fn guard(name: &'static str) -> Guard {
    let limit = std::env::var("LUMINATE_TEST_TIMEOUT_SECS")
        .ok()
        .and_then(|secs| secs.parse::<f64>().ok())
        .map_or(DEFAULT_TIMEOUT, Duration::from_secs_f64);
    let (done, wait) = mpsc::channel::<()>();
    let start = Instant::now();
    let _ = std::thread::Builder::new()
        .name(format!("watchdog {name}"))
        .spawn(move || {
            if wait.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
                fire(name, start, limit);
            }
        });
    Guard {
        name,
        start,
        _done: done,
    }
}

/// Disarms the watchdog when dropped (the channel closes).
pub(crate) struct Guard {
    name: &'static str,
    start: Instant,
    _done: mpsc::Sender<()>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if std::env::var_os("LUMINATE_TEST_TIMING").is_some() {
            let line = format!(
                "timing {} {:.1} ms\n",
                self.name,
                self.start.elapsed().as_secs_f64() * 1e3
            );
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
    }
}

/// Each thread's name and CPU time (user + system, clock ticks).
fn thread_times() -> Vec<(String, String, u64)> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for task in tasks.flatten() {
        let id = task.file_name().to_string_lossy().into_owned();
        let Ok(stat) = std::fs::read_to_string(task.path().join("stat")) else {
            continue;
        };
        // `pid (comm) state …`: fields after the comm's closing paren.
        let Some(close) = stat.rfind(')') else {
            continue;
        };
        let comm = stat[stat.find('(').map_or(0, |o| o + 1)..close].to_owned();
        let fields: Vec<&str> = stat[close + 2..].split(' ').collect();
        let ticks = |i: usize| {
            fields
                .get(i)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0)
        };
        // utime and stime are fields 14 and 15; here, after the state at 0.
        out.push((
            id,
            format!("{comm} [{}]", fields.first().unwrap_or(&"?")),
            ticks(11) + ticks(12),
        ));
    }
    out
}

fn fire(name: &str, start: Instant, limit: Duration) {
    let _ = std::io::stderr().write_all(
        format!("\n=== watchdog: `{name}` timed out; sampling for two seconds\n").as_bytes(),
    );
    let mut report = String::new();
    let first = REDRAWS.load(Ordering::Relaxed);
    let before = thread_times();
    std::thread::sleep(Duration::from_secs(2));
    let second = REDRAWS.load(Ordering::Relaxed);
    let after = thread_times();
    let _ = write!(
        report,
        "\n=== watchdog: `{name}` still running after {:.1} s (limit {:.0} s)\n\
         redraws sent: {first}, two seconds later {second}\n\
         threads (id, name [state], CPU ticks over those two seconds):\n",
        start.elapsed().as_secs_f64(),
        limit.as_secs_f64()
    );
    for (id, label, ticks) in &after {
        let earlier = before
            .iter()
            .find(|(i, _, _)| i == id)
            .map_or(0, |(_, _, t)| *t);
        let _ = writeln!(report, "  {id} {label}: {}", ticks.saturating_sub(earlier));
    }
    let under_debugger = std::env::var_os("LUMINATE_TEST_UNDER_GDB").is_some();
    if under_debugger {
        report.push_str("=== watchdog: interrupting for the debugger's backtraces\n");
    } else {
        report.push_str(
            "(run under `gdb` with LUMINATE_TEST_UNDER_GDB=1, as tools/stress-widgets.sh \
             does, for every thread's backtrace)\n",
        );
    }
    report.push_str("=== watchdog: failing the run\n");
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(report.as_bytes());
    let _ = stderr.flush();
    drop(stderr);
    if under_debugger {
        // Stops the process in the debugger (Yama's ptrace scope keeps a
        // debugger this process starts from attaching to it, and the crate
        // forbids the `unsafe` a `prctl` would take), which prints every
        // thread's backtrace and ends the run.
        let _ = std::process::Command::new("kill")
            .args(["-INT", &std::process::id().to_string()])
            .status();
        std::thread::sleep(Duration::from_secs(30));
    }
    std::process::exit(101);
}
