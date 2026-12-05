//! The cross-process GPU budget (`testing::gpu_permit`): device slots and
//! memory units are shared between processes, and a killed holder's come
//! back. Runs child processes of this binary (the `child` test, which does
//! nothing unless told to) in a directory of their own, so it neither takes
//! nor waits for the machine's permits, and needs no GPU.
//!
//! `count_devices` (ignored, and inert unless `LUMINATE_GPU_COUNT` is set)
//! measures how many headless renderers the GPU holds at once.
#![cfg(feature = "wgpu")]

use std::io::{BufRead as _, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use iced_texture_cache::testing::gpu_permit;

/// In a child: takes a permit (`LUMINATE_GPU_DEVICE_MIB` MiB of it) and,
/// as told, holds it until killed or reports that none came within the
/// timeout.
#[test]
fn child() {
    let Ok(role) = std::env::var("LUMINATE_GPU_PERMIT_CHILD") else {
        return;
    };
    if role == "disabled" {
        assert!(gpu_permit::acquire().slot().is_none());
        return;
    }
    if role == "unavailable" {
        use iced::advanced::renderer::Headless;
        let renderer = iced_test::futures::futures::executor::block_on(
            <iced_texture_cache::Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ),
        );
        assert!(renderer.is_none());
        return;
    }
    let permit = gpu_permit::acquire();
    println!("held slot {:?} units {}", permit.slot(), permit.units());
    if role == "nested" {
        // A second renderer while the first is held, once another process
        // has started gathering what is left.
        std::thread::sleep(Duration::from_millis(1500));
        let second = gpu_permit::acquire_mib(gpu_permit::UNIT_MIB);
        println!("second slot {:?}", second.slot());
    }
    if role == "hold" {
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }
}

/// With a regular file as the directory, any attempt to create a permit
/// must fail on every platform, even if the test runs as root.
#[test]
fn an_unusable_pool_is_ignored_by_default_and_fails_headless_creation_when_enabled() {
    let exe = std::env::current_exe().expect("the test binary");
    for role in ["disabled", "unavailable"] {
        let mut child = Command::new(&exe);
        child
            .args(["--exact", "child"])
            .env("LUMINATE_GPU_PERMIT_CHILD", role)
            .env("LUMINATE_GPU_PERMIT_DIR", &exe)
            .env_remove("XDG_RUNTIME_DIR");
        if role == "disabled" {
            child
                .env_remove("LUMINATE_GPU_PERMITS")
                .env("LUMINATE_GPU_DEVICE_MIB", "unused");
        } else {
            child.env("LUMINATE_GPU_PERMITS", "on");
        }
        let output = child.output().expect("the test binary runs");
        assert!(
            output.status.success(),
            "{role}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

/// A child of this binary in `dir`, under a budget of `slots` devices and
/// four memory units, asking for `mib` MiB.
fn spawn(dir: &Path, role: &str, slots: u32, mib: u64) -> Child {
    Command::new(std::env::current_exe().expect("the test binary"))
        .args(["--exact", "child", "--nocapture", "--test-threads=1"])
        .env("LUMINATE_GPU_PERMIT_CHILD", role)
        .env("LUMINATE_GPU_PERMIT_DIR", dir)
        .env("LUMINATE_GPU_PERMITS", slots.to_string())
        .env(
            "LUMINATE_GPU_VRAM_MIB",
            (4 * gpu_permit::UNIT_MIB).to_string(),
        )
        .env("LUMINATE_GPU_DEVICE_MIB", mib.to_string())
        .env(
            "LUMINATE_GPU_PERMIT_TIMEOUT",
            if role == "try" { "1" } else { "60" },
        )
        .env("LUMINATE_GPU_PERMIT_WINDOW_MS", "300")
        .env_remove("LUMINATE_GPU_PERMIT_LOG")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("the test binary runs")
}

/// Waits until a holding child says it holds its permit.
fn wait_held(child: &mut Child) {
    let stdout = child.stdout.take().expect("piped");
    // libtest prints `test child ... ` before the child's own line.
    let held = BufReader::new(stdout)
        .lines()
        .map_while(Result::ok)
        .any(|line| line.contains("held slot Some("));
    assert!(held, "the holder took a permit");
}

/// Whether a child that only takes a permit of `mib` MiB (and gives up
/// after a second) got one.
fn one_is_free(dir: &Path, slots: u32, mib: u64) -> bool {
    spawn(dir, "try", slots, mib)
        .wait()
        .expect("the child ran")
        .success()
}

fn fresh_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "luminate-gpu-permits-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn kill(mut child: Child) {
    // SIGKILL: no destructor runs; the kernel drops the locks with the
    // process.
    child.kill().expect("the holder is killed");
    let _ = child.wait();
}

#[test]
fn permits_are_shared_between_processes_and_a_killed_holders_come_back() {
    let dir = fresh_dir("devices");
    let unit = gpu_permit::UNIT_MIB;

    assert!(one_is_free(&dir, 2, unit), "two permits, none held");
    let mut first = spawn(&dir, "hold", 2, unit);
    wait_held(&mut first);
    let mut second = spawn(&dir, "hold", 2, unit);
    wait_held(&mut second);
    assert!(
        !one_is_free(&dir, 2, unit),
        "both permits are held by other processes"
    );

    kill(first);
    assert!(
        one_is_free(&dir, 2, unit),
        "the killed holder's permit came back"
    );

    kill(second);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn memory_is_budgeted_across_processes_and_a_killed_holders_comes_back() {
    let dir = fresh_dir("memory");
    let unit = gpu_permit::UNIT_MIB;

    // Four units of memory, device slots to spare.
    let mut heavy = spawn(&dir, "hold", 8, 3 * unit);
    wait_held(&mut heavy);
    assert!(
        !one_is_free(&dir, 8, 2 * unit),
        "two units do not fit beside three"
    );
    assert!(one_is_free(&dir, 8, unit), "one does");
    assert!(
        one_is_free(&dir, 8, 1),
        "less than a unit takes a whole one, which fits"
    );

    kill(heavy);
    assert!(
        one_is_free(&dir, 8, 4 * unit),
        "the killed holder's units came back"
    );
    assert!(
        one_is_free(&dir, 8, 100 * unit),
        "more than the budget takes all of it, and runs alone"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A process holding one renderer asks for another while a second process
/// gathers all memory: the second gives back its part after its window, so
/// neither waits for the other for good.
#[test]
fn a_nested_request_is_not_stuck_behind_a_gatherer() {
    let dir = fresh_dir("nested");
    let unit = gpu_permit::UNIT_MIB;
    let started = std::time::Instant::now();

    let mut nested = spawn(&dir, "nested", 8, 2 * unit);
    let stdout = nested.stdout.take().expect("piped");
    let mut lines = BufReader::new(stdout).lines().map_while(Result::ok);
    assert!(
        lines.any(|line| line.contains("held slot Some(")),
        "first held"
    );
    // Wants all four units: takes the gate and the two free, then waits.
    let mut all = spawn(&dir, "hold", 8, 4 * unit);
    assert!(
        lines.any(|line| line.contains("second slot Some(")),
        "the nested request got its permit"
    );
    assert!(nested.wait().expect("ran").success());
    wait_held(&mut all);
    assert!(started.elapsed() < Duration::from_secs(30));
    kill(all);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_threads_device_estimate_is_scoped_to_the_closure() {
    let outside = gpu_permit::device_mib();
    let inside = gpu_permit::with_device_mib(640, || {
        let nested = gpu_permit::with_device_mib(64, gpu_permit::device_mib);
        (gpu_permit::device_mib(), nested)
    });
    assert_eq!(inside, (640, 64));
    assert_eq!(gpu_permit::device_mib(), outside);
    // Not inherited by a thread spawned inside.
    let spawned = gpu_permit::with_device_mib(640, || {
        std::thread::spawn(gpu_permit::device_mib)
            .join()
            .expect("joined")
    });
    assert_eq!(spawned, outside);
}

#[test]
fn a_tests_weight_is_looked_up_by_its_thread_name() {
    let table = [
        ("a_tests_weight_is_looked_up_by_its_thread_name", 640),
        ("another", 64),
    ];
    assert_eq!(gpu_permit::test_mib(&table, 32), 640);
    let spawned = std::thread::spawn(move || gpu_permit::test_mib(&table, 32));
    assert_eq!(spawned.join().expect("joined"), 32, "an unnamed thread");
}

/// Builds headless `wgpu` renderers until one fails or
/// `LUMINATE_GPU_COUNT` are held, prints the count, and holds them for
/// `LUMINATE_GPU_COUNT_HOLD` seconds. Run with `LUMINATE_GPU_PERMITS=off`
/// to measure the driver rather than the budget.
#[test]
#[ignore = "measures the GPU driver; set LUMINATE_GPU_COUNT"]
fn count_devices() {
    use iced::advanced::renderer::Headless;

    let Some(most) = std::env::var("LUMINATE_GPU_COUNT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    else {
        return;
    };
    let hold = std::env::var("LUMINATE_GPU_COUNT_HOLD")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0);
    let mut held = Vec::new();
    while held.len() < most {
        let renderer = iced_test::futures::futures::executor::block_on(
            <iced_texture_cache::Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ),
        );
        let Some(renderer) = renderer else { break };
        held.push(renderer);
    }
    println!("devices held: {}", held.len());
    std::thread::sleep(Duration::from_secs(hold));
}
