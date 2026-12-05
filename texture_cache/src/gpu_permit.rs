//! A budget of `wgpu` devices, and of the video memory they use, shared by
//! test processes that opt in through `LUMINATE_GPU_PERMITS`.
//!
//! Some drivers refuse a device once too many exist at once, or once video
//! memory runs short: the NVIDIA driver on an RTX 3050 laptop GPU (4 GiB)
//! reports "Parent device is lost" past 64 devices in one process, past
//! about 103 over all processes, and with as few as nine when another
//! program held 3.2 GiB of its memory. A lock inside one process cannot keep
//! two test binaries running side by side under that, so the budget is two
//! pools of lock files in a well-known directory:
//!
//! - device slots, `slot-0` … : one per device;
//! - memory units, `vram-0` … : one per [`UNIT_MIB`] MiB of video memory
//!   the device is expected to use, at least one.
//!
//! Each permit is an exclusive `flock` on its file. A headless renderer
//! takes its share before it asks for a device and keeps it until the
//! device is gone (the permit is the last thing its store drops). The
//! kernel drops a process's locks when it exits, however it exits, so a
//! crashed or killed holder never keeps a permit. A request is gathered
//! whole, by one requester at a time (the `gate` lock), so two large
//! requests never each hold half of what both need, and a large one is not
//! starved by small ones.
//!
//! What a device is expected to use is [`DEFAULT_DEVICE_MIB`], or
//! `LUMINATE_GPU_DEVICE_MIB`, or what the requesting thread set with
//! [`with_device_mib`] (a heavy test wraps the renderer it builds in it).
//! The budget cannot see memory other programs use: lower
//! `LUMINATE_GPU_VRAM_MIB` (or stop them) on a GPU that is busy otherwise.
//!
//! Configured by the environment, read on each acquisition:
//!
//! - `LUMINATE_GPU_PERMITS`: a positive device slot count, or `on` for
//!   [`DEFAULT_PERMITS`]. Unset or `off` disables the budget.
//! - `LUMINATE_GPU_VRAM_MIB`: the video memory budget in MiB (default
//!   [`DEFAULT_VRAM_MIB`]), or `off` to count devices only.
//! - `LUMINATE_GPU_DEVICE_MIB`: what a device is expected to use when its
//!   thread did not say (default [`DEFAULT_DEVICE_MIB`]).
//! - `LUMINATE_GPU_PERMIT_DIR`: the directory of the lock files; by default
//!   `$XDG_RUNTIME_DIR/luminate-gpu-permits`, or `~/.cache/luminate-gpu-permits`
//!   when the runtime directory is unset.
//! - `LUMINATE_GPU_PERMIT_TIMEOUT`: seconds to wait for a permit
//!   (default 1 800). A test that holds a renderer while it builds another
//!   can wait for itself once the budget is spent; the timeout reports that
//!   condition.
//! - `LUMINATE_GPU_PERMIT_LOG`: a file each acquisition and release is
//!   appended to (`<unix ms> <pid> acquire|release <slot> <waited ms>
//!   <MiB>`), to check afterwards how much was held at once.
//!
//! Processes sharing the directory should agree on the numbers: each keeps
//! to its own.

use std::cell::Cell;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Device slots when `LUMINATE_GPU_PERMITS=on`: under half the devices
/// the RTX 3050 laptop GPU (driver 615.78.08) was measured to hold, 64 in
/// one process and 103 across three, leaving room for what else uses it.
pub const DEFAULT_PERMITS: usize = 48;

/// The video memory budget, in MiB, when `LUMINATE_GPU_VRAM_MIB` is unset:
/// three quarters of the RTX 3050 laptop GPU's 4 096 MiB (its idle desktop
/// held 90 to 200), a margin for estimates below what a test uses. A device
/// expected to use more than the budget takes all of it and runs alone.
pub const DEFAULT_VRAM_MIB: u64 = 3072;

/// What a device is expected to use, in MiB, when neither its thread nor
/// `LUMINATE_GPU_DEVICE_MIB` says: 104 idle headless renderers were
/// measured at about 1 800 MiB, 17 each, doubled for what a test draws.
pub const DEFAULT_DEVICE_MIB: u64 = 32;

/// The granularity of the memory budget: one `vram-n` lock file each.
pub const UNIT_MIB: u64 = 32;

const DEFAULT_TIMEOUT: Duration = Duration::from_mins(30);
const RETRY: Duration = Duration::from_millis(20);
/// How long a requester keeps a partial share while it waits for the rest,
/// unless `LUMINATE_GPU_PERMIT_WINDOW_MS` says.
const GATHER_WINDOW: Duration = Duration::from_secs(10);

/// Spreads where threads and processes start their search, so they seldom
/// try the same slot file first.
static NEXT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// What a device requested on this thread is expected to use, in MiB:
    /// see [`with_device_mib`].
    static DEVICE_MIB: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Runs `f` with devices requested on this thread (the headless renderers
/// it builds) expected to use `mib` MiB of video memory each. For a test
/// whose renderer draws large textures; threads it spawns do not inherit
/// it.
pub fn with_device_mib<T>(mib: u64, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEVICE_MIB.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(DEVICE_MIB.with(|cell| cell.replace(Some(mib))));
    f()
}

/// What `table` says the test running on this thread is expected to use
/// per device, in MiB, or `default`: libtest names a test's thread after
/// its path (`gpu::levels_meet_without_a_seam`), which `table` is keyed by.
/// For a test file's renderer helper, around which it then calls
/// [`with_device_mib`]; threads a test spawns get `default`.
#[must_use]
pub fn test_mib(table: &[(&str, u64)], default: u64) -> u64 {
    let thread = std::thread::current();
    let name = thread.name().unwrap_or_default();
    table
        .iter()
        .find(|(test, _)| *test == name)
        .map_or(default, |(_, mib)| *mib)
}

/// Runs `f` (a test file's renderer helper) with devices expected to use
/// what `table` gives the running test, or `default` MiB: [`test_mib`] and
/// [`with_device_mib`] together.
pub fn weighted<T>(table: &[(&str, u64)], default: u64, f: impl FnOnce() -> T) -> T {
    with_device_mib(test_mib(table, default), f)
}

/// One device's share of the budget: a device slot and its memory units,
/// each an exclusive lock on its file, released on drop (or by the kernel
/// when the process ends).
#[derive(Debug)]
pub struct GpuPermit {
    /// `None` when the budget is off.
    slot: Option<usize>,
    /// The device slot's file, then the memory units'.
    files: Vec<File>,
    mib: u64,
    /// The thread that took it, which holding it lets skip the gate.
    owner: ThreadId,
}

impl GpuPermit {
    /// The device slot held, `None` when the budget is off.
    #[must_use]
    pub fn slot(&self) -> Option<usize> {
        self.slot
    }

    /// The memory units held (each [`UNIT_MIB`] MiB).
    #[must_use]
    pub fn units(&self) -> usize {
        self.files.len().saturating_sub(1)
    }
}

impl Drop for GpuPermit {
    fn drop(&mut self) {
        // Closing a file releases its lock; unlock first anyway, so the log
        // line follows the release.
        for file in self.files.drain(..) {
            let _ = file.unlock();
        }
        if let Some(slot) = self.slot {
            log_event("release", slot, 0, self.mib);
            note_held(self.owner, -1);
        }
    }
}

/// The configured number of device slots, `None` for no budget.
///
/// # Panics
///
/// If `LUMINATE_GPU_PERMITS` is set to an invalid value.
#[must_use]
pub fn permits() -> Option<usize> {
    configured_slots().unwrap_or_else(|error| panic!("{error}"))
}

fn configured_slots() -> io::Result<Option<usize>> {
    let name = "LUMINATE_GPU_PERMITS";
    match env_value(name)?.as_deref() {
        Some(value) if value.trim().eq_ignore_ascii_case("on") => Ok(Some(DEFAULT_PERMITS)),
        Some(value) => positive_or_off(name, value),
        None => Ok(None),
    }
}

/// The configured video memory budget in MiB, `None` to count devices only.
///
/// # Panics
///
/// If `LUMINATE_GPU_VRAM_MIB` is neither `off` nor a positive number.
#[must_use]
pub fn vram_mib() -> Option<u64> {
    configured_mib("LUMINATE_GPU_VRAM_MIB", DEFAULT_VRAM_MIB)
        .unwrap_or_else(|error| panic!("{error}"))
}

/// What a device requested on this thread now is expected to use, in MiB.
///
/// # Panics
///
/// If `LUMINATE_GPU_DEVICE_MIB` is set to an invalid value.
#[must_use]
pub fn device_mib() -> u64 {
    configured_device_mib().unwrap_or_else(|error| panic!("{error}"))
}

fn configured_device_mib() -> io::Result<u64> {
    if let Some(mib) = DEVICE_MIB.with(Cell::get) {
        return Ok(mib);
    }
    Ok(
        configured_mib("LUMINATE_GPU_DEVICE_MIB", DEFAULT_DEVICE_MIB)?
            .unwrap_or(DEFAULT_DEVICE_MIB),
    )
}

fn configured_mib(name: &str, default: u64) -> io::Result<Option<u64>> {
    env_value(name)?.map_or(Ok(Some(default)), |value| positive_or_off(name, &value))
}

fn env_value(name: &str) -> io::Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name}: {error}"),
        )),
    }
}

fn positive_or_off<T: std::str::FromStr + PartialOrd + Default>(
    name: &str,
    value: &str,
) -> io::Result<Option<T>> {
    if value.trim().eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    value
        .trim()
        .parse::<T>()
        .ok()
        .filter(|count| *count > T::default())
        .map(Some)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid {name}: {value:?}"),
            )
        })
}

/// The directory of the lock files.
///
/// # Panics
///
/// If no permit directory, runtime directory or home directory is available.
#[must_use]
pub fn directory() -> PathBuf {
    configured_directory().unwrap_or_else(|error| panic!("{error}"))
}

fn configured_directory() -> io::Result<PathBuf> {
    if let Some(dir) = std::env::var_os("LUMINATE_GPU_PERMIT_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".cache")))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "set LUMINATE_GPU_PERMIT_DIR to a private directory for GPU tests",
            )
        })?;
    Ok(base.join("luminate-gpu-permits"))
}

fn timeout() -> Duration {
    std::env::var("LUMINATE_GPU_PERMIT_TIMEOUT")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(DEFAULT_TIMEOUT, Duration::from_secs)
}

/// Waits for, then takes, a device's share of the budget: a device slot and
/// [`device_mib`] MiB of memory units. Returns at once when the budget is
/// off.
///
/// # Panics
///
/// If the configuration is invalid, the lock files cannot be accessed, or
/// the share does not free up within the timeout.
#[must_use]
pub fn acquire() -> GpuPermit {
    try_acquire(None).unwrap_or_else(|error| panic!("{error}"))
}

/// [`acquire`], for a device expected to use `mib` MiB (more than the
/// whole memory budget takes all of it).
///
/// # Panics
///
/// As [`acquire`].
#[must_use]
pub fn acquire_mib(mib: u64) -> GpuPermit {
    try_acquire(Some(mib)).unwrap_or_else(|error| panic!("{error}"))
}

/// Keeps the store marked as headless even when its guard holds no locks.
pub(crate) fn for_headless() -> Option<GpuPermit> {
    try_acquire(None)
        .inspect_err(|error| log::warn!("Headless GPU test budget: {error}"))
        .ok()
}

fn try_acquire(mib: Option<u64>) -> io::Result<GpuPermit> {
    let Some(slots) = configured_slots()? else {
        return Ok(GpuPermit {
            slot: None,
            files: Vec::new(),
            mib: 0,
            owner: std::thread::current().id(),
        });
    };
    let mib = mib.map_or_else(configured_device_mib, Ok)?;
    let all_units = configured_mib("LUMINATE_GPU_VRAM_MIB", DEFAULT_VRAM_MIB)?
        .map_or(0, |budget| {
            usize::try_from((budget / UNIT_MIB).max(1)).unwrap_or(usize::MAX)
        });
    let units = usize::try_from(mib.div_ceil(UNIT_MIB).max(1))
        .unwrap_or(usize::MAX)
        .min(all_units);

    acquire_share(slots, all_units, units, mib)
}

fn acquire_share(slots: usize, all_units: usize, units: usize, mib: u64) -> io::Result<GpuPermit> {
    let dir = configured_directory()?;
    std::fs::create_dir_all(&dir).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("GPU permit directory {}: {error}", dir.display()),
        )
    })?;

    let start = (std::process::id() as usize)
        .wrapping_mul(31)
        .wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed));
    let began = Instant::now();
    let limit = timeout();
    let expired = || {
        if began.elapsed() >= limit {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "no GPU permit ({slots} device slots, {units} of {all_units} memory units of \
             {UNIT_MIB} MiB) in {} freed up within {limit:?}: other processes hold them, or \
             this test holds a renderer while it builds another and the budget is spent \
             (raise LUMINATE_GPU_PERMITS or LUMINATE_GPU_VRAM_MIB, or \
             LUMINATE_GPU_PERMIT_TIMEOUT)",
                    dir.display(),
                ),
            ));
        }
        std::thread::sleep(RETRY);
        Ok(())
    };

    // One requester gathers at a time (the gate), keeping what it found
    // while it waits for the rest, which others' releases (no gate needed)
    // free: a large request is not starved by small ones. A thread that
    // already holds a permit skips the gate, so a test building a second
    // renderer is not stuck behind a gatherer waiting for its first; and a
    // gatherer gives back what it found after a while (`GATHER_WINDOW`),
    // so no two
    // requests hold parts each other needs for long.
    let nested = held_by_this_thread() > 0;
    loop {
        let gate = if nested {
            None
        } else {
            loop {
                if let Some(gate) = try_lock(&dir.join("gate"))? {
                    break Some(gate);
                }
                expired()?;
            }
        };
        let window = Instant::now();
        let gather_window = std::env::var("LUMINATE_GPU_PERMIT_WINDOW_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .map_or(GATHER_WINDOW, Duration::from_millis);
        let mut slot = None;
        let mut files = Vec::new();
        let mut unit_files = Vec::new();
        while window.elapsed() < gather_window {
            if slot.is_none() {
                for offset in 0..slots {
                    let candidate = start.wrapping_add(offset) % slots;
                    if let Some(file) = try_lock(&dir.join(format!("slot-{candidate}")))? {
                        slot = Some(candidate);
                        files.push(file);
                        break;
                    }
                }
            }
            if unit_files.len() < units {
                for offset in 0..all_units {
                    let unit = start.wrapping_add(offset) % all_units;
                    if unit_files.iter().any(|(held, _)| *held == unit) {
                        continue;
                    }
                    if let Some(file) = try_lock(&dir.join(format!("vram-{unit}")))? {
                        unit_files.push((unit, file));
                        if unit_files.len() == units {
                            break;
                        }
                    }
                }
            }
            if let Some(slot) = slot
                && unit_files.len() == units
            {
                drop(gate);
                files.extend(unit_files.into_iter().map(|(_, file)| file));
                log_event("acquire", slot, began.elapsed().as_millis(), mib);
                let owner = std::thread::current().id();
                note_held(owner, 1);
                return Ok(GpuPermit {
                    slot: Some(slot),
                    files,
                    mib,
                    owner,
                });
            }
            expired()?;
        }
        // The window passed: give back what was found (dropping the files
        // releases their locks), then queue again.
        drop((files, unit_files, gate));
        expired()?;
    }
}

/// Permits held, by the thread that took them.
static HOLDERS: Mutex<Vec<(ThreadId, usize)>> = Mutex::new(Vec::new());

fn note_held(owner: ThreadId, change: isize) {
    let mut holders = HOLDERS.lock().unwrap_or_else(PoisonError::into_inner);
    match holders.iter().position(|(thread, _)| *thread == owner) {
        Some(at) => {
            let count = holders[at].1.saturating_add_signed(change);
            if count == 0 {
                let _ = holders.swap_remove(at);
            } else {
                holders[at].1 = count;
            }
        }
        None if change > 0 => holders.push((owner, change.unsigned_abs())),
        None => {}
    }
}

fn held_by_this_thread() -> usize {
    let current = std::thread::current().id();
    HOLDERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|(thread, _)| *thread == current)
        .map_or(0, |(_, count)| *count)
}

/// The lock on `path`, if no one else holds it.
fn try_lock(path: &Path) -> io::Result<Option<File>> {
    let at_path = |error: io::Error| {
        io::Error::new(
            error.kind(),
            format!("GPU permit {}: {error}", path.display()),
        )
    };
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(at_path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(at_path(error)),
    }
}

fn log_event(event: &str, slot: usize, waited_ms: u128, mib: u64) {
    let Some(path) = std::env::var_os("LUMINATE_GPU_PERMIT_LOG") else {
        return;
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    let line = format!(
        "{now} {} {event} {slot} {waited_ms} {mib}\n",
        std::process::id()
    );
    // One `write` per line on an append-mode file: lines from concurrent
    // processes do not interleave.
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}
