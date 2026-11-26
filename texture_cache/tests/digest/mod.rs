//! With `TEST_DIGEST` set to a file, every frame a test reads back is
//! appended to it as a digest, under the name of the thread that drew it
//! (libtest names a test's thread after the test) and its number on that
//! thread, so that two runs can be compared frame by frame — one test at a
//! time against all in parallel, say: run each with its own file, sort
//! both, diff. One line per `write`, on a file opened for appending, so the
//! lines of tests running in parallel never interleave. Unset, nothing is
//! written and nothing is computed.

use std::cell::Cell;
use std::io::Write as _;

thread_local! {
    static FRAMES: Cell<u64> = const { Cell::new(0) };
}

/// Appends the digest of `pixels` (FNV-1a, 64 bits) to the file
/// `TEST_DIGEST` names, if it is set; returns `pixels`.
pub(crate) fn note(pixels: Vec<u8>) -> Vec<u8> {
    if let Some(path) = std::env::var_os("TEST_DIGEST") {
        let hash = pixels.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        });
        let frame = FRAMES.with(|frames| frames.replace(frames.get() + 1));
        let thread = std::thread::current();
        let line = format!(
            "{}\t{frame}\t{hash:016x}\t{}\n",
            thread.name().unwrap_or("unnamed"),
            pixels.len()
        );
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| file.write_all(line.as_bytes()))
            .expect("the digest file is writable");
    }
    pixels
}
