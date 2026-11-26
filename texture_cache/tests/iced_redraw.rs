//! Pins the `iced_winit` behaviour a skipped present relies on.
//!
//! When a window's frame was drawn at another scale than the one it is
//! presented at, the compositor does not present it: it reports the surface
//! outdated (`compositor::skip_mismatch`). That leaves no wrong frame on
//! screen only because `iced_winit`, on `SurfaceError::Outdated`,
//! reconfigures the surface and requests a redraw itself — no input event
//! needed — and draws that redraw before presenting it. A window needs a
//! display, which a test machine may not have, so this reads the
//! `iced_winit` source the workspace resolved instead: a version that
//! changes any of it fails here, before an application shows a stale frame
//! for good.

use std::path::PathBuf;
use std::process::Command;

/// The `iced_winit` the workspace resolved: its version and `src/lib.rs`.
fn iced_winit() -> (String, String) {
    let cargo = option_env!("CARGO").unwrap_or("cargo");
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--offline"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo metadata runs");
    assert!(
        output.status.success(),
        "cargo metadata: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata = String::from_utf8(output.stdout).expect("UTF-8 metadata");
    // Every package is an object with `"name":"…","version":"…"` first and
    // a `"manifest_path":"…"` later; this reads the one of `iced_winit`.
    let start = metadata
        .find("\"name\":\"iced_winit\",\"version\":\"")
        .expect("the workspace resolves iced_winit");
    let package = &metadata[start..];
    let field = |name: &str| {
        let key = format!("\"{name}\":\"");
        let from = package.find(&key).expect("the field") + key.len();
        let to = from + package[from..].find('"').expect("its end");
        package[from..to].to_owned()
    };
    let version = field("version");
    let manifest = PathBuf::from(field("manifest_path"));
    let source = std::fs::read_to_string(manifest.with_file_name("src").join("lib.rs"))
        .expect("the iced_winit source");
    (version, source)
}

/// The text of `source` from `start` to the first `end` after it.
fn between<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let from = source
        .find(start)
        .unwrap_or_else(|| panic!("{start:?} is gone"));
    let rest = &source[from..];
    let to = rest
        .find(end)
        .unwrap_or_else(|| panic!("{end:?} is gone after {start:?}"));
    &rest[..to]
}

#[test]
fn an_outdated_present_reconfigures_and_redraws_at_once() {
    let (version, source) = iced_winit();
    assert!(
        version.starts_with("0.14."),
        "iced_winit {version}: check the outdated-surface redraw again and update this pin"
    );
    let arm = between(&source, "compositor::SurfaceError::Outdated\n", "_ => {");
    assert!(
        arm.contains("compositor::SurfaceError::Lost => {"),
        "Outdated shares the reconfigure arm with Lost"
    );
    assert!(
        arm.contains("current_compositor.configure_surface("),
        "an outdated surface is reconfigured"
    );
    assert!(
        arm.contains("window.raw.request_redraw();"),
        "an outdated surface requests a redraw, with no input event"
    );
}

#[test]
fn a_redraw_draws_before_it_presents() {
    let (_, source) = iced_winit();
    let redraw = between(
        &source,
        "window::Event::RedrawRequested(Instant::now())",
        "current_compositor.present(",
    );
    assert!(
        redraw.contains("interface.draw("),
        "a redraw draws the interface, at the renderer's adopted scale, before presenting"
    );
    // The present is given the window's viewport: the scale the renderer
    // checks its frame against and adopts.
    let at = source
        .find("current_compositor.present(")
        .expect("the present");
    let call = &source[at..(at + 300).min(source.len())];
    assert!(
        call.contains("window.state.viewport()"),
        "the present gets the window's viewport"
    );
}
