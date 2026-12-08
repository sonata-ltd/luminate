//! Diagnostic timing: host spans everywhere, GPU timestamps in test builds.
//!
//! Host spans ([`cpu_span`]) log inclusive host time at trace level on the
//! `iced_texture_cache::timing` target; off (one relaxed load) otherwise.
//!
//! GPU timestamps exist only with `test` or the `internal-testing` feature;
//! production builds get inert stand-ins ([`begin_on`] is always `None`).
//! They time the filter executor's passes (`effect::gpu`): composites, 3D
//! contexts and gradients are primitives inside iced's render pass, which
//! stock iced begins without `timestamp_writes`. A pass is timed only on a
//! device requested while `testing::gpu_timestamps(true)` was in force on
//! the requesting thread: only then does the device carry
//! [`wgpu::Features::TIMESTAMP_QUERY`] (when the adapter has it), and
//! [`begin_on`] checks that feature, so a device made without the hook times
//! nothing and its passes are exactly as before.
//!
//! Collection is ASYNCHRONOUS (no CPU/GPU stall). A timed pass writes
//! its two timestamps into a query set of its own; right after the pass the
//! pair is resolved into a buffer and copied into a mappable one, in the
//! same encoder. Nothing waits for it: `testing::take_gpu_timings` asks for
//! the mapping of every pending pair (after the frame that recorded it was
//! submitted), polls the devices WITHOUT waiting, and returns the pairs
//! whose mapping has completed; the others come back on a later call.
//!
//! What a timestamp pair measures: the GPU time between the start and the
//! end of ONE pass, as the adapter's timestamps report it (Vulkan: the
//! pipeline's top and bottom; a tiler or a software rasteriser may report
//! the whole pass's work at its end).

#[cfg(any(test, feature = "internal-testing"))]
pub use gpu::GpuTiming;
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) use gpu::{begin_on, finish, prune_stale, set_capture, take, writes};
#[cfg(not(any(test, feature = "internal-testing")))]
pub(crate) use inert::{begin_on, finish, writes};

/// Diagnostic host spans are inclusive and may nest. They never add a GPU
/// wait; timestamps describe host entry/exit, not GPU completion or present.
pub(crate) struct CpuSpan {
    label: &'static str,
    started: Option<std::time::Instant>,
}

/// Whether host spans are measured: when the `iced_texture_cache::timing`
/// log target is enabled at trace level (`RUST_LOG=iced_texture_cache::timing=trace`).
/// One relaxed atomic load when logging is off.
pub(crate) fn cpu_enabled() -> bool {
    log::log_enabled!(target: "iced_texture_cache::timing", log::Level::Trace)
}

/// One host clock for diagnostic events and inclusive spans. Framework event
/// timestamps can precede the first diagnostic, so preserve negative offsets.
pub(crate) fn host_timestamp_us(at: std::time::Instant) -> i128 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let origin = *ORIGIN.get_or_init(std::time::Instant::now);
    match at.checked_duration_since(origin) {
        Some(elapsed) => i128::try_from(elapsed.as_micros()).expect("host duration fits i128"),
        None => {
            -i128::try_from(origin.duration_since(at).as_micros()).expect("host duration fits i128")
        }
    }
}

pub(crate) fn cpu_span(label: &'static str) -> CpuSpan {
    CpuSpan {
        label,
        started: cpu_enabled().then(std::time::Instant::now),
    }
}

impl Drop for CpuSpan {
    fn drop(&mut self) {
        if let Some(started) = self.started {
            let ended = std::time::Instant::now();
            log::trace!(
                target: "iced_texture_cache::timing",
                "cpu span: {} inclusive_us={} start_us={} end_us={}",
                self.label,
                ended.duration_since(started).as_micros(),
                host_timestamp_us(started),
                host_timestamp_us(ended),
            );
        }
    }
}

/// Production stand-ins: nothing is ever timed.
#[cfg(not(any(test, feature = "internal-testing")))]
mod inert {
    use iced_wgpu::wgpu;

    /// No pass is timed: this type has no values.
    pub(crate) enum PassTimer {}

    /// Always `None`.
    pub(crate) fn begin_on(
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _label: &'static str,
    ) -> Option<PassTimer> {
        None
    }

    /// Always `None`.
    pub(crate) fn writes(
        _timer: Option<&PassTimer>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        None
    }

    /// Nothing to finish.
    pub(crate) fn finish(_timer: Option<PassTimer>, _encoder: &mut wgpu::CommandEncoder) {}
}

#[cfg(any(test, feature = "internal-testing"))]
mod gpu {
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use iced_wgpu::wgpu;

    /// A mapping not asked for yet.
    const UNASKED: u8 = 0;
    /// A mapping asked for, not completed.
    const ASKED: u8 = 1;
    /// Mapped: the pair can be read.
    const MAPPED: u8 = 2;
    /// The mapping failed (a device lost, say): the pair is dropped, counted.
    const FAILED: u8 = 3;

    /// Maximum uncollected timing pairs kept in [`PENDING`] before oldest entries
    /// are evicted so callers that never call [`take`] cannot leak GPU handles.
    const MAX_PENDING: usize = 2048;

    /// Uncollected timing pairs older than this are dropped so dead devices and
    /// readback buffers are never pinned indefinitely in the process-global list.
    const STALE_PENDING_AGE: Duration = Duration::from_secs(30);

    /// One pass's pair, on its way back.
    struct Pending {
        label: &'static str,
        readback: wgpu::Buffer,
        device: wgpu::Device,
        /// Nanoseconds per timestamp tick (`Queue::get_timestamp_period`).
        period: f32,
        state: Arc<AtomicU8>,
        recorded_at: Instant,
    }

    /// Every pair recorded and not yet collected, in recording order.
    static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    /// Fast-path count mirroring [`PENDING`] so [`prune_stale`] avoids locking
    /// when no timing queries are pending.
    static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);

    /// Diagnostics may stop issuing pairs while draining those already submitted.
    /// Rendering is unaffected; normal operation always leaves this enabled.
    static CAPTURE: AtomicBool = AtomicBool::new(true);

    pub(crate) fn set_capture(on: bool) {
        CAPTURE.store(on, Ordering::Relaxed);
    }

    /// One pass's GPU time, as collected.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GpuTiming {
        /// Which pass: one of the filter executor's pass labels
        /// (`effect::gpu::PASS_LABELS`, e.g. `"filter taps"`).
        pub pass: &'static str,
        /// End minus start, in nanoseconds (the adapter's ticks times its
        /// timestamp period).
        pub nanoseconds: f64,
    }

    /// The timestamps of one pass (see [`begin_on`]).
    pub(crate) struct PassTimer {
        set: wgpu::QuerySet,
        label: &'static str,
        device: wgpu::Device,
        period: f32,
    }

    /// The timestamps of a pass named `label` on `device`, if the device was
    /// requested with timestamp queries and capture is on: hand [`writes`] to
    /// the pass, then [`finish`] it on the same encoder once it has ended.
    pub(crate) fn begin_on(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &'static str,
    ) -> Option<PassTimer> {
        if !CAPTURE.load(Ordering::Relaxed)
            || !device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return None;
        }
        let set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("iced_texture_cache pass timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        Some(PassTimer {
            set,
            label,
            device: device.clone(),
            period: queue.get_timestamp_period(),
        })
    }

    /// The `timestamp_writes` of a pass timed by `timer`, if any: its start
    /// and its end.
    pub(crate) fn writes(timer: Option<&PassTimer>) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        timer.map(|timer| wgpu::RenderPassTimestampWrites {
            query_set: &timer.set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    /// After the pass `timer` timed has ended, on the encoder it was recorded
    /// on: its pair resolved and copied where it can be mapped once submitted.
    pub(crate) fn finish(timer: Option<PassTimer>, encoder: &mut wgpu::CommandEncoder) {
        let Some(timer) = timer else {
            return;
        };
        let resolve = timer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache pass timestamps resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = timer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache pass timestamps readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(&timer.set, 0..2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
        let now = Instant::now();
        let mut pending = PENDING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending
            .retain(|entry| now.saturating_duration_since(entry.recorded_at) <= STALE_PENDING_AGE);
        if pending.len() >= MAX_PENDING {
            let drop_count = pending.len() + 1 - MAX_PENDING;
            let _ = pending.drain(..drop_count);
        }
        pending.push(Pending {
            label: timer.label,
            readback,
            device: timer.device,
            period: timer.period,
            state: Arc::new(AtomicU8::new(UNASKED)),
            recorded_at: now,
        });
        PENDING_COUNT.store(pending.len(), Ordering::Relaxed);
    }

    /// Drops stale uncollected timing queries so GPU devices and readback buffers
    /// are never retained indefinitely when [`take`] is not called.
    pub(crate) fn prune_stale() {
        if PENDING_COUNT.load(Ordering::Relaxed) == 0 {
            return;
        }
        let now = Instant::now();
        let mut pending = PENDING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending
            .retain(|entry| now.saturating_duration_since(entry.recorded_at) <= STALE_PENDING_AGE);
        PENDING_COUNT.store(pending.len(), Ordering::Relaxed);
    }

    /// `testing::take_gpu_timings`: asks for every pending pair's mapping (the
    /// frames that recorded them must have been submitted), polls each device
    /// once without waiting, and takes the pairs that have arrived, in
    /// recording order; the rest stay pending. Also returns how many pairs
    /// are still pending and how many failed to map.
    pub(crate) fn take() -> (Vec<GpuTiming>, usize, usize) {
        let mut pending = PENDING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for entry in pending.iter() {
            if entry.state.load(Ordering::Acquire) == UNASKED {
                entry.state.store(ASKED, Ordering::Release);
                let state = Arc::clone(&entry.state);
                entry
                    .readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        state.store(
                            if result.is_ok() { MAPPED } else { FAILED },
                            Ordering::Release,
                        );
                    });
            }
        }
        let mut polled: Vec<wgpu::Device> = Vec::new();
        for entry in pending.iter() {
            if !polled.contains(&entry.device) {
                // Never waits: whatever has completed runs its callback.
                let _ = entry.device.poll(wgpu::PollType::Poll);
                polled.push(entry.device.clone());
            }
        }
        let mut taken = Vec::new();
        let mut failed = 0;
        pending.retain(|entry| match entry.state.load(Ordering::Acquire) {
            MAPPED => {
                let ticks: [u64; 2] = {
                    let bytes = entry.readback.slice(..).get_mapped_range();
                    bytemuck::pod_read_unaligned(&bytes[..16])
                };
                entry.readback.unmap();
                // A pair never written (its commands never submitted) reads
                // as zeros: nothing was measured.
                if ticks != [0, 0] {
                    #[allow(clippy::cast_precision_loss)] // ticks of one pass
                    let nanoseconds =
                        ticks[1].saturating_sub(ticks[0]) as f64 * f64::from(entry.period);
                    taken.push(GpuTiming {
                        pass: entry.label,
                        nanoseconds,
                    });
                }
                false
            }
            FAILED => {
                failed += 1;
                false
            }
            _ => true,
        });
        PENDING_COUNT.store(pending.len(), Ordering::Relaxed);
        (taken, pending.len(), failed)
    }
}
