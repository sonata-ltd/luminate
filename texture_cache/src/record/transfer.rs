//! Asynchronous GPU publication readback pump and reusable staging buffer pool.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use iced_core::Size;

use crate::texture_cache::TextureCacheId as Id;

pub(super) type ReadbackReservations = Arc<Mutex<HashMap<Id, Arc<crate::publication::Readback>>>>;

/// One recorded GPU texture part prepared for asynchronous publication readback.
pub(super) struct ReadbackPart {
    pub(super) view: Arc<wgpu::TextureView>,
    pub(super) size: Size<u32>,
    pub(super) scale: f32,
    pub(super) format: wgpu::TextureFormat,
}

/// Bounded pool of reusable `COPY_DST | MAP_READ` staging buffers shared
/// across publication transfers on one device.
struct StagingPool {
    free: Mutex<Vec<Arc<wgpu::Buffer>>>,
}

impl StagingPool {
    const MAX_BUFFERS: usize = 16;
    const MAX_BYTES: u64 = 32 * 1024 * 1024;

    const fn new() -> Self {
        Self {
            free: Mutex::new(Vec::new()),
        }
    }

    fn acquire(&self, device: &wgpu::Device, copy_size: u64) -> Arc<wgpu::Buffer> {
        let min_size = copy_size.max(256);
        let max_reuse = min_size.saturating_mul(2).max(64 * 1024);
        {
            let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((idx, _)) = free
                .iter()
                .enumerate()
                .filter(|(_, buf)| buf.size() >= min_size && buf.size() <= max_reuse)
                .min_by_key(|(_, buf)| buf.size())
            {
                return free.swap_remove(idx);
            }
        }
        let alloc_size = min_size.div_ceil(4096) * 4096;
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache publication staging"),
            size: alloc_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }))
    }

    fn release(&self, buffer: Arc<wgpu::Buffer>) {
        if buffer.size() > Self::MAX_BYTES {
            return;
        }
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        free.push(buffer);
        let mut total: u64 = free.iter().map(|buf| buf.size()).sum();
        while free.len() > Self::MAX_BUFFERS || total > Self::MAX_BYTES {
            let evicted = free.remove(0);
            total = total.saturating_sub(evicted.size());
        }
    }
}

pub(super) fn release_readback(
    versions: &ReadbackReservations,
    source: Id,
    job: &Arc<crate::publication::Readback>,
) {
    let mut versions = versions.lock().unwrap_or_else(PoisonError::into_inner);
    if versions
        .get(&source)
        .is_some_and(|current| Arc::ptr_eq(current, job))
    {
        versions.remove(&source);
    }
}

struct PendingTransfer {
    transfer: Option<crate::TransferSnapshot>,
    images: Vec<Option<crate::TransferImage>>,
    remaining: usize,
    failed: bool,
    job: Arc<crate::publication::Readback>,
    versions: ReadbackReservations,
}

struct ReadyPart {
    pending: Arc<Mutex<PendingTransfer>>,
    index: usize,
    buffer: Arc<wgpu::Buffer>,
    copy_size: u64,
    row: u32,
    size: Size<u32>,
    scale: f32,
    format: wgpu::TextureFormat,
    mapped: bool,
}

/// Ensures every registered `map_async` callback delivers a [`ReadyPart`] to
/// the pump worker even if `wgpu` drops the closure without invoking it.
struct MapCallbackGuard {
    inner: Arc<PumpInner>,
    part: Option<ReadyPart>,
}

impl MapCallbackGuard {
    fn finish(mut self, mapped: bool) {
        if let Some(mut part) = self.part.take() {
            part.mapped = mapped;
            self.inner.push_ready(part);
        }
    }
}

impl Drop for MapCallbackGuard {
    fn drop(&mut self) {
        if let Some(mut part) = self.part.take() {
            part.mapped = false;
            self.inner.push_ready(part);
        }
    }
}

struct PumpQueue {
    pending: Vec<Arc<Mutex<PendingTransfer>>>,
    ready: Vec<ReadyPart>,
    closed: bool,
}

struct PumpInner {
    queue: Mutex<PumpQueue>,
    wake: Condvar,
    staging: Arc<StagingPool>,
}

impl PumpInner {
    fn push_ready(&self, part: ReadyPart) {
        let orphan = {
            let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            if queue.closed {
                Some(part)
            } else {
                queue.ready.push(part);
                self.wake.notify_one();
                None
            }
        };
        if let Some(part) = orphan
            && part.mapped
        {
            part.buffer.unmap();
        }
    }
}

/// Per-device parked-when-idle GPU readback completion driver.
///
/// Lazily starts at most one background thread per `wgpu::Device` on the
/// first foreign transfer, parks on a `Condvar` whenever zero readbacks
/// are in flight, and drives pending readbacks with non-blocking
/// [`wgpu::PollType::Poll`] calls separated by bounded `Condvar` sleeps
/// (holding no `wgpu` locks across the sleep, so the UI thread's
/// `queue.submit`, `surface.present` and resource destruction are never
/// stalled behind a blocking fence wait).
///
/// Mapping callbacks stay minimal — they only hand off readiness to the
/// pump worker and wake it — so byte unpacking, colour swizzling, unmapping,
/// staging-buffer reuse and publication completion always execute on the
/// worker thread even when the UI thread's own `device.poll` triggers the
/// callback.
pub(crate) struct TransferPump {
    inner: Arc<PumpInner>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl TransferPump {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(PumpInner {
                queue: Mutex::new(PumpQueue {
                    pending: Vec::new(),
                    ready: Vec::new(),
                    closed: false,
                }),
                wake: Condvar::new(),
                staging: Arc::new(StagingPool::new()),
            }),
            worker: Mutex::new(None),
        }
    }

    fn acquire_staging(&self, device: &wgpu::Device, copy_size: u64) -> Arc<wgpu::Buffer> {
        self.inner.staging.acquire(device, copy_size)
    }

    fn ensure_worker(&self, device: &wgpu::Device) -> bool {
        let mut worker_slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if worker_slot.is_some() {
            return true;
        }
        let inner = Arc::clone(&self.inner);
        let device = device.clone();
        let Ok(handle) = std::thread::Builder::new()
            .name("luminate-publication-transfer".into())
            .spawn(move || run_transfer_pump(&inner, &device))
        else {
            return false;
        };
        *worker_slot = Some(handle);
        true
    }

    /// Encodes copies for `recorded`, registers lightweight map callbacks and
    /// enqueues the pending multipart transfer for completion on the pump
    /// worker thread.
    pub(super) fn submit_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        transfer: crate::TransferSnapshot,
        job: Arc<crate::publication::Readback>,
        versions: ReadbackReservations,
        recorded: Vec<ReadbackPart>,
    ) -> bool {
        let pending = Arc::new(Mutex::new(PendingTransfer {
            transfer: Some(transfer),
            images: vec![None; recorded.len()],
            remaining: recorded.len(),
            failed: false,
            job,
            versions,
        }));
        if !self.ensure_worker(device) {
            fail_pending_transfer(&pending, "the GPU completion worker could not start");
            return false;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache publication transfer"),
        });
        let mut maps = Vec::with_capacity(recorded.len());
        for (
            index,
            ReadbackPart {
                view,
                size,
                scale,
                format,
            },
        ) in recorded.into_iter().enumerate()
        {
            let (row, copy_size) = staging_layout(size);
            let buffer = self.acquire_staging(device, copy_size);
            encode_staging_copy(&mut encoder, view.texture(), size, &buffer);
            maps.push((index, buffer, copy_size, row, size, scale, format));
        }
        let _ = queue.submit([encoder.finish()]);
        for (index, buffer, copy_size, row, size, scale, format) in maps {
            let guard = MapCallbackGuard {
                inner: Arc::clone(&self.inner),
                part: Some(ReadyPart {
                    pending: Arc::clone(&pending),
                    index,
                    buffer: Arc::clone(&buffer),
                    copy_size,
                    row,
                    size,
                    scale,
                    format,
                    mapped: false,
                }),
            };
            // Keep the `map_async` callback minimal: `wgpu` executes it on
            // whichever thread calls `device.poll(...)` first after the GPU
            // fence signals (which may be the UI thread). Unpacking, colour
            // swizzling, unmapping and publication completion run strictly
            // on the pump worker thread.
            buffer
                .slice(..copy_size)
                .map_async(wgpu::MapMode::Read, move |result| {
                    guard.finish(result.is_ok());
                });
        }
        self.enqueue(pending)
    }

    fn enqueue(&self, pending: Arc<Mutex<PendingTransfer>>) -> bool {
        let mut queue = self
            .inner
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if queue.closed {
            drop(queue);
            fail_pending_transfer(&pending, "the GPU completion worker closed");
            return false;
        }
        queue.pending.push(pending);
        self.inner.wake.notify_one();
        true
    }
}

fn process_ready_part(staging: &StagingPool, part: ReadyPart) {
    debug_assert_eq!(
        std::thread::current().name(),
        Some("luminate-publication-transfer")
    );
    let ReadyPart {
        pending,
        index,
        buffer,
        copy_size,
        row,
        size,
        scale,
        format,
        mapped,
    } = part;
    let should_unpack = mapped && {
        let state = pending.lock().unwrap_or_else(PoisonError::into_inner);
        !state.failed && state.transfer.is_some()
    };
    let image = if should_unpack {
        let mapped_bytes = buffer.slice(..copy_size).get_mapped_range();
        let mut bytes = Vec::with_capacity(size.width as usize * size.height as usize * 4);
        for y in 0..size.height {
            let start = y as usize * row as usize;
            bytes.extend_from_slice(&mapped_bytes[start..start + size.width as usize * 4]);
        }
        transfer_rgba(format, &mut bytes);
        drop(mapped_bytes);
        buffer.unmap();
        staging.release(buffer);
        Some(crate::TransferImage {
            size,
            scale,
            encoding: crate::WGPU_TRANSFER_ENCODING,
            bytes: Arc::from(bytes),
        })
    } else {
        if mapped {
            buffer.unmap();
            staging.release(buffer);
        }
        None
    };
    finish_transfer_part(&pending, index, image);
}

fn fail_on_close(
    batch: Vec<Arc<Mutex<PendingTransfer>>>,
    queued: Vec<Arc<Mutex<PendingTransfer>>>,
    ready: Vec<ReadyPart>,
) {
    for part in ready {
        if part.mapped {
            part.buffer.unmap();
        }
        fail_pending_transfer(&part.pending, "the device closed before GPU completion");
    }
    for pending in batch.into_iter().chain(queued) {
        fail_pending_transfer(&pending, "the device closed before GPU completion");
    }
}

fn run_transfer_pump(inner: &PumpInner, device: &wgpu::Device) {
    const INITIAL_BACKOFF_MS: u64 = 1;
    const MAX_BACKOFF_MS: u64 = 4;

    let mut batch: Vec<Arc<Mutex<PendingTransfer>>> = Vec::new();
    let mut backoff_ms = INITIAL_BACKOFF_MS;

    loop {
        let ready = {
            let mut queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while batch.is_empty()
                && queue.pending.is_empty()
                && queue.ready.is_empty()
                && !queue.closed
            {
                queue = inner
                    .wake
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if queue.closed {
                let queued = std::mem::take(&mut queue.pending);
                let ready = std::mem::take(&mut queue.ready);
                drop(queue);
                fail_on_close(batch, queued, ready);
                return;
            }
            if !queue.pending.is_empty() {
                batch.append(&mut queue.pending);
                backoff_ms = INITIAL_BACKOFF_MS;
            }
            std::mem::take(&mut queue.ready)
        };

        let mut made_progress = !ready.is_empty();
        for part in ready {
            process_ready_part(&inner.staging, part);
        }

        let before = batch.len();
        batch.retain(|pending| {
            pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remaining
                != 0
        });
        if batch.len() != before {
            made_progress = true;
        }

        if batch.is_empty() {
            backoff_ms = INITIAL_BACKOFF_MS;
            continue;
        }

        if made_progress {
            backoff_ms = INITIAL_BACKOFF_MS;
        }

        // Never call `PollType::Wait` here: in wgpu 27 `Device::maintain`
        // holds both `device.snatchable_lock.read()` and `device.fence.read()`
        // across the blocking Vulkan fence wait, stalling the UI thread's
        // `queue.submit`, `surface.present` and resource destruction.
        // `PollType::Poll` checks fence state non-blockingly and drops both
        // locks before firing mapping callbacks.
        if let Err(error) = device.poll(wgpu::PollType::Poll) {
            let why = format!("GPU completion poll returned {error:?}");
            for pending in batch.drain(..) {
                fail_pending_transfer(&pending, &why);
            }
            backoff_ms = INITIAL_BACKOFF_MS;
            continue;
        }

        let queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let wait = std::time::Duration::from_millis(backoff_ms);
        let (mut queue, wait_result) = inner
            .wake
            .wait_timeout_while(queue, wait, |queue| {
                !queue.closed && queue.ready.is_empty() && queue.pending.is_empty()
            })
            .unwrap_or_else(PoisonError::into_inner);
        if queue.closed {
            let queued = std::mem::take(&mut queue.pending);
            let ready = std::mem::take(&mut queue.ready);
            drop(queue);
            fail_on_close(batch, queued, ready);
            return;
        }
        drop(queue);
        if wait_result.timed_out() {
            backoff_ms = backoff_ms.saturating_mul(2).min(MAX_BACKOFF_MS);
        }
    }
}

impl Drop for TransferPump {
    fn drop(&mut self) {
        {
            let mut queue = self
                .inner
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            queue.closed = true;
            self.inner.wake.notify_all();
        }
        if let Some(worker) = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            && worker.join().is_err()
        {
            log::error!("the GPU publication completion worker panicked");
        }
    }
}

fn fail_pending_transfer(pending: &Mutex<PendingTransfer>, why: &str) {
    let mut pending = pending.lock().unwrap_or_else(PoisonError::into_inner);
    pending.failed = true;
    if let Some(transfer) = pending.transfer.take() {
        release_readback(&pending.versions, transfer.source, &pending.job);
        log::error!(
            "{}: source publication transfer failed: {why}",
            transfer.source
        );
    }
}

fn transfer_rgba(format: wgpu::TextureFormat, bytes: &mut [u8]) {
    if matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for texel in bytes.as_chunks_mut::<4>().0 {
            texel.swap(0, 2);
        }
    }
}

/// The padded row pitch and the mapped byte count of one part's staging copy.
fn staging_layout(size: Size<u32>) -> (u32, u64) {
    let row = (size.width * 4).div_ceil(256) * 256;
    (row, u64::from(row) * u64::from(size.height))
}

/// Records the copy of `texture` into a pooled staging `buffer`.
fn encode_staging_copy(
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    size: Size<u32>,
    buffer: &wgpu::Buffer,
) {
    let (row, copy_size) = staging_layout(size);
    // The copy leaves each row's padding unwritten. wgpu 27 zero-fills such
    // bytes of a read mapping on the CPU without flushing them, so on
    // non-coherent memory (Intel ANV) a dirty cache line straddling the end
    // of the data is later written back over a following copy into the
    // pooled buffer: the last texels of a publication came back stale.
    // Clearing the mapped range on the GPU first leaves no byte to fill.
    encoder.clear_buffer(buffer, 0, Some(copy_size));
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
    );
}

fn finish_transfer_part(
    pending: &Mutex<PendingTransfer>,
    index: usize,
    image: Option<crate::TransferImage>,
) {
    let completed = {
        let mut pending = pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.failed |= image.is_none();
        pending.images[index] = image;
        pending.remaining -= 1;
        if pending.remaining != 0 {
            return;
        }
        // A cancelled worker already released this job's reservation.
        // Its callbacks must leave a same-version retry alone.
        let Some(mut transfer) = pending.transfer.take() else {
            return;
        };
        if pending.failed {
            release_readback(&pending.versions, transfer.source, &pending.job);
            None
        } else {
            transfer.images = Arc::from(
                pending
                    .images
                    .iter_mut()
                    .map(Option::take)
                    .collect::<Option<Vec<_>>>()
                    .unwrap(),
            );
            Some((
                Arc::clone(&pending.job),
                transfer,
                Arc::clone(&pending.versions),
            ))
        }
    };
    if let Some((job, transfer, versions)) = completed {
        let _ = job.complete(&transfer);
        release_readback(&versions, transfer.source, &job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::transform::Homography;
    use iced_core::{Point, Rectangle};

    fn image(byte: u8) -> crate::TransferImage {
        crate::TransferImage {
            size: Size::new(1, 1),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: Arc::from([byte, 0, 0, 255]),
        }
    }

    fn version(content: u64) -> crate::node::SnapshotVersion {
        crate::node::SnapshotVersion {
            generation: 1,
            content,
            placement: 1,
        }
    }

    #[test]
    fn publication_readback_is_canonical_rgba_for_both_texture_orders() {
        let original = [11, 22, 33, 44, 55, 66, 77, 88];
        let mut rgba = original;
        transfer_rgba(wgpu::TextureFormat::Rgba8UnormSrgb, &mut rgba);
        assert_eq!(rgba, original);

        let mut bgra = original;
        transfer_rgba(wgpu::TextureFormat::Bgra8UnormSrgb, &mut bgra);
        assert_eq!(bgra, [33, 22, 11, 44, 77, 66, 55, 88]);
    }

    fn test_gpu(label: &'static str) -> crate::record::GpuContext {
        use iced_test::futures::futures::executor::block_on;
        block_on(async {
            let instance = {
                let _probe = crate::compositor::ProbeLock::acquire();
                wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                    flags: crate::compositor::instance_flags(),
                    ..Default::default()
                })
            };
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .ok()?;
            crate::compositor::request_gpu(
                &adapter,
                crate::compositor::headless_format(),
                None,
                iced_graphics::Shell::headless(),
                label,
            )
            .await
            .ok()
        })
        .expect("a GPU adapter")
    }

    fn upload_test_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: Size<u32>,
        format: wgpu::TextureFormat,
        seed: u8,
    ) -> (wgpu::Texture, Arc<wgpu::TextureView>, Vec<u8>) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("transfer pump test texture"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let raw_bytes: Vec<u8> = (0..size.width * size.height * 4)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
            .collect();
        queue.write_texture(
            texture.as_image_copy(),
            &raw_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        let view = Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let mut expected_rgba = raw_bytes;
        transfer_rgba(format, &mut expected_rgba);
        (texture, view, expected_rgba)
    }

    struct TestPublication {
        domain: Arc<crate::publication::Domain>,
        publisher_store: usize,
        reader_store: usize,
        _publisher_reg: crate::publication::StoreRegistration,
        _reader_reg: crate::publication::StoreRegistration,
        publisher: crate::effect::Publisher,
        _claim: crate::publication::Claim,
        source: crate::TextureCache,
    }

    impl TestPublication {
        fn new() -> Self {
            let domain = crate::publication::Domain::new();
            let publisher_store = 401;
            let reader_store = 402;
            let publisher_reg = domain.register_store(publisher_store);
            let reader_reg = domain.register_store(reader_store);
            let publisher = crate::effect::Publisher::window(iced_core::window::Id::unique());
            let claim = domain.claim(publisher_store, publisher);
            let source = crate::TextureCache::new();
            assert!(domain.demand(reader_store, &source, Some(publisher)));
            Self {
                domain,
                publisher_store,
                reader_store,
                _publisher_reg: publisher_reg,
                _reader_reg: reader_reg,
                publisher,
                _claim: claim,
                source,
            }
        }

        fn begin(
            &self,
            content: u64,
            part_sizes: &[Size<u32>],
        ) -> (
            crate::TransferSnapshot,
            Arc<crate::publication::Readback>,
            ReadbackReservations,
        ) {
            let mut x = 0.0_f32;
            let mut max_h = 1.0_f32;
            let mut parts = Vec::with_capacity(part_sizes.len());
            for size in part_sizes {
                let w = size.width as f32;
                let h = size.height as f32;
                parts.push(crate::node::Part {
                    rect: Rectangle::new(Point::new(x, 0.0), Size::new(w, h)),
                    size: *size,
                    own: Some([x, 0.0, x + w, h]),
                    grid: (0, 0),
                });
                x += w;
                max_h = max_h.max(h);
            }
            let announcement = crate::TransferSnapshot {
                source: self.source.id(),
                version: version(content),
                held: Some(crate::node::SourceHeld {
                    extent: Rectangle::new(Point::ORIGIN, Size::new(x.max(1.0), max_h)),
                    layout_origin: Point::ORIGIN,
                    scale: 1.0,
                    window_scale: 1.0,
                    parts,
                    to_root: Homography::IDENTITY,
                    placed: true,
                    source_frame: content,
                }),
                images: Arc::from([]),
                gpu_images: None,
            };
            assert!(
                self.domain
                    .publish_transfer(self.publisher_store, announcement.clone())
            );
            let job = crate::publication::Readback::begin(
                &self.domain,
                self.publisher_store,
                &announcement,
            )
            .expect("readback job starts for demanded source");
            let versions = Arc::new(Mutex::new(HashMap::from([(
                self.source.id(),
                Arc::clone(&job),
            )])));
            (announcement, job, versions)
        }

        fn resolved(&self) -> Option<Arc<crate::TransferSnapshot>> {
            self.domain.start_boundary(self.reader_store);
            self.domain
                .resolved_transfer_at_boundary(
                    self.reader_store,
                    self.source.id(),
                    Some(self.publisher),
                )
                .expect("demanded source stays valid")
                .map(|resolved| resolved.snapshot)
        }

        fn wait_resolved(
            &self,
            expected_content: u64,
            timeout: std::time::Duration,
        ) -> Arc<crate::TransferSnapshot> {
            let deadline = std::time::Instant::now() + timeout;
            loop {
                if let Some(snapshot) = self.resolved()
                    && snapshot.version.content == expected_content
                {
                    return snapshot;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for transfer version {expected_content}"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    struct GpuBusyWorkload {
        pipeline: wgpu::ComputePipeline,
        bind_group: wgpu::BindGroup,
        workgroups: u32,
        calibrated_ms: f64,
    }

    impl GpuBusyWorkload {
        #[allow(clippy::too_many_lines)]
        fn calibrated(device: &wgpu::Device, queue: &wgpu::Queue, target_ms: f64) -> Self {
            const WORKGROUPS: u32 = 64;
            const WORKGROUP_SIZE: u32 = 64;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("transfer pump busy workload"),
                source: wgpu::ShaderSource::Wgsl(
                    r"
struct Params {
    iterations: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x: u32 = id.x * 1664525u + 1013904223u;
    for (var i: u32 = 0u; i < params.iterations; i = i + 1u) {
        x = x * 1664525u + 1013904223u;
        x = x ^ (x >> 13u);
    }
    out[id.x] = x;
}
"
                    .into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("transfer pump busy workload"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("busy workload params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("busy workload output"),
                size: u64::from(WORKGROUPS * WORKGROUP_SIZE) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("busy workload bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

            let run_once = |iterations: u32| -> f64 {
                let mut uniform = [0_u8; 16];
                uniform[..4].copy_from_slice(&iterations.to_ne_bytes());
                queue.write_buffer(&params_buf, 0, &uniform);
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("busy workload pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(WORKGROUPS, 1, 1);
                }
                let start = std::time::Instant::now();
                let _ = queue.submit([encoder.finish()]);
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                start.elapsed().as_secs_f64() * 1_000.0
            };

            // Warm up once before calibrating.
            let _ = run_once(1_000);
            let mut iterations: u32 = 4_000;
            let mut measured_ms = 0.0;
            for _ in 0..16 {
                measured_ms = run_once(iterations);
                if measured_ms >= target_ms * 0.85 && measured_ms <= target_ms * 1.6 {
                    // Confirm once so a single OS scheduling stall under heavy
                    // parallel test load cannot under-calibrate the workload.
                    let confirm_ms = run_once(iterations);
                    measured_ms = measured_ms.min(confirm_ms);
                    if measured_ms >= target_ms * 0.85 {
                        break;
                    }
                }
                let ratio = (target_ms / measured_ms.max(0.05)).clamp(0.25, 4.0);
                let next =
                    ((f64::from(iterations) * ratio).round() as u64).clamp(1_000, 40_000_000);
                iterations = next as u32;
            }
            let mut uniform = [0_u8; 16];
            uniform[..4].copy_from_slice(&iterations.to_ne_bytes());
            queue.write_buffer(&params_buf, 0, &uniform);

            Self {
                pipeline,
                bind_group,
                workgroups: WORKGROUPS,
                calibrated_ms: measured_ms,
            }
        }

        fn submit(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("busy workload pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(self.workgroups, 1, 1);
            }
            let _ = queue.submit([encoder.finish()]);
        }
    }

    fn summarize_us(label: &str, samples_us: &mut [u128]) -> (f64, f64, f64) {
        assert_ne!(samples_us, []);
        samples_us.sort_unstable();
        let at = |p: f64| {
            let idx = (((samples_us.len() - 1) as f64) * p).round() as usize;
            samples_us[idx.min(samples_us.len() - 1)] as f64 / 1_000.0
        };
        let (p50, p95, max) = (at(0.50), at(0.95), at(1.00));
        eprintln!("  {label}: p50 = {p50:.3} ms, p95 = {p95:.3} ms, max = {max:.3} ms");
        (p50, p95, max)
    }

    /// A pooled staging buffer read back many times, alternating between two
    /// textures, returns each texture's bytes exactly. The copies leave each
    /// row's padding unwritten; on non-coherent memory (Intel ANV) wgpu's
    /// CPU zero-fill of those bytes could write a stale cache line back over
    /// the last texels of a later copy.
    #[test]
    #[ignore = "needs a GPU"]
    fn pooled_staging_reads_back_every_texel_on_reuse() {
        let gpu = test_gpu("staging reuse test");
        let (device, queue) = (&gpu.device, &gpu.queue);
        // 3 texels wide: 12 data bytes in each 256-byte row, so every row
        // and the end of the mapped range carry unwritten padding.
        let size = Size::new(3, 5);
        let sources = [
            upload_test_texture(device, queue, size, wgpu::TextureFormat::Rgba8Unorm, 1),
            upload_test_texture(device, queue, size, wgpu::TextureFormat::Rgba8Unorm, 101),
        ];
        let pool = StagingPool::new();
        let (row, copy_size) = staging_layout(size);
        for round in 0..64 {
            let (texture, _, expected) = &sources[round % 2];
            let buffer = pool.acquire(device, copy_size);
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encode_staging_copy(&mut encoder, texture, size, &buffer);
            let _ = queue.submit([encoder.finish()]);
            buffer
                .slice(..copy_size)
                .map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let mut read = Vec::new();
            {
                let mapped = buffer.slice(..copy_size).get_mapped_range();
                for y in 0..size.height as usize {
                    let start = y * row as usize;
                    read.extend_from_slice(&mapped[start..start + size.width as usize * 4]);
                }
            }
            buffer.unmap();
            // Exact: a copy moves bytes; nothing is computed.
            assert_eq!(&read, expected, "round {round}");
            pool.release(buffer);
        }
    }

    #[test]
    fn closing_a_transfer_pump_wakes_its_parked_worker_cleanly() {
        let pump = TransferPump::new();
        let inner = Arc::clone(&pump.inner);
        let (finished, completion) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while queue.pending.is_empty() && !queue.closed {
                queue = inner
                    .wake
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            assert!(queue.closed, "closing wakes the parked idle worker");
            finished.send(()).expect("the test receives completion");
        });
        *pump.worker.lock().unwrap() = Some(worker);

        drop(pump);
        completion.recv().expect("the joined worker completed");
    }

    #[test]
    fn multipart_callbacks_preserve_part_order_and_never_publish_partial_payloads() {
        let domain = crate::publication::Domain::new();
        let publisher_store = 301;
        let reader_store = 302;
        let _publisher_store = domain.register_store(publisher_store);
        let _reader_store = domain.register_store(reader_store);
        let publisher = crate::effect::Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(publisher_store, publisher);
        let source = crate::TextureCache::new();
        assert!(domain.demand(reader_store, &source, Some(publisher)));
        let parts = vec![
            crate::node::Part {
                rect: Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
                size: Size::new(1, 1),
                own: Some([0.0, 0.0, 1.0, 1.0]),
                grid: (0, 0),
            },
            crate::node::Part {
                rect: Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
                size: Size::new(1, 1),
                own: Some([1.0, 0.0, 2.0, 1.0]),
                grid: (1, 0),
            },
        ];
        let announcement = crate::TransferSnapshot {
            source: source.id(),
            version: version(1),
            held: Some(crate::node::SourceHeld {
                extent: Rectangle::new(Point::ORIGIN, Size::new(2.0, 1.0)),
                layout_origin: Point::ORIGIN,
                scale: 1.0,
                window_scale: 1.0,
                parts: parts.clone(),
                to_root: Homography::IDENTITY,
                placed: true,
                source_frame: 7,
            }),
            images: Arc::from([]),
            gpu_images: None,
        };
        assert!(domain.publish_transfer(publisher_store, announcement.clone()));
        let job =
            crate::publication::Readback::begin(&domain, publisher_store, &announcement).unwrap();
        let versions = Arc::new(Mutex::new(HashMap::from([(source.id(), Arc::clone(&job))])));
        let pending = Arc::new(Mutex::new(PendingTransfer {
            job,
            transfer: Some(announcement.clone()),
            images: vec![None, None],
            remaining: 2,
            failed: false,
            versions: Arc::clone(&versions),
        }));

        // Complete the second part first. Nothing is eligible until the
        // first part also completes.
        finish_transfer_part(&pending, 1, Some(image(0x22)));
        domain.start_boundary(reader_store);
        assert!(
            domain
                .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
                .unwrap()
                .is_none()
        );
        let next = crate::TransferSnapshot {
            version: version(2),
            ..announcement
        };
        assert!(domain.publish_transfer(publisher_store, next.clone()));
        finish_transfer_part(&pending, 0, Some(image(0x11)));
        domain.start_boundary(reader_store);
        assert!(versions.lock().unwrap().is_empty());
        let complete = domain
            .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(complete.snapshot.images[0].bytes[0], 0x11);
        assert_eq!(complete.snapshot.images[1].bytes[0], 0x22);
        assert_eq!(complete.snapshot.held.as_ref().unwrap().parts, parts);

        // One failed/cancelled part makes the whole next version
        // ineligible; the previously complete pair remains selected.
        let job = crate::publication::Readback::begin(&domain, publisher_store, &next).unwrap();
        let failed = Arc::new(Mutex::new(PendingTransfer {
            transfer: Some(next),
            images: vec![None, None],
            remaining: 2,
            failed: false,
            job,
            versions: Arc::new(Mutex::new(HashMap::new())),
        }));
        finish_transfer_part(&failed, 1, None);
        finish_transfer_part(&failed, 0, Some(image(0x33)));
        domain.start_boundary(reader_store);
        let selected = domain
            .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&complete.snapshot, &selected.snapshot));
    }

    #[test]
    fn closing_a_transfer_pump_while_in_backoff_wakes_immediately_and_fails_pending() {
        let pub_ctx = TestPublication::new();
        let (announcement, job, versions) = pub_ctx.begin(1, &[Size::new(2, 2)]);
        let pending = Arc::new(Mutex::new(PendingTransfer {
            transfer: Some(announcement),
            images: vec![None],
            remaining: 1,
            failed: false,
            job,
            versions: Arc::clone(&versions),
        }));

        let pump = TransferPump::new();
        let inner = Arc::clone(&pump.inner);
        let (entered_sleep, wait_sleep) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut batch = vec![pending];
            let queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
            entered_sleep
                .send(())
                .expect("test waits until worker enters backoff sleep");
            let (mut queue, _) = inner
                .wake
                .wait_timeout_while(queue, std::time::Duration::from_secs(10), |queue| {
                    !queue.closed && queue.ready.is_empty() && queue.pending.is_empty()
                })
                .unwrap_or_else(PoisonError::into_inner);
            assert!(queue.closed, "drop must interrupt wait_timeout_while");
            let queued = std::mem::take(&mut queue.pending);
            let ready = std::mem::take(&mut queue.ready);
            drop(queue);
            fail_on_close(std::mem::take(&mut batch), queued, ready);
        });
        *pump.worker.lock().unwrap() = Some(worker);
        wait_sleep.recv().expect("worker entered backoff sleep");

        let start = std::time::Instant::now();
        drop(pump);
        assert!(
            start.elapsed() < std::time::Duration::from_millis(250),
            "dropping TransferPump must wake the backoff sleep immediately, not wait on the timer"
        );
        assert!(
            versions.lock().unwrap().is_empty(),
            "closing must release in-flight readback reservations"
        );
        assert!(
            pub_ctx.resolved().is_none(),
            "cancelled readback must not publish a payload"
        );
    }

    /// Single-frame / headless publication: with zero UI-thread `device.poll`
    /// calls, the pump worker drives completion via non-blocking
    /// `PollType::Poll` and publishes byte-exact canonical RGBA parts for both
    /// RGBA and BGRA textures.
    #[test]
    #[ignore = "needs a GPU"]
    fn transfer_pump_completes_readback_without_ui_polling() {
        let gpu = test_gpu("transfer pump worker poll test");
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pump = TransferPump::new();
        let pub_ctx = TestPublication::new();

        let size_a = Size::new(5, 4);
        let size_b = Size::new(7, 3);
        let (_tex_a, view_a, expected_a) = upload_test_texture(
            device,
            queue,
            size_a,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            13,
        );
        let (_tex_b, view_b, expected_b) = upload_test_texture(
            device,
            queue,
            size_b,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            79,
        );

        let (announcement, job, versions) = pub_ctx.begin(1, &[size_a, size_b]);
        assert!(pump.submit_readback(
            device,
            queue,
            announcement,
            job,
            Arc::clone(&versions),
            vec![
                ReadbackPart {
                    view: view_a,
                    size: size_a,
                    scale: 1.0,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                },
                ReadbackPart {
                    view: view_b,
                    size: size_b,
                    scale: 1.0,
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                },
            ],
        ));

        // Zero `device.poll` calls on this thread: the pump worker alone drives completion.
        let snapshot = pub_ctx.wait_resolved(1, std::time::Duration::from_secs(2));
        assert_eq!(snapshot.images.len(), 2);
        assert_eq!(snapshot.images[0].bytes.as_ref(), expected_a.as_slice());
        assert_eq!(snapshot.images[1].bytes.as_ref(), expected_b.as_slice());
        assert!(versions.lock().unwrap().is_empty());
    }

    /// When the UI thread calls `device.poll(...)`, `wgpu` executes `map_async`
    /// callbacks on the UI thread. The callback must only record readiness and
    /// wake the worker; unpacking, BGRA→RGBA swizzling, unmapping and
    /// publication completion must execute strictly on the pump worker thread.
    #[test]
    #[ignore = "needs a GPU"]
    fn transfer_pump_ui_poll_offloads_unpacking_to_worker_thread() {
        let gpu = test_gpu("transfer pump ui offload test");
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pump = TransferPump::new();
        let pub_ctx = TestPublication::new();

        // Phase 1: force the `map_async` callback to run synchronously on this
        // (UI) thread BEFORE the worker is spawned, proving it only queues a
        // `ReadyPart` without unpacking or completing the publication.
        let size = Size::new(19, 13);
        let (tex, view, expected) =
            upload_test_texture(device, queue, size, wgpu::TextureFormat::Bgra8UnormSrgb, 41);
        let (announcement, job, versions) = pub_ctx.begin(1, &[size]);
        let pending = Arc::new(Mutex::new(PendingTransfer {
            transfer: Some(announcement),
            images: vec![None],
            remaining: 1,
            failed: false,
            job,
            versions: Arc::clone(&versions),
        }));
        let (row, copy_size) = staging_layout(size);
        let buffer = pump.acquire_staging(device, copy_size);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encode_staging_copy(&mut encoder, &tex, size, &buffer);
        let _ = queue.submit([encoder.finish()]);
        let guard = MapCallbackGuard {
            inner: Arc::clone(&pump.inner),
            part: Some(ReadyPart {
                pending: Arc::clone(&pending),
                index: 0,
                buffer: Arc::clone(&buffer),
                copy_size,
                row,
                size,
                scale: 1.0,
                format: wgpu::TextureFormat::Bgra8UnormSrgb,
                mapped: false,
            }),
        };
        buffer
            .slice(..copy_size)
            .map_async(wgpu::MapMode::Read, move |result| {
                guard.finish(result.is_ok());
            });

        // Drive the mapping callback strictly on this UI thread.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(
            pump.inner.queue.lock().unwrap().ready.len(),
            1,
            "UI-thread map_async callback must hand off ReadyPart to the worker queue"
        );
        assert!(
            pub_ctx.resolved().is_none(),
            "UI-thread map_async callback must not unpack or complete publication on the UI thread"
        );

        // Now start the worker and enqueue: the worker drains `ready`,
        // unpacks/swizzles on `"luminate-publication-transfer"` and completes.
        assert!(pump.ensure_worker(device));
        assert!(pump.enqueue(pending));
        let snapshot = pub_ctx.wait_resolved(1, std::time::Duration::from_secs(2));
        assert_eq!(snapshot.images[0].bytes.as_ref(), expected.as_slice());
        assert!(versions.lock().unwrap().is_empty());

        // Phase 2: with the worker running, submit several readbacks while the
        // UI thread polls `PollType::Poll` concurrently.
        for round in 2_u64..=9 {
            let (announcement, job, versions) = pub_ctx.begin(round, &[size]);
            assert!(pump.submit_readback(
                device,
                queue,
                announcement,
                job,
                Arc::clone(&versions),
                vec![ReadbackPart {
                    view: Arc::clone(&view),
                    size,
                    scale: 1.0,
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                }],
            ));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let snapshot = loop {
                let _ = device.poll(wgpu::PollType::Poll);
                if let Some(snapshot) = pub_ctx.resolved()
                    && snapshot.version.content == round
                {
                    break snapshot;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for round {round}"
                );
                std::thread::sleep(std::time::Duration::from_micros(200));
            };
            assert_eq!(snapshot.images[0].bytes.as_ref(), expected.as_slice());
            assert!(versions.lock().unwrap().is_empty());
        }
    }

    /// Dropping `TransferPump` while a GPU readback is queued behind a slow
    /// workload must wake the worker immediately (not waiting on the GPU fence
    /// or backoff timers), release the reservation, and let any late callback
    /// unmap cleanly when the device finishes later.
    #[test]
    #[ignore = "needs a GPU"]
    fn drop_with_in_flight_gpu_readback_completes_promptly_without_deadlock() {
        let gpu = test_gpu("transfer pump in-flight drop test");
        assert!(
            gpu.compute,
            "GPU compute shaders required for workload test"
        );
        let (device, queue) = (&gpu.device, &gpu.queue);
        let workload = GpuBusyWorkload::calibrated(device, queue, 25.0);
        let pub_ctx = TestPublication::new();

        let size = Size::new(8, 8);
        let (_tex, view, _) =
            upload_test_texture(device, queue, size, wgpu::TextureFormat::Rgba8UnormSrgb, 9);
        let (announcement, job, versions) = pub_ctx.begin(1, &[size]);

        let pump = TransferPump::new();
        // Queue heavy GPU work first so the readback stays in flight when `pump` drops.
        workload.submit(device, queue);
        workload.submit(device, queue);
        assert!(pump.submit_readback(
            device,
            queue,
            announcement,
            job,
            Arc::clone(&versions),
            vec![ReadbackPart {
                view,
                size,
                scale: 1.0,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
            }],
        ));

        let drop_start = std::time::Instant::now();
        drop(pump);
        let drop_elapsed = drop_start.elapsed();
        assert!(
            drop_elapsed < std::time::Duration::from_millis(50),
            "dropping TransferPump with in-flight GPU work took {drop_elapsed:?} (expected < 50 ms)"
        );
        assert!(
            versions.lock().unwrap().is_empty(),
            "in-flight readback reservation must be released on drop"
        );

        // Let the GPU finish so orphaned `map_async` callbacks fire after drop.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(
            pub_ctx.resolved().is_none(),
            "late callbacks after TransferPump::drop must not publish cancelled work"
        );
    }

    fn is_software_gpu(gpu: &crate::record::GpuContext) -> bool {
        gpu.is_software_adapter
            || gpu.is_lavapipe
            || gpu.is_llvmpipe_gl
            || std::env::var("LIBGL_ALWAYS_SOFTWARE").as_deref() == Ok("1")
            || std::env::var("VK_DRIVER_FILES").is_ok_and(|v| v.contains("lvp"))
            || std::env::var("VK_ICD_FILENAMES").is_ok_and(|v| v.contains("lvp"))
    }

    /// Real-GPU Vulkan contention regression test for Issue 15:
    /// while `TransferPump` polls an in-flight readback queued behind a
    /// calibrated ~12 ms GPU workload, UI-thread `queue.submit` (`device.fence`
    /// write lock) and `buffer.destroy` (`device.snatchable_lock` write lock)
    /// must remain sub-millisecond rather than stalling for 4–15 ms behind a
    /// blocking `PollType::Wait`.
    #[test]
    #[ignore = "needs a GPU"]
    fn transfer_pump_does_not_stall_ui_submit_or_destroy_under_gpu_load() {
        const ROUNDS: u64 = 12;

        let gpu = test_gpu("transfer pump contention regression test");
        assert!(
            gpu.compute,
            "GPU compute shaders required for workload test"
        );
        let (device, queue) = (&gpu.device, &gpu.queue);
        let workload = GpuBusyWorkload::calibrated(device, queue, 12.0);
        let pump = TransferPump::new();
        let pub_ctx = TestPublication::new();

        let size = Size::new(16, 16);
        let (_tex, view, expected) =
            upload_test_texture(device, queue, size, wgpu::TextureFormat::Bgra8UnormSrgb, 29);

        let mut submit_us = Vec::new();
        let mut destroy_us = Vec::new();
        let mut readback_us = Vec::new();

        for round in 1..=ROUNDS {
            let (announcement, job, versions) = pub_ctx.begin(round, &[size]);
            // Queue the ~12 ms compute workload immediately before the readback
            // so the pump worker must poll across the full GPU execution window.
            workload.submit(device, queue);
            let readback_start = std::time::Instant::now();
            assert!(pump.submit_readback(
                device,
                queue,
                announcement,
                job,
                Arc::clone(&versions),
                vec![ReadbackPart {
                    view: Arc::clone(&view),
                    size,
                    scale: 1.0,
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                }],
            ));

            // Concurrently hammer UI-thread `queue.submit` and `buffer.destroy`
            // while the GPU workload + readback are in flight.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let snapshot = loop {
                let encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let cmd = encoder.finish();
                let t0 = std::time::Instant::now();
                let _ = queue.submit([cmd]);
                submit_us.push(t0.elapsed().as_micros());

                let temp = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ui destroy probe"),
                    size: 256,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let t1 = std::time::Instant::now();
                temp.destroy();
                destroy_us.push(t1.elapsed().as_micros());

                if let Some(snapshot) = pub_ctx.resolved()
                    && snapshot.version.content == round
                {
                    break snapshot;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for readback in round {round}"
                );
                std::thread::sleep(std::time::Duration::from_micros(500));
            };
            readback_us.push(readback_start.elapsed().as_micros());
            assert_eq!(snapshot.images[0].bytes.as_ref(), expected.as_slice());
            assert!(versions.lock().unwrap().is_empty());
        }

        eprintln!(
            "Issue 15 contention test (calibrated GPU workload = {:.2} ms, rounds = {ROUNDS}, samples = {}):",
            workload.calibrated_ms,
            submit_us.len()
        );
        let (_, submit_p95, submit_max) = summarize_us("UI queue.submit ", &mut submit_us);
        let (_, destroy_p95, destroy_max) = summarize_us("UI buffer.destroy", &mut destroy_us);
        let _ = summarize_us("Readback total  ", &mut readback_us);

        let software_gpu = is_software_gpu(&gpu);
        let min_probes = if software_gpu {
            usize::try_from(ROUNDS).unwrap_or(1)
        } else {
            50
        };
        assert!(
            submit_us.len() >= min_probes,
            "expected >= {min_probes} concurrent UI probes while GPU was busy, got {}",
            submit_us.len()
        );
        let (p95_budget, max_budget) = if software_gpu {
            (2.0, 10.0)
        } else {
            (1.0, 2.0)
        };
        assert!(
            submit_p95 < p95_budget && submit_max < max_budget,
            "UI queue.submit stalled under TransferPump polling: p95={submit_p95:.3} ms, max={submit_max:.3} ms"
        );
        assert!(
            destroy_p95 < p95_budget && destroy_max < max_budget,
            "UI buffer.destroy stalled under TransferPump polling: p95={destroy_p95:.3} ms, max={destroy_max:.3} ms"
        );
    }
}
