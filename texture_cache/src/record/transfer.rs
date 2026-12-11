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

struct PumpQueue {
    pending: Vec<(Arc<Mutex<PendingTransfer>>, Option<wgpu::SubmissionIndex>)>,
    closed: bool,
}

struct PumpInner {
    queue: Mutex<PumpQueue>,
    wake: Condvar,
    staging: Arc<StagingPool>,
}

/// Per-device parked-when-idle GPU readback completion driver.
///
/// Lazily starts at most one background thread per `wgpu::Device` on the
/// first foreign transfer, parks on a `Condvar` whenever zero readbacks
/// are in flight, and waits on GPU submission fences with bounded backoff
/// only while readbacks are actually pending.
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

    fn staging_pool(&self) -> Arc<StagingPool> {
        Arc::clone(&self.inner.staging)
    }

    /// Encodes copies for `recorded`, registers map callbacks and enqueues the
    /// pending multipart transfer for completion on the pump thread.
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
        let submission = queue.submit([encoder.finish()]);
        let staging = self.staging_pool();
        for (index, buffer, copy_size, row, size, scale, format) in maps {
            let mapped = Arc::clone(&buffer);
            let pending = Arc::clone(&pending);
            let staging = Arc::clone(&staging);
            buffer
                .slice(..copy_size)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let image = result.ok().map(|()| {
                        let mapped_bytes = mapped.slice(..copy_size).get_mapped_range();
                        let mut bytes =
                            Vec::with_capacity(size.width as usize * size.height as usize * 4);
                        for y in 0..size.height {
                            let start = y as usize * row as usize;
                            bytes.extend_from_slice(
                                &mapped_bytes[start..start + size.width as usize * 4],
                            );
                        }
                        transfer_rgba(format, &mut bytes);
                        drop(mapped_bytes);
                        mapped.unmap();
                        crate::TransferImage {
                            size,
                            scale,
                            encoding: crate::WGPU_TRANSFER_ENCODING,
                            bytes: Arc::from(bytes),
                        }
                    });
                    if image.is_some() {
                        staging.release(mapped);
                    }
                    finish_transfer_part(&pending, index, image);
                });
        }
        self.enqueue(device, pending, submission)
    }

    fn enqueue(
        &self,
        device: &wgpu::Device,
        pending: Arc<Mutex<PendingTransfer>>,
        submission: wgpu::SubmissionIndex,
    ) -> bool {
        let mut worker_slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if worker_slot.is_none() {
            let inner = Arc::clone(&self.inner);
            let device = device.clone();
            let Ok(handle) = std::thread::Builder::new()
                .name("luminate-publication-transfer".into())
                .spawn(move || run_transfer_pump(&inner, &device))
            else {
                fail_pending_transfer(&pending, "the GPU completion worker could not start");
                return false;
            };
            *worker_slot = Some(handle);
        }
        {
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
            queue.pending.push((pending, Some(submission)));
            self.inner.wake.notify_one();
        }
        true
    }
}

fn run_transfer_pump(inner: &PumpInner, device: &wgpu::Device) {
    loop {
        let mut batch = {
            let mut queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while queue.pending.is_empty() && !queue.closed {
                queue = inner
                    .wake
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if queue.closed {
                for (pending, _) in queue.pending.drain(..) {
                    fail_pending_transfer(&pending, "the device closed before GPU completion");
                }
                return;
            }
            std::mem::take(&mut queue.pending)
        };
        let mut backoff_ms: u64 = 1;
        loop {
            let latest_submission = batch.iter().rev().find_map(|(_, sub)| sub.clone());
            let poll_result = if let Some(submission_index) = latest_submission {
                device.poll(wgpu::PollType::Wait {
                    submission_index: Some(submission_index),
                    timeout: Some(std::time::Duration::from_millis(backoff_ms.min(16))),
                })
            } else {
                device.poll(wgpu::PollType::Poll)
            };
            match poll_result {
                Ok(_) | Err(wgpu::PollError::Timeout) => {}
                Err(error) => {
                    let why = format!("GPU completion poll returned {error:?}");
                    for (pending, _) in batch {
                        fail_pending_transfer(&pending, &why);
                    }
                    break;
                }
            }
            batch.retain(|(pending, _)| {
                pending
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remaining
                    != 0
            });
            {
                let mut queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
                if queue.closed {
                    for (pending, _) in batch.into_iter().chain(queue.pending.drain(..)) {
                        fail_pending_transfer(&pending, "the device closed before GPU completion");
                    }
                    return;
                }
                if !queue.pending.is_empty() {
                    batch.append(&mut queue.pending);
                    backoff_ms = 1;
                }
            }
            if batch.is_empty() {
                break;
            }
            backoff_ms = backoff_ms.saturating_mul(2).min(16);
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

    /// A pooled staging buffer read back many times, alternating between two
    /// textures, returns each texture's bytes exactly. The copies leave each
    /// row's padding unwritten; on non-coherent memory (Intel ANV) wgpu's
    /// CPU zero-fill of those bytes could write a stale cache line back over
    /// the last texels of a later copy.
    #[test]
    #[ignore = "needs a GPU"]
    fn pooled_staging_reads_back_every_texel_on_reuse() {
        use iced_test::futures::futures::executor::block_on;
        let gpu = block_on(async {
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
                "staging reuse test",
            )
            .await
            .ok()
        })
        .expect("a GPU adapter");
        let (device, queue) = (&gpu.device, &gpu.queue);
        // 3 texels wide: 12 data bytes in each 256-byte row, so every row
        // and the end of the mapped range carry unwritten padding.
        let size = Size::new(3, 5);
        let texture = |seed: u8| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let bytes: Vec<u8> = (0..size.width * size.height * 4)
                .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
                .collect();
            queue.write_texture(
                texture.as_image_copy(),
                &bytes,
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
            (texture, bytes)
        };
        let sources = [texture(1), texture(101)];
        let pool = StagingPool::new();
        let (row, copy_size) = staging_layout(size);
        for round in 0..64 {
            let (texture, expected) = &sources[round % 2];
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
}
