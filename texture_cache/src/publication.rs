//! Application-owned cross-renderer publication domains.

use std::collections::{HashMap, HashSet};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak,
};

use iced_core::layout::{self, Layout};
use iced_core::mouse;
use iced_core::overlay;
use iced_core::renderer;
use iced_core::widget::{Operation, Tree, tree};
use iced_core::{Clipboard, Element, Event, Length, Rectangle, Shell, Size, Widget};
use iced_runtime::futures::Subscription;
use iced_runtime::futures::futures::stream::{self, Stream};
use iced_runtime::{Action, Task, task, window};

use crate::effect::Publisher;
use crate::wake::WakeSignal;

/// The exact cache-storage arithmetic used by a transported RGBA8 image.
/// Byte order alone is insufficient: wgpu's sRGB texture encodes a linear
/// premultiplied channel, while tiny-skia premultiplies an encoded channel.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferEncoding {
    /// `encode(linear_rgb * alpha)`, as stored by an sRGB wgpu cache.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    LinearPremultipliedEncodedSrgbRgba8,
    /// `encode(linear_rgb) * alpha`, as stored by tiny-skia.
    EncodedSrgbPremultipliedRgba8,
}

/// One immutable texture part of a complete source publication.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub(crate) struct TransferImage {
    pub(crate) size: iced_core::Size<u32>,
    pub(crate) scale: f32,
    pub(crate) encoding: TransferEncoding,
    pub(crate) bytes: Arc<[u8]>,
}

impl TransferImage {
    /// Bytes in `target`'s storage arithmetic. Same-encoding transport is
    /// byte-identical. Cross-backend conversion is explicit and happens
    /// once at the receiver's cache boundary.
    pub(crate) fn bytes_for(&self, target: TransferEncoding) -> Arc<[u8]> {
        if self.encoding == target {
            return Arc::clone(&self.bytes);
        }
        Arc::from(convert_storage(&self.bytes, self.encoding, target))
    }
}

fn srgb_decode_f64(encoded: f64) -> f64 {
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode_f64(linear: f64) -> f64 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round_byte(steps: f64) -> u8 {
    (steps + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn convert_storage(bytes: &[u8], source: TransferEncoding, target: TransferEncoding) -> Vec<u8> {
    if source == target {
        return bytes.to_vec();
    }
    let cap = iced_animate::__internal::premultiplied::srgb_cap();
    let mut converted = bytes.to_vec();
    for texel in converted.as_chunks_mut::<4>().0 {
        let alpha = texel[3];
        if alpha == 0 {
            texel[..3].fill(0);
            continue;
        }
        let a = f64::from(alpha) / 255.0;
        let alpha_cap = cap[usize::from(alpha)];
        for channel in &mut texel[..3] {
            *channel = match (source, target) {
                (
                    TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                    TransferEncoding::EncodedSrgbPremultipliedRgba8,
                ) => {
                    if *channel >= alpha_cap {
                        alpha
                    } else {
                        let straight = (srgb_decode_f64(f64::from(*channel) / 255.0) / a).min(1.0);
                        round_byte(255.0 * srgb_encode_f64(straight) * a)
                    }
                }
                (
                    TransferEncoding::EncodedSrgbPremultipliedRgba8,
                    TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                ) => {
                    let p = (*channel).min(alpha);
                    let straight = (f64::from(p) / f64::from(alpha)).min(1.0);
                    let byte = round_byte(255.0 * srgb_encode_f64(srgb_decode_f64(straight) * a));
                    iced_animate::__internal::premultiplied::srgb_store(byte, alpha)
                }
                _ => unreachable!("equal encodings returned above"),
            };
        }
    }
    converted
}

/// Process-unique monotonic identifier for one `wgpu::Device`.
///
/// `wgpu::Device::eq` compares only the internal handle ID and ignores the
/// instance context, so two separate `wgpu::Instance` / `VkDevice` instances
/// can compare equal. Assigning a fresh `GpuDeviceId` per `request_gpu` call
/// ensures only sibling windows forked from the same `GpuContext` share a
/// device identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GpuDeviceId(std::num::NonZeroU64);

impl GpuDeviceId {
    #[cfg(any(feature = "wgpu", test))]
    pub(crate) fn next() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = next_id(&NEXT);
        Self(std::num::NonZeroU64::new(id).expect("monotonic GPU device id is non-zero"))
    }

    #[cfg(any(test, feature = "internal-testing"))]
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) const fn get(self) -> u64 {
        self.0.get()
    }
}

/// One immutable GPU texture part published for zero-copy same-device sharing.
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone)]
pub(crate) struct GpuTransferPart {
    pub(crate) view: crate::stored_view::StoredView,
    pub(crate) size: iced_core::Size<u32>,
    pub(crate) scale: f32,
    pub(crate) format: wgpu::TextureFormat,
}

/// Complete set of immutable GPU texture parts belonging to one `GpuDeviceId`.
#[cfg(feature = "wgpu")]
#[derive(Debug, Clone)]
pub(crate) struct GpuTransferImages {
    pub(crate) device_id: GpuDeviceId,
    pub(crate) parts: Arc<[GpuTransferPart]>,
}

/// What foreign transport work a source version still needs at a publisher's
/// frame boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TransferNeed {
    /// At least one same-device foreign GPU reader needs this version's
    /// zero-copy GPU texture handles.
    pub(crate) gpu_share: bool,
    /// At least one foreign reader (software, cross-device GPU, or untyped
    /// demand) needs this version's host RGBA bytes.
    pub(crate) host_bytes: bool,
}

impl TransferNeed {
    pub(crate) const fn any(self) -> bool {
        self.gpu_share || self.host_bytes
    }
}

/// Pixels, dimensions, source metadata and coherent Vc/Vp transported as one
/// complete unit. No field becomes eligible before every image is present.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub(crate) struct TransferSnapshot {
    pub(crate) source: crate::TextureCacheId,
    pub(crate) version: crate::node::SnapshotVersion,
    /// `None` is a complete publication of a closed/unavailable source. It
    /// is distinct from a transfer that has not completed yet.
    pub(crate) held: Option<crate::node::SourceHeld>,
    pub(crate) images: Arc<[TransferImage]>,
    /// Zero-copy GPU views for sibling windows on the publisher's `GpuDeviceId`.
    #[cfg(feature = "wgpu")]
    pub(crate) gpu_images: Option<GpuTransferImages>,
}

/// A cross-renderer source-publication domain owned by an application.
///
/// A normal luminate compositor owns one automatically, shared by every
/// window renderer it creates. An application that deliberately connects
/// renderers from different compositors, devices or backends keeps an
/// explicit scope and creates its publisher identities with
/// [`publisher`](Self::publisher).
///
/// Dropping the scope does not invalidate a live publishing widget: its
/// claim retains the resolved domain until the widget leaves the tree. A
/// scoped [`Publisher`] token alone does not retain anything. If the scope
/// and every claim are gone before that token is used, the publisher is
/// explicitly unavailable; it never silently binds to another application's
/// default domain.
#[derive(Clone)]
pub struct PublicationScope {
    domain: Arc<Domain>,
}

impl PublicationScope {
    /// A new independent application domain.
    #[must_use]
    pub fn new() -> Self {
        Self {
            domain: Domain::new(),
        }
    }

    /// Names `window` inside this application domain.
    #[must_use]
    pub fn publisher(&self, window: iced_core::window::Id) -> Publisher {
        Publisher::in_domain(window, self.domain.id)
    }

    /// Events that can change a source read in this application. Map each
    /// item to an inert application message; iced redraws after delivering
    /// it. Unlike a process-global wake, this subscription is scope-local.
    pub fn wakes(&self) -> Subscription<()> {
        Subscription::run_with(self.domain.id, |id| {
            let domain = read(directory()).get(id).cloned().unwrap_or_default();
            publication_events(domain)
        })
    }

    /// A long-lived scope-local task that redraws all application windows
    /// after demands, completed transfers and claim changes. Batch it with
    /// the task returned by application boot; it does not replace an app's
    /// subscription.
    pub fn wake_task<Message: Send + 'static>(&self) -> Task<Message> {
        Task::stream(publication_events(Arc::downgrade(&self.domain)))
            .then(|()| task::effect(Action::Window(window::Action::RedrawAll)))
    }

    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) async fn wait_for_complete(
        &self,
        publisher: Publisher,
        source: crate::TextureCacheId,
    ) {
        let in_scope = publisher.domain().is_none_or(|id| id == self.domain.id);
        if !in_scope {
            return;
        }
        loop {
            let (ready, seen) = {
                let state = lock(&self.domain.state);
                let ready = state
                    .registrations
                    .keys()
                    .filter_map(|&(store, window)| (window == publisher.id()).then_some(store))
                    .any(|store| {
                        let key = (store, source);
                        let host_ready = !state.wants_host_transfer(key)
                            || state
                                .payloads
                                .get(&key)
                                .is_some_and(|payload| host_transfer_is_complete(payload.as_ref()));
                        let gpu_ready =
                            !state.wants_gpu_share(key) || state.gpu_payload_complete(key);
                        let has_any =
                            state.payloads.contains_key(&key) || state.has_gpu_payload(key);
                        has_any && host_ready && gpu_ready
                    });
                (ready, self.domain.finished())
            };
            if ready {
                return;
            }
            self.domain.wakes.changed_after(seen).await;
        }
    }
}

impl Default for PublicationScope {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PublicationScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublicationScope")
            .field("id", &self.domain.id)
            .finish_non_exhaustive()
    }
}

/// One application's claims, publications, transfers and subscriptions.
///
/// More fields arrive with the registry milestone. Keeping the identity and
/// ownership here first prevents claims from being accidentally built on a
/// process singleton or renderer address.
pub(crate) struct Domain {
    id: u64,
    state: Mutex<State>,
    wakes: Arc<WakeSignal>,
}

type SourceKey = (usize, crate::TextureCacheId);
type PayloadMap = Arc<HashMap<SourceKey, Arc<TransferSnapshot>>>;

#[derive(Default)]
struct State {
    next_registration: u64,
    stores: HashMap<usize, StoreState>,
    /// The domain is selected before a claim is made. Scoped and unscoped
    /// handles for the same window share one registration within it.
    registrations: HashMap<(usize, iced_core::window::Id), RegistrationState>,
    /// Latest coherent metadata visible to the publishing store itself.
    /// Its immutable textures already exist there, so it need not wait for
    /// host images. A foreign reader never consults this map.
    local_payloads: PayloadMap,
    /// Latest fully transported host-byte payload visible to foreign stores
    /// (software, cross-device GPU, or untyped test demand), plus closed
    /// publications.
    payloads: PayloadMap,
    /// Latest zero-copy GPU payload visible to foreign stores on the
    /// publisher's own `GpuDeviceId`, plus closed publications.
    #[cfg(feature = "wgpu")]
    gpu_payloads: PayloadMap,
    /// Identity of uninterrupted foreign host-readback demand for an open
    /// source generation.
    readback_epochs: HashMap<SourceKey, u64>,
    /// Source handles requested by readers, keyed by the eligible publisher
    /// store. Keeping the request separate from completion is what lets an
    /// idle publisher capture a source that had no local snapshot reader.
    demands: HashMap<(usize, crate::TextureCacheId), crate::TextureCache>,
    interests: HashMap<(usize, crate::TextureCacheId), DemandInterests>,
    /// Keys a reader may need again when capturing the preceding frame.
    reader_keys: HashMap<usize, HashSet<SourceKey>>,
    boundaries: HashMap<usize, FrozenState>,
}

struct DemandInterests {
    source: crate::TextureCache,
    readers: HashMap<u64, InterestReader>,
}

#[derive(Clone, Copy)]
struct InterestReader {
    reader_store: usize,
    reader_device: Option<GpuDeviceId>,
    publisher: Option<iced_core::window::Id>,
    uses_placement: bool,
    demand: crate::node::DemandRegion,
}

/// One reader tree's exact demand lifetime. Dropping the last instance
/// removes the publisher work immediately; keeping a TextureCache handle is
/// not itself a read interest.
#[doc(hidden)]
pub(crate) struct PublicationInterest {
    request: InterestRequest,
    leases: Vec<DemandLease>,
}

impl std::fmt::Debug for PublicationInterest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublicationInterest")
            .field("reader_store", &self.request.reader_store)
            .field("source", &self.request.source)
            .field("publisher", &self.request.publisher)
            .field("uses_placement", &self.request.uses_placement)
            .field("leases", &self.leases.len())
            .finish()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct InterestRequest {
    reader_store: usize,
    reader_device: Option<GpuDeviceId>,
    source: crate::TextureCacheId,
    publisher: Option<Publisher>,
    uses_placement: bool,
}

struct DemandLease {
    domain: Arc<Domain>,
    target: usize,
    source: crate::TextureCacheId,
    serial: u64,
}

impl Drop for DemandLease {
    fn drop(&mut self) {
        self.domain
            .release_interest(self.target, self.source, self.serial);
    }
}

/// A coalesced source request, whether any live reader's mapping consumes
/// source placement (Vp), whether any of its readers lives in another store
/// and therefore needs a transported pixel payload, and the coalesced source
/// regions demanded by its readers.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub(crate) struct PublicationDemand {
    pub(crate) source: crate::TextureCache,
    pub(crate) uses_placement: bool,
    pub(crate) requires_transfer: bool,
    pub(crate) regions: Vec<crate::node::DemandRegion>,
}

fn coalesce_regions(
    dst: &mut Vec<crate::node::DemandRegion>,
    src: impl IntoIterator<Item = crate::node::DemandRegion>,
) {
    if matches!(dst.as_slice(), [crate::node::DemandRegion::Whole]) {
        return;
    }
    for region in src {
        if matches!(region, crate::node::DemandRegion::Whole) {
            dst.clear();
            dst.push(crate::node::DemandRegion::Whole);
            return;
        }
        if !dst.contains(&region) {
            dst.push(region);
        }
    }
}

/// Whether `demand` is already represented in the coalesced `regions` set
/// (order-independent: `Whole` covers everything, and a bounded region is
/// covered when present in `regions`).
fn demand_covered_by(
    regions: &[crate::node::DemandRegion],
    demand: crate::node::DemandRegion,
) -> bool {
    matches!(regions, [crate::node::DemandRegion::Whole])
        || (!matches!(demand, crate::node::DemandRegion::Whole) && regions.contains(&demand))
}

#[derive(Clone, Default)]
struct FrozenState {
    idle: bool,
    reader_device: Option<GpuDeviceId>,
    late_local: HashMap<crate::TextureCacheId, Arc<TransferSnapshot>>,
    stores: HashMap<usize, (u64, Option<GpuDeviceId>)>,
    registrations: HashMap<(usize, iced_core::window::Id), u64>,
    local_payloads: PayloadMap,
    payloads: PayloadMap,
    #[cfg(feature = "wgpu")]
    gpu_payloads: PayloadMap,
}

impl FrozenState {
    fn local(&self, store: usize, source: crate::TextureCacheId) -> Option<&Arc<TransferSnapshot>> {
        self.late_local
            .get(&source)
            .or_else(|| self.local_payloads.get(&(store, source)))
    }

    fn is_same_device(&self, store: usize) -> bool {
        let Some(reader_device) = self.reader_device else {
            return false;
        };
        self.stores
            .get(&store)
            .is_some_and(|&(_, device)| device == Some(reader_device))
    }

    fn foreign(
        &self,
        store: usize,
        source: crate::TextureCacheId,
    ) -> Option<&Arc<TransferSnapshot>> {
        let key = (store, source);
        #[cfg(feature = "wgpu")]
        if let Some(reader_device) = self.reader_device
            && self.is_same_device(store)
        {
            return self
                .gpu_payloads
                .get(&key)
                .filter(|payload| gpu_transfer_is_complete(payload.as_ref(), reader_device));
        }
        self.payloads.get(&key)
    }

    fn foreign_open_stores(
        &self,
        reader_store: usize,
        source: crate::TextureCacheId,
    ) -> Vec<usize> {
        #[cfg_attr(not(feature = "wgpu"), allow(unused_mut))]
        let mut stores: Vec<usize> = self
            .payloads
            .iter()
            .filter_map(|(&(store, candidate), payload)| {
                (store != reader_store
                    && candidate == source
                    && payload.held.is_some()
                    && !self.is_same_device(store))
                .then_some(store)
            })
            .collect();
        #[cfg(feature = "wgpu")]
        stores.extend(
            self.gpu_payloads
                .iter()
                .filter_map(|(&(store, candidate), payload)| {
                    (store != reader_store
                        && candidate == source
                        && payload.held.is_some()
                        && self.is_same_device(store))
                    .then_some(store)
                }),
        );
        stores
    }
}

impl State {
    fn store_device(&self, store: usize) -> Option<GpuDeviceId> {
        self.stores.get(&store).and_then(|state| state.device)
    }

    #[cfg(test)]
    fn wants_transfer(&self, key: SourceKey) -> bool {
        self.demands.contains_key(&key)
            || self.interests.get(&key).is_some_and(|interest| {
                interest
                    .readers
                    .values()
                    .any(|reader| reader.reader_store != key.0)
            })
    }

    #[cfg(any(feature = "wgpu", test, feature = "internal-testing"))]
    #[cfg_attr(not(feature = "wgpu"), allow(clippy::unused_self))]
    fn wants_gpu_share(&self, key: SourceKey) -> bool {
        #[cfg(feature = "wgpu")]
        {
            let Some(pub_device) = self.store_device(key.0) else {
                return false;
            };
            self.interests.get(&key).is_some_and(|interest| {
                interest.readers.values().any(|reader| {
                    reader.reader_store != key.0 && reader.reader_device == Some(pub_device)
                })
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = key;
            false
        }
    }

    fn wants_host_transfer(&self, key: SourceKey) -> bool {
        if self.demands.contains_key(&key) {
            return true;
        }
        let pub_device = self.store_device(key.0);
        self.interests.get(&key).is_some_and(|interest| {
            interest.readers.values().any(|reader| {
                reader.reader_store != key.0
                    && (pub_device.is_none() || reader.reader_device != pub_device)
            })
        })
    }

    #[cfg(any(test, feature = "internal-testing"))]
    #[cfg_attr(not(feature = "wgpu"), allow(clippy::unused_self))]
    fn gpu_payload_complete(&self, key: SourceKey) -> bool {
        #[cfg(feature = "wgpu")]
        {
            let Some(device) = self.store_device(key.0) else {
                return false;
            };
            self.gpu_payloads
                .get(&key)
                .is_some_and(|payload| gpu_transfer_is_complete(payload.as_ref(), device))
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = key;
            false
        }
    }

    #[cfg(any(test, feature = "internal-testing"))]
    #[cfg_attr(not(feature = "wgpu"), allow(clippy::unused_self))]
    fn has_gpu_payload(&self, key: SourceKey) -> bool {
        #[cfg(feature = "wgpu")]
        {
            self.gpu_payloads.contains_key(&key)
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = key;
            false
        }
    }

    fn interest_flags(&self, key: SourceKey) -> (bool, bool, bool) {
        let pub_device = self.store_device(key.0);
        let Some(interest) = self.interests.get(&key) else {
            return (false, false, false);
        };
        let uses_placement = interest
            .readers
            .values()
            .any(|reader| reader.uses_placement);
        #[cfg(feature = "wgpu")]
        let wants_gpu = pub_device.is_some_and(|dev| {
            interest
                .readers
                .values()
                .any(|reader| reader.reader_store != key.0 && reader.reader_device == Some(dev))
        });
        #[cfg(not(feature = "wgpu"))]
        let wants_gpu = false;
        let wants_host = interest.readers.values().any(|reader| {
            reader.reader_store != key.0
                && (pub_device.is_none() || reader.reader_device != pub_device)
        });
        (uses_placement, wants_gpu, wants_host)
    }

    fn prune(&mut self, key: SourceKey) {
        #[cfg(feature = "wgpu")]
        if !self.wants_gpu_share(key) && self.gpu_payloads.contains_key(&key) {
            Arc::make_mut(&mut self.gpu_payloads).remove(&key);
        }
        if self.demands.contains_key(&key) {
            return;
        }
        let interest = self.interests.get(&key);
        if interest.is_none() && self.local_payloads.contains_key(&key) {
            Arc::make_mut(&mut self.local_payloads).remove(&key);
        }
        if !self.wants_host_transfer(key) {
            self.readback_epochs.remove(&key);
            if self.payloads.contains_key(&key) {
                Arc::make_mut(&mut self.payloads).remove(&key);
            }
        }
        // In-progress draws keep their immutable view until the frame ends.
        let interest = self.interests.get(&key);
        self.reader_keys.retain(|&reader, keys| {
            if keys.contains(&key)
                && !interest.is_some_and(|interest| {
                    interest
                        .readers
                        .values()
                        .any(|lease| lease.reader_store == reader)
                })
            {
                keys.remove(&key);
                if let Some(frozen) = self.boundaries.get_mut(&reader).filter(|frame| frame.idle) {
                    Arc::make_mut(&mut frozen.payloads).remove(&key);
                    Arc::make_mut(&mut frozen.local_payloads).remove(&key);
                    #[cfg(feature = "wgpu")]
                    Arc::make_mut(&mut frozen.gpu_payloads).remove(&key);
                }
            }
            !keys.is_empty()
        });
    }
}

/// Zero placement is the projection requested when every reader uses a fixed map.
fn satisfies_version(
    current: crate::node::SnapshotVersion,
    requested: crate::node::SnapshotVersion,
) -> bool {
    current.generation == requested.generation
        && current.content == requested.content
        && (requested.placement == 0 || current.placement == requested.placement)
}

fn host_transfer_is_complete(snapshot: &TransferSnapshot) -> bool {
    snapshot
        .held
        .as_ref()
        .is_none_or(|held| held.parts.len() == snapshot.images.len())
}

#[cfg(feature = "wgpu")]
fn gpu_transfer_is_complete(snapshot: &TransferSnapshot, device: GpuDeviceId) -> bool {
    snapshot.held.as_ref().is_none_or(|held| {
        snapshot
            .gpu_images
            .as_ref()
            .is_some_and(|gpu| gpu.device_id == device && gpu.parts.len() == held.parts.len())
    })
}

fn images_match(pixels: &TransferSnapshot, metadata: &TransferSnapshot) -> bool {
    pixels.version.generation == metadata.version.generation
        && pixels.version.content == metadata.version.content
        && metadata.held.as_ref().is_some_and(|held| {
            pixels.images.len() == held.parts.len()
                && pixels.images.iter().zip(&held.parts).all(|(image, part)| {
                    image.size == part.size && image.scale.to_bits() == held.scale.to_bits()
                })
        })
}

#[cfg(feature = "wgpu")]
fn gpu_images_match(pixels: &TransferSnapshot, metadata: &TransferSnapshot) -> bool {
    pixels.version.generation == metadata.version.generation
        && pixels.version.content == metadata.version.content
        && metadata.held.as_ref().is_some_and(|held| {
            pixels.gpu_images.as_ref().is_some_and(|gpu| {
                gpu.parts.len() == held.parts.len()
                    && gpu.parts.iter().zip(&held.parts).all(|(part_gpu, part)| {
                        part_gpu.size == part.size
                            && part_gpu.scale.to_bits() == held.scale.to_bits()
                    })
            })
        })
}

struct RegistrationState {
    serial: u64,
    holders: usize,
}

struct StoreState {
    serial: u64,
    holders: usize,
    device: Option<GpuDeviceId>,
}

/// A live renderer registration of one publisher identity. The registration
/// serial is distinct from every frame/content/placement version: dropping
/// the final claim closes this generation, and a later claim never revives
/// it by address or registration order.
pub(crate) struct Claim {
    domain: Arc<Domain>,
    _store: StoreRegistration,
    store: usize,
    window: iced_core::window::Id,
    serial: u64,
}

/// A live top-level renderer/store in a publication domain. Its serial is a
/// lifecycle generation, not a frame or content version.
pub(crate) struct StoreRegistration {
    domain: Arc<Domain>,
    store: usize,
    serial: u64,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Registration {
    pub(crate) store: usize,
    pub(crate) window: iced_core::window::Id,
    pub(crate) serial: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resolution {
    Missing,
    Ambiguous {
        candidates: usize,
    },
    Selected {
        store: usize,
        store_generation: u64,
        claim_generation: Option<u64>,
        version: crate::node::SnapshotVersion,
    },
}

#[doc(hidden)]
#[derive(Debug)]
pub(crate) struct ResolvedTransfer {
    pub(crate) store: usize,
    pub(crate) store_generation: u64,
    pub(crate) claim_generation: Option<u64>,
    pub(crate) snapshot: Arc<TransferSnapshot>,
}

impl Domain {
    /// A compositor-owned default or an explicit [`PublicationScope`].
    pub(crate) fn new() -> Arc<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let domain = Arc::new(Self {
            id: next_id(&NEXT),
            wakes: Arc::new(WakeSignal::new()),
            state: Mutex::new(State {
                next_registration: 1,
                ..State::default()
            }),
        });
        let mut directory = write(directory());
        directory.retain(|_, weak| weak.strong_count() > 0);
        let old = directory.insert(domain.id, Arc::downgrade(&domain));
        debug_assert!(old.is_none(), "a publication domain id was reused");
        domain
    }

    #[cfg(test)]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn finished(&self) -> u64 {
        self.wakes.revision()
    }

    #[cfg(all(test, feature = "wgpu"))]
    pub(crate) async fn changed_after(self: &Arc<Self>, seen: u64) -> u64 {
        self.wakes.changed_after(seen).await
    }

    #[cfg(all(test, feature = "wgpu"))]
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) async fn wait_for_complete(
        self: &Arc<Self>,
        store: usize,
        source: crate::TextureCacheId,
    ) {
        loop {
            let (ready, seen) = {
                let state = lock(&self.state);
                (
                    state
                        .payloads
                        .get(&(store, source))
                        .is_some_and(|payload| host_transfer_is_complete(payload.as_ref())),
                    self.finished(),
                )
            };
            if ready {
                return;
            }
            let _ = self.changed_after(seen).await;
        }
    }

    fn notify(&self) {
        self.wakes.notify();
    }

    #[cfg(test)]
    pub(crate) fn claim(self: &Arc<Self>, store: usize, publisher: Publisher) -> Claim {
        self.claim_with_device(store, None, publisher)
    }

    pub(crate) fn claim_with_device(
        self: &Arc<Self>,
        store: usize,
        device: Option<GpuDeviceId>,
        publisher: Publisher,
    ) -> Claim {
        let store_registration = self.register_store_with_device(store, device);
        let mut state = lock(&self.state);
        let window = publisher.id();
        let key = (store, window);
        let mut changed = false;
        let serial = if let Some(registration) = state.registrations.get_mut(&key) {
            registration.holders = registration
                .holders
                .checked_add(1)
                .unwrap_or_else(|| panic!("publication claim holder count exhausted"));
            registration.serial
        } else {
            changed = true;
            let serial = state.next_registration;
            state.next_registration = state
                .next_registration
                .checked_add(1)
                .unwrap_or_else(|| panic!("publication registration identity space exhausted"));
            let old = state
                .registrations
                .insert(key, RegistrationState { serial, holders: 1 });
            debug_assert!(old.is_none());
            serial
        };
        drop(state);
        if changed {
            self.notify();
        }
        Claim {
            domain: Arc::clone(self),
            _store: store_registration,
            store,
            window,
            serial,
        }
    }

    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn register_store(self: &Arc<Self>, store: usize) -> StoreRegistration {
        self.register_store_with_device(store, None)
    }

    pub(crate) fn register_store_with_device(
        self: &Arc<Self>,
        store: usize,
        device: Option<GpuDeviceId>,
    ) -> StoreRegistration {
        let mut state = lock(&self.state);
        let mut inserted = false;
        let serial = if let Some(registration) = state.stores.get_mut(&store) {
            registration.holders = registration
                .holders
                .checked_add(1)
                .unwrap_or_else(|| panic!("publication store holder count exhausted"));
            if registration.device.is_none() && device.is_some() {
                registration.device = device;
            }
            registration.serial
        } else {
            inserted = true;
            let serial = state.next_registration;
            state.next_registration = state
                .next_registration
                .checked_add(1)
                .unwrap_or_else(|| panic!("publication registration identity space exhausted"));
            let old = state.stores.insert(
                store,
                StoreState {
                    serial,
                    holders: 1,
                    device,
                },
            );
            debug_assert!(old.is_none());
            serial
        };
        drop(state);
        if inserted {
            remember_store(store, self);
        }
        StoreRegistration {
            domain: Arc::clone(self),
            store,
            serial,
        }
    }

    fn release(&self, store: usize, window: iced_core::window::Id, serial: u64) {
        let mut state = lock(&self.state);
        let key = (store, window);
        let remove = match state.registrations.get_mut(&key) {
            Some(registration) if registration.serial == serial => {
                registration.holders -= 1;
                registration.holders == 0
            }
            _ => false,
        };
        if remove {
            let _ = state.registrations.remove(&key);
            let remaining_claims = state
                .registrations
                .keys()
                .filter(|(candidate, _)| *candidate == store)
                .count();
            let mut affected = Vec::new();
            state.interests.retain(|&(target, source), interest| {
                if target != store {
                    return true;
                }
                affected.push((target, source));
                interest.readers.retain(|_, reader| match reader.publisher {
                    Some(selected) => selected != window,
                    None => reader.reader_store == store || remaining_claims == 1,
                });
                !interest.readers.is_empty()
            });
            for key in affected {
                state.prune(key);
            }
        }
        drop(state);
        if remove {
            self.notify();
        }
    }

    #[cfg(test)]
    pub(crate) fn registrations(&self) -> Vec<Registration> {
        let state = lock(&self.state);
        state
            .registrations
            .iter()
            .map(|(&(store, window), registration)| Registration {
                store,
                window,
                serial: registration.serial,
            })
            .collect()
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn publish_transfer(&self, store: usize, transfer: TransferSnapshot) -> bool {
        let mut state = lock(&self.state);
        let key = (store, transfer.source);
        if !state.stores.contains_key(&store)
            || !(state.interests.contains_key(&key) || state.demands.contains_key(&key))
        {
            return false;
        }
        let mut transfer = transfer;
        let wants_host = state.wants_host_transfer(key);
        #[cfg(feature = "wgpu")]
        let wants_gpu = state.wants_gpu_share(key);
        #[cfg(feature = "wgpu")]
        let pub_device = state.store_device(store);
        // Dropping the final placement-dependent lease projects Vp to zero.
        // A later export of the same pixels can reuse the richer announcement.
        if let Some(prior) = state.local_payloads.get(&key)
            && prior.version != transfer.version
            && satisfies_version(prior.version, transfer.version)
        {
            transfer.version = prior.version;
            transfer.held.clone_from(&prior.held);
        }
        if state
            .local_payloads
            .get(&key)
            .is_some_and(|current| current.version > transfer.version)
        {
            return false;
        }
        // Vp may advance while Vc and the immutable pixels do not. A
        // previously transported Vc can be paired with the new coherent
        // placement metadata without another readback or upload.
        if let Some(held) = &transfer.held
            && transfer.images.len() != held.parts.len()
            && let Some(prior) = state
                .payloads
                .get(&key)
                .filter(|prior| images_match(prior, &transfer))
        {
            transfer.images = Arc::clone(&prior.images);
        }
        let host_complete = host_transfer_is_complete(&transfer);
        let update_host = host_complete
            && (wants_host || (transfer.held.is_none() && state.payloads.contains_key(&key)))
            && state
                .payloads
                .get(&key)
                .is_none_or(|prior| prior.version < transfer.version);

        #[cfg(feature = "wgpu")]
        let update_gpu = {
            if transfer.held.is_some()
                && transfer.gpu_images.is_none()
                && let Some(prior) = state
                    .gpu_payloads
                    .get(&key)
                    .filter(|prior| gpu_images_match(prior, &transfer))
            {
                transfer.gpu_images.clone_from(&prior.gpu_images);
            }
            let gpu_complete = transfer.held.as_ref().is_none_or(|held| {
                pub_device.is_some_and(|dev| {
                    transfer.gpu_images.as_ref().is_some_and(|gpu| {
                        gpu.device_id == dev && gpu.parts.len() == held.parts.len()
                    })
                })
            });
            gpu_complete
                && (wants_gpu || (transfer.held.is_none() && state.gpu_payloads.contains_key(&key)))
                && state
                    .gpu_payloads
                    .get(&key)
                    .is_none_or(|prior| prior.version < transfer.version)
        };
        #[cfg(not(feature = "wgpu"))]
        let update_gpu = false;

        let local_changed = state
            .local_payloads
            .get(&key)
            .is_none_or(|prior| prior.version != transfer.version);
        let foreign_changed = update_host || update_gpu;
        if !local_changed && !foreign_changed {
            return false;
        }
        if local_changed {
            if transfer.held.is_none()
                || state
                    .local_payloads
                    .get(&key)
                    .is_some_and(|prior| prior.version.generation != transfer.version.generation)
            {
                state.readback_epochs.remove(&key);
            }
            // Native readers already own their pixels. Keeping metadata separate lets
            // the last foreign reader release host images and GPU views while a native lease lives.
            let local = TransferSnapshot {
                source: transfer.source,
                version: transfer.version,
                held: transfer.held.clone(),
                images: Arc::from([]),
                #[cfg(feature = "wgpu")]
                gpu_images: None,
            };
            Arc::make_mut(&mut state.local_payloads).insert(key, Arc::new(local));
        }
        if update_host {
            let open = transfer.held.is_some();
            let host = TransferSnapshot {
                source: transfer.source,
                version: transfer.version,
                held: transfer.held.clone(),
                images: if open { transfer.images } else { Arc::from([]) },
                #[cfg(feature = "wgpu")]
                gpu_images: None,
            };
            Arc::make_mut(&mut state.payloads).insert(key, Arc::new(host));
        }
        #[cfg(feature = "wgpu")]
        if update_gpu {
            let open = transfer.held.is_some();
            let gpu = TransferSnapshot {
                source: transfer.source,
                version: transfer.version,
                held: transfer.held,
                images: Arc::from([]),
                gpu_images: if open { transfer.gpu_images } else { None },
            };
            Arc::make_mut(&mut state.gpu_payloads).insert(key, Arc::new(gpu));
        }
        drop(state);
        // Only wake domain subscribers when a foreign-visible complete
        // transfer (or closed-source publication) actually changed. Local-only
        // metadata updates are consumed directly at this store's own frame
        // boundary; waking on them would trigger a redundant cross-window
        // redraw before GPU/CPU readback bytes arrive.
        if foreign_changed {
            self.notify();
        }
        true
    }

    /// Registers a source demand against every renderer that is eligible to
    /// satisfy this read. This only schedules capture; eligibility and the
    /// completed version remain frozen by [`start_boundary`](Self::start_boundary).
    #[cfg(test)]
    pub(crate) fn demand(
        &self,
        reader_store: usize,
        source: &crate::TextureCache,
        publisher: Option<Publisher>,
    ) -> bool {
        let mut state = lock(&self.state);
        let targets = Self::demand_targets(&state, reader_store, publisher);
        let mut changed = false;
        for store in targets {
            changed |= state
                .demands
                .insert((store, source.id()), source.clone())
                .is_none();
        }
        drop(state);
        if changed {
            self.notify();
        }
        changed
    }

    fn demand_targets(
        state: &State,
        reader_store: usize,
        publisher: Option<Publisher>,
    ) -> Vec<usize> {
        match publisher {
            Some(publisher) => state
                .registrations
                .keys()
                .filter_map(|&(store, window)| (window == publisher.id()).then_some(store))
                .collect(),
            None => state
                .stores
                .keys()
                .copied()
                .filter(|store| {
                    if *store == reader_store {
                        return true;
                    }
                    state
                        .registrations
                        .keys()
                        .filter(|(candidate, _)| candidate == store)
                        .count()
                        == 1
                })
                .collect(),
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn acquire_interest(
        self: &Arc<Self>,
        target: usize,
        source: &crate::TextureCache,
        serial: u64,
        reader_store: usize,
        publisher: Option<Publisher>,
        uses_placement: bool,
        demand: crate::node::DemandRegion,
    ) -> DemandLease {
        self.acquire_interest_for_device(
            target,
            source,
            serial,
            reader_store,
            None,
            publisher,
            uses_placement,
            demand,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_interest_for_device(
        self: &Arc<Self>,
        target: usize,
        source: &crate::TextureCache,
        serial: u64,
        reader_store: usize,
        reader_device: Option<GpuDeviceId>,
        publisher: Option<Publisher>,
        uses_placement: bool,
        demand: crate::node::DemandRegion,
    ) -> DemandLease {
        let mut state = lock(&self.state);
        let key = (target, source.id());
        let was_empty = state
            .interests
            .get(&key)
            .is_none_or(|entry| entry.readers.is_empty());
        let before_flags = state.interest_flags(key);
        let mut before_regions = Vec::new();
        if let Some(entry) = state.interests.get(&key) {
            coalesce_regions(
                &mut before_regions,
                entry.readers.values().map(|reader| reader.demand),
            );
        }
        let mut after_regions = before_regions.clone();
        coalesce_regions(&mut after_regions, [demand]);
        let old = state
            .interests
            .entry(key)
            .or_insert_with(|| DemandInterests {
                source: source.clone(),
                readers: HashMap::new(),
            })
            .readers
            .insert(
                serial,
                InterestReader {
                    reader_store,
                    reader_device,
                    publisher: publisher.as_ref().map(Publisher::id),
                    uses_placement,
                    demand,
                },
            );
        debug_assert!(old.is_none());
        let after_flags = state.interest_flags(key);
        let changed = was_empty
            || before_flags != after_flags
            || (reader_store != target && after_regions != before_regions);
        state
            .reader_keys
            .entry(reader_store)
            .or_default()
            .insert(key);
        drop(state);
        if changed {
            self.notify();
        }
        DemandLease {
            domain: Arc::clone(self),
            target,
            source: source.id(),
            serial,
        }
    }

    fn update_interest_demand(
        &self,
        target: usize,
        source: crate::TextureCacheId,
        serial: u64,
        demand: crate::node::DemandRegion,
    ) {
        let notify = {
            let mut state = lock(&self.state);
            let Some(entry) = state.interests.get_mut(&(target, source)) else {
                return;
            };
            let Some(reader) = entry.readers.get_mut(&serial) else {
                return;
            };
            if reader.demand == demand {
                false
            } else {
                reader.demand = demand;
                reader.reader_store != target
            }
        };
        if notify {
            self.notify();
        }
    }

    fn release_interest(&self, target: usize, source: crate::TextureCacheId, serial: u64) {
        let mut state = lock(&self.state);
        let key = (target, source);
        let before_flags = state.interest_flags(key);
        let mut remove = false;
        let mut removed_reader = None;
        let mut region_shrank = false;
        if let Some(entry) = state.interests.get_mut(&key)
            && let Some(removed) = entry.readers.remove(&serial)
        {
            remove = entry.readers.is_empty();
            if !remove && removed.reader_store != target {
                let mut after_regions = Vec::new();
                coalesce_regions(
                    &mut after_regions,
                    entry.readers.values().map(|reader| reader.demand),
                );
                region_shrank = !demand_covered_by(&after_regions, removed.demand);
            }
            removed_reader = Some(removed);
        }
        if remove {
            let _ = state.interests.remove(&key);
        }
        let after_flags = state.interest_flags(key);
        let changed =
            removed_reader.is_some() && (remove || before_flags != after_flags || region_shrank);
        state.prune(key);
        drop(state);
        if changed {
            self.notify();
        }
    }

    #[cfg(test)]
    pub(crate) fn wanted(&self, store: usize, source: crate::TextureCacheId) -> bool {
        lock(&self.state).wants_transfer((store, source))
    }

    pub(crate) fn demands_for(&self, store: usize) -> Vec<PublicationDemand> {
        let state = lock(&self.state);
        let mut demands: HashMap<_, PublicationDemand> = state
            .demands
            .iter()
            .filter(|&(&(target, _), _)| target == store)
            .map(|(&(_, source), texture)| {
                (
                    source,
                    PublicationDemand {
                        source: texture.clone(),
                        uses_placement: true,
                        requires_transfer: true,
                        regions: vec![crate::node::DemandRegion::Whole],
                    },
                )
            })
            .collect();
        for (&(target, source), interest) in &state.interests {
            if target != store {
                continue;
            }
            let uses_placement = interest
                .readers
                .values()
                .any(|reader| reader.uses_placement);
            let requires_transfer = interest
                .readers
                .values()
                .any(|reader| reader.reader_store != target);
            let mut regions = Vec::new();
            coalesce_regions(
                &mut regions,
                interest.readers.values().map(|reader| reader.demand),
            );
            demands
                .entry(source)
                .and_modify(|demand| {
                    demand.uses_placement |= uses_placement;
                    demand.requires_transfer |= requires_transfer;
                    coalesce_regions(&mut demand.regions, regions.iter().copied());
                })
                .or_insert_with(|| PublicationDemand {
                    source: interest.source.clone(),
                    uses_placement,
                    requires_transfer,
                    regions,
                });
        }
        demands.into_values().collect()
    }

    fn late_local_version(
        &self,
        reader_store: usize,
        source: crate::TextureCacheId,
    ) -> Option<crate::node::SnapshotVersion> {
        let state = lock(&self.state);
        late_local_version_in(state.boundaries.get(&reader_store)?, reader_store, source)
    }

    fn publish_late_local(&self, reader_store: usize, transfer: TransferSnapshot) -> bool {
        if self
            .late_local_version(reader_store, transfer.source)
            .is_none()
        {
            return false;
        }
        let source = transfer.source;
        let version = transfer.version;
        let _ = self.publish_transfer(reader_store, transfer);
        let mut state = lock(&self.state);
        let Some(payload) = state
            .local_payloads
            .get(&(reader_store, source))
            .filter(|payload| payload.version == version)
            .cloned()
        else {
            return false;
        };
        let Some(frozen) = state.boundaries.get_mut(&reader_store) else {
            return false;
        };
        if late_local_version_in(frozen, reader_store, source).is_none() {
            return false;
        }
        frozen.late_local.insert(source, payload);
        true
    }

    /// Freezes publisher availability and versions for an entire reader
    /// frame. A reader that first appears after an async completion in this
    /// frame still sees this boundary, never first-use timing.
    #[cfg(test)]
    pub(crate) fn start_boundary(&self, reader_store: usize) {
        self.start_boundary_with_device(reader_store, None);
    }

    pub(crate) fn start_boundary_with_device(
        &self,
        reader_store: usize,
        reader_device: Option<GpuDeviceId>,
    ) {
        let mut state = lock(&self.state);
        let frozen = FrozenState {
            idle: false,
            reader_device,
            late_local: HashMap::new(),
            stores: state
                .stores
                .iter()
                .map(|(&store, registration)| (store, (registration.serial, registration.device)))
                .collect(),
            registrations: state
                .registrations
                .iter()
                .map(|(&(store, publisher), registration)| {
                    ((store, publisher), registration.serial)
                })
                .collect(),
            local_payloads: state.local_payloads.clone(),
            payloads: state.payloads.clone(),
            #[cfg(feature = "wgpu")]
            gpu_payloads: state.gpu_payloads.clone(),
        };
        let _ = state.boundaries.insert(reader_store, frozen);
    }

    /// After drawing, keep just this reader's inputs for captures of the prior
    /// frame at the next boundary. An idle window cannot pin unrelated images.
    fn finish_boundary(&self, reader: usize) {
        let mut state = lock(&self.state);
        let Some(mut frozen) = state.boundaries.remove(&reader) else {
            return;
        };
        if !frozen.idle {
            let keys = state
                .reader_keys
                .get(&reader)
                .into_iter()
                .flatten()
                .chain(state.demands.keys())
                .copied();
            let mut local = HashMap::new();
            let mut payloads = HashMap::new();
            #[cfg(feature = "wgpu")]
            let mut gpu_payloads = HashMap::new();
            for key in keys {
                if key.0 == reader {
                    if let Some(snapshot) = frozen.local(reader, key.1) {
                        local.insert(key, Arc::clone(snapshot));
                    }
                } else if let Some(snapshot) = frozen.foreign(key.0, key.1) {
                    #[cfg(feature = "wgpu")]
                    if frozen.is_same_device(key.0) {
                        gpu_payloads.insert(key, Arc::clone(snapshot));
                    } else {
                        payloads.insert(key, Arc::clone(snapshot));
                    }
                    #[cfg(not(feature = "wgpu"))]
                    payloads.insert(key, Arc::clone(snapshot));
                }
            }
            frozen.local_payloads = Arc::new(local);
            frozen.payloads = Arc::new(payloads);
            #[cfg(feature = "wgpu")]
            {
                frozen.gpu_payloads = Arc::new(gpu_payloads);
            }
            frozen.late_local.clear();
            frozen.idle = true;
        }
        state.boundaries.insert(reader, frozen);
    }

    #[cfg(test)]
    pub(crate) fn resolve_at_boundary(
        &self,
        reader_store: usize,
        source: crate::TextureCacheId,
        publisher: Option<Publisher>,
    ) -> Resolution {
        let state = lock(&self.state);
        let Some(frozen) = state.boundaries.get(&reader_store) else {
            return Resolution::Missing;
        };
        resolve_frozen(frozen, reader_store, source, publisher)
    }

    pub(crate) fn transfer_at_boundary(
        &self,
        reader_store: usize,
        source: crate::TextureCacheId,
        publisher: Option<Publisher>,
    ) -> (Resolution, Option<Arc<TransferSnapshot>>) {
        let state = lock(&self.state);
        let Some(frozen) = state.boundaries.get(&reader_store) else {
            return (Resolution::Missing, None);
        };
        let resolution = resolve_frozen(frozen, reader_store, source, publisher);
        let payload = match resolution {
            Resolution::Selected { store, version, .. } => (if store == reader_store {
                frozen.local(store, source)
            } else {
                frozen.foreign(store, source)
            })
            .filter(|payload| payload.version == version)
            .cloned(),
            Resolution::Missing | Resolution::Ambiguous { .. } => None,
        };
        (resolution, payload)
    }

    pub(crate) fn resolved_transfer_at_boundary(
        &self,
        reader_store: usize,
        source: crate::TextureCacheId,
        publisher: Option<Publisher>,
    ) -> Result<Option<ResolvedTransfer>, usize> {
        let (resolution, snapshot) = self.transfer_at_boundary(reader_store, source, publisher);
        match resolution {
            Resolution::Missing => Ok(None),
            Resolution::Ambiguous { candidates } => Err(candidates),
            Resolution::Selected {
                store,
                store_generation,
                claim_generation,
                ..
            } => Ok(snapshot.map(|snapshot| ResolvedTransfer {
                store,
                store_generation,
                claim_generation,
                snapshot,
            })),
        }
    }
}

/// A local first read may add payload metadata, never new publisher eligibility.
fn late_local_version_in(
    frozen: &FrozenState,
    reader_store: usize,
    source: crate::TextureCacheId,
) -> Option<crate::node::SnapshotVersion> {
    if frozen.late_local.contains_key(&source)
        || !frozen.stores.contains_key(&reader_store)
        || frozen
            .registrations
            .keys()
            .filter(|(store, _)| *store == reader_store)
            .count()
            > 1
    {
        return None;
    }
    match resolve_frozen(frozen, reader_store, source, None) {
        Resolution::Missing => Some(frozen.local(reader_store, source).map_or(
            crate::node::SnapshotVersion {
                generation: 0,
                content: 0,
                placement: 0,
            },
            |payload| payload.version,
        )),
        Resolution::Selected { store, version, .. } if store == reader_store => Some(version),
        Resolution::Selected { .. } | Resolution::Ambiguous { .. } => None,
    }
}

fn resolve_frozen(
    frozen: &FrozenState,
    reader_store: usize,
    source: crate::TextureCacheId,
    publisher: Option<Publisher>,
) -> Resolution {
    let selected: Vec<(usize, Option<u64>)> = if let Some(publisher) = publisher {
        let matching: Vec<_> = frozen
            .registrations
            .iter()
            .filter_map(|(&(store, registered), &generation)| {
                (registered == publisher.id()).then_some((store, Some(generation)))
            })
            .collect();
        // A renderer claiming two identities makes both claims
        // ambiguous, even when this read names only one of them.
        let conflicted = matching.iter().any(|(store, _)| {
            frozen
                .registrations
                .keys()
                .filter(|(candidate, _)| candidate == store)
                .map(|(_, publisher)| publisher)
                .collect::<std::collections::HashSet<_>>()
                .len()
                > 1
        });
        if conflicted {
            return Resolution::Ambiguous {
                candidates: matching.len().max(2),
            };
        }
        matching
    } else {
        // Native readers can use local metadata before pixels are exported.
        // Foreign readers see only completed transfers. In both views a closed
        // snapshot records a version but contributes no source to select.
        let local = frozen
            .local(reader_store, source)
            .filter(|payload| payload.held.is_some())
            .map(|_| reader_store);
        let mut selected = Vec::new();
        for store in frozen
            .foreign_open_stores(reader_store, source)
            .into_iter()
            .chain(local)
        {
            if !frozen.stores.contains_key(&store) {
                continue;
            }
            let publishers: std::collections::HashSet<_> = frozen
                .registrations
                .keys()
                .filter_map(|(candidate, publisher)| (*candidate == store).then_some(*publisher))
                .collect();
            if publishers.len() > 1 {
                return Resolution::Ambiguous {
                    candidates: publishers.len(),
                };
            }
            // A bare renderer's local publication is private but
            // eligible to its own readers. A foreign unclaimed store is
            // not. One own claim is deduplicated with that local source.
            if store == reader_store || publishers.len() == 1 {
                selected.push((store, None));
            }
        }
        selected
    };
    match selected.as_slice() {
        [] => Resolution::Missing,
        [(store, claim_generation)] => {
            let (store, claim_generation) = (*store, *claim_generation);
            let version = if store == reader_store {
                frozen
                    .local(store, source)
                    .map(|payload| payload.version)
                    .or_else(|| frozen.foreign(store, source).map(|payload| payload.version))
            } else {
                frozen.foreign(store, source).map(|payload| payload.version)
            };
            let Some(version) = version else {
                return Resolution::Missing;
            };
            let Some(&(store_generation, _)) = frozen.stores.get(&store) else {
                return Resolution::Missing;
            };
            Resolution::Selected {
                store,
                store_generation,
                claim_generation,
                version,
            }
        }
        many => Resolution::Ambiguous {
            candidates: many.len(),
        },
    }
}

impl Drop for StoreRegistration {
    fn drop(&mut self) {
        let mut state = lock(&self.domain.state);
        let remove = match state.stores.get_mut(&self.store) {
            Some(registration) if registration.serial == self.serial => {
                registration.holders -= 1;
                registration.holders == 0
            }
            _ => false,
        };
        if remove {
            let _ = state.stores.remove(&self.store);
            state
                .registrations
                .retain(|(store, _), _| *store != self.store);
            Arc::make_mut(&mut state.local_payloads).retain(|(store, _), _| *store != self.store);
            Arc::make_mut(&mut state.payloads).retain(|(store, _), _| *store != self.store);
            #[cfg(feature = "wgpu")]
            Arc::make_mut(&mut state.gpu_payloads).retain(|(store, _), _| *store != self.store);
            state.demands.retain(|(store, _), _| *store != self.store);
            state
                .readback_epochs
                .retain(|(store, _), _| *store != self.store);
            let closing: Vec<_> = state
                .interests
                .keys()
                .copied()
                .filter(|key| key.0 == self.store)
                .collect();
            for key in closing {
                state.interests.remove(&key);
                state.prune(key);
            }
            state.boundaries.remove(&self.store);
        }
        drop(state);
        if remove {
            forget_store(self.store, &self.domain);
            self.domain.notify();
        }
    }
}

impl Claim {
    #[cfg(test)]
    pub(crate) fn registration(&self) -> Registration {
        Registration {
            store: self.store,
            window: self.window,
            serial: self.serial,
        }
    }

    pub(crate) fn matches(&self, domain: &Arc<Domain>, store: usize, publisher: Publisher) -> bool {
        Arc::ptr_eq(&self.domain, domain) && self.store == store && self.window == publisher.id()
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.domain.release(self.store, self.window, self.serial);
    }
}

/// Allocates an identity without ever wrapping to one issued before. The
/// terminal value is reserved as exhaustion: there is no later atomic state
/// that could prove it was used without permitting wraparound.
fn next_id(next: &std::sync::atomic::AtomicU64) -> u64 {
    next.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |id| id.checked_add(1),
    )
    .unwrap_or_else(|_| panic!("publication domain identity space exhausted"))
}

impl Drop for Domain {
    fn drop(&mut self) {
        {
            let mut directory = write(directory());
            // This is the last strong reference. Remove this exact generation;
            // never remove a hypothetical newer entry with the same key.
            if directory
                .get(&self.id)
                .is_some_and(|weak| weak.upgrade().is_none())
            {
                let _ = directory.remove(&self.id);
            }
            directory.retain(|_, weak| weak.strong_count() > 0);
        }
        self.wakes.close();
    }
}

type Directory = RwLock<HashMap<u64, Weak<Domain>>>;

fn directory() -> &'static Directory {
    static DIRECTORY: OnceLock<Directory> = OnceLock::new();
    DIRECTORY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn publication_events(domain: Weak<Domain>) -> impl Stream<Item = ()> {
    let initial = domain
        .upgrade()
        .map(|live| (Arc::clone(&live.wakes), live.finished()));
    drop(domain);
    stream::unfold(initial, |state| async move {
        let (wakes, seen) = state?;
        let now = wakes.changed_after_or_closed(seen).await?;
        Some(((), Some((wakes, now))))
    })
}

#[derive(Default)]
struct StoreMembership {
    /// Domains in which this store holds a live [`StoreRegistration`].
    registered: Vec<Weak<Domain>>,
    /// Domains in which this store has been remembered as a reader.
    reader: Vec<Weak<Domain>>,
}

type StoreMemberships = RwLock<HashMap<usize, StoreMembership>>;

fn store_memberships() -> &'static StoreMemberships {
    static MEMBERSHIPS: OnceLock<StoreMemberships> = OnceLock::new();
    MEMBERSHIPS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn remember_store(store: usize, domain: &Arc<Domain>) {
    {
        let memberships = read(store_memberships());
        if memberships.get(&store).is_some_and(|entry| {
            entry
                .registered
                .iter()
                .any(|candidate| std::ptr::eq(candidate.as_ptr(), Arc::as_ptr(domain)))
        }) {
            return;
        }
    }
    let mut memberships = write(store_memberships());
    let entry = memberships.entry(store).or_default();
    entry
        .registered
        .retain(|candidate| candidate.strong_count() > 0);
    if !entry
        .registered
        .iter()
        .any(|candidate| std::ptr::eq(candidate.as_ptr(), Arc::as_ptr(domain)))
    {
        entry.registered.push(Arc::downgrade(domain));
    }
}

fn forget_store(store: usize, domain: &Arc<Domain>) {
    let mut memberships = write(store_memberships());
    // Re-check under the membership write lock so a concurrent re-registration
    // of the same `(domain, store)` cannot be removed by an older drop.
    if lock(&domain.state).stores.contains_key(&store) {
        return;
    }
    if let Some(entry) = memberships.get_mut(&store) {
        entry.registered.retain(|candidate| {
            candidate.strong_count() > 0 && !std::ptr::eq(candidate.as_ptr(), Arc::as_ptr(domain))
        });
        entry
            .reader
            .retain(|candidate| candidate.strong_count() > 0);
        if entry.registered.is_empty() && entry.reader.is_empty() {
            let _ = memberships.remove(&store);
        }
    }
}

fn remember_reader(store: usize, domain: &Arc<Domain>) {
    {
        let memberships = read(store_memberships());
        if memberships.get(&store).is_some_and(|entry| {
            entry
                .reader
                .iter()
                .any(|candidate| std::ptr::eq(candidate.as_ptr(), Arc::as_ptr(domain)))
        }) {
            return;
        }
    }
    let mut memberships = write(store_memberships());
    let entry = memberships.entry(store).or_default();
    entry
        .reader
        .retain(|candidate| candidate.strong_count() > 0);
    if !entry
        .reader
        .iter()
        .any(|candidate| std::ptr::eq(candidate.as_ptr(), Arc::as_ptr(domain)))
    {
        entry.reader.push(Arc::downgrade(domain));
    }
}

pub(crate) fn forget_reader(store: usize) {
    let domains = {
        let mut memberships = write(store_memberships());
        let Some(entry) = memberships.get_mut(&store) else {
            return;
        };
        let reader = std::mem::take(&mut entry.reader);
        entry
            .registered
            .retain(|candidate| candidate.strong_count() > 0);
        if entry.registered.is_empty() {
            let _ = memberships.remove(&store);
        }
        reader
    };
    for domain in domains.into_iter().filter_map(|weak| weak.upgrade()) {
        let mut changed = false;
        {
            let mut state = lock(&domain.state);
            state.boundaries.remove(&store);
            let keys = state.reader_keys.remove(&store).unwrap_or_default();
            for key in keys {
                let target = key.0;
                let before_flags = state.interest_flags(key);
                let mut removed_any = false;
                let mut empty = false;
                let mut region_shrank = false;
                if let Some(interest) = state.interests.get_mut(&key) {
                    let mut removed_foreign_demands = Vec::new();
                    interest.readers.retain(|_, reader| {
                        if reader.reader_store == store {
                            removed_any = true;
                            if store != target {
                                removed_foreign_demands.push(reader.demand);
                            }
                            false
                        } else {
                            true
                        }
                    });
                    if removed_any {
                        empty = interest.readers.is_empty();
                        if !empty && !removed_foreign_demands.is_empty() {
                            let mut after_regions = Vec::new();
                            coalesce_regions(
                                &mut after_regions,
                                interest.readers.values().map(|reader| reader.demand),
                            );
                            region_shrank = removed_foreign_demands
                                .iter()
                                .any(|&demand| !demand_covered_by(&after_regions, demand));
                        }
                    }
                }
                if empty {
                    state.interests.remove(&key);
                }
                if removed_any {
                    let after_flags = state.interest_flags(key);
                    if empty || before_flags != after_flags || region_shrank {
                        changed = true;
                    }
                }
                state.prune(key);
            }
        }
        if changed {
            domain.notify();
        }
    }
}

/// An unqualified read can use the renderer's compositor domain and the
/// domains in which the renderer has a live store registration.
fn store_domains(default: &Arc<Domain>, store: usize) -> Vec<Arc<Domain>> {
    let mut domains = Vec::with_capacity(2);
    domains.push(Arc::clone(default));
    {
        let memberships = read(store_memberships());
        if let Some(entry) = memberships.get(&store) {
            for candidate in &entry.registered {
                if let Some(domain) = candidate.upgrade()
                    && !Arc::ptr_eq(&domain, default)
                {
                    domains.push(domain);
                }
            }
        }
    }
    if domains.len() > 1 {
        domains.retain(|domain| {
            Arc::ptr_eq(default, domain) || lock(&domain.state).stores.contains_key(&store)
        });
        domains.sort_unstable_by_key(|domain| domain.id);
        domains.dedup_by_key(|domain| domain.id);
    }
    domains
}

/// Explicit reads also need frame boundaries in their publisher's domain.
/// Remembering that domain for a reader does not bind the renderer to it.
fn boundary_domains(default: &Arc<Domain>, store: usize) -> Vec<Arc<Domain>> {
    let mut domains = Vec::with_capacity(2);
    domains.push(Arc::clone(default));
    {
        let memberships = read(store_memberships());
        if let Some(entry) = memberships.get(&store) {
            for candidate in entry.registered.iter().chain(&entry.reader) {
                if let Some(domain) = candidate.upgrade()
                    && !Arc::ptr_eq(&domain, default)
                {
                    domains.push(domain);
                }
            }
        }
    }
    if domains.len() > 1 {
        domains.sort_unstable_by_key(|domain| domain.id);
        domains.dedup_by_key(|domain| domain.id);
    }
    domains
}

#[cfg(test)]
pub(crate) fn demand(
    default: &Arc<Domain>,
    reader_store: usize,
    source: &crate::TextureCache,
    publisher: Option<Publisher>,
) -> bool {
    match publisher {
        Some(publisher) => {
            let Some(domain) = resolve(publisher, default, reader_store) else {
                return false;
            };
            remember_reader(reader_store, &domain);
            domain.demand(reader_store, source, Some(publisher))
        }
        None => store_domains(default, reader_store)
            .into_iter()
            .fold(false, |changed, domain| {
                remember_reader(reader_store, &domain);
                domain.demand(reader_store, source, None) || changed
            }),
    }
}

/// Refreshes one tree-owned source interest against the current publisher
/// membership. The lease set changes only when eligibility changes; ordinary
/// frame/publication revisions do not churn registrations or wakes.
#[cfg(test)]
pub(crate) fn interest(
    default: &Arc<Domain>,
    reader_store: usize,
    source: &crate::TextureCache,
    publisher: Option<Publisher>,
    uses_placement: bool,
    demand: crate::node::DemandRegion,
    current: &mut Option<PublicationInterest>,
) {
    interest_for_device(
        default,
        reader_store,
        None,
        source,
        publisher,
        uses_placement,
        demand,
        current,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn interest_for_device(
    default: &Arc<Domain>,
    reader_store: usize,
    reader_device: Option<GpuDeviceId>,
    source: &crate::TextureCache,
    publisher: Option<Publisher>,
    uses_placement: bool,
    demand: crate::node::DemandRegion,
    current: &mut Option<PublicationInterest>,
) {
    static NEXT_INTEREST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    let request = InterestRequest {
        reader_store,
        reader_device,
        source: source.id(),
        publisher,
        uses_placement,
    };
    let domains = match publisher {
        Some(publisher) => resolve(publisher, default, reader_store)
            .into_iter()
            .collect(),
        None => store_domains(default, reader_store),
    };
    let mut desired = Vec::new();
    for domain in domains {
        remember_reader(reader_store, &domain);
        let targets = {
            let state = lock(&domain.state);
            Domain::demand_targets(&state, reader_store, publisher)
        };
        desired.extend(
            targets
                .into_iter()
                .map(|target| (Arc::clone(&domain), target)),
        );
    }
    desired.sort_unstable_by_key(|(domain, target)| (domain.id, *target));
    desired.dedup_by_key(|(domain, target)| (domain.id, *target));
    let unchanged = current.as_ref().is_some_and(|interest| {
        interest.request == request
            && interest.leases.len() == desired.len()
            && interest
                .leases
                .iter()
                .zip(&desired)
                .all(|(lease, (domain, target))| {
                    lease.domain.id == domain.id
                        && lease.target == *target
                        && lock(&domain.state)
                            .interests
                            .get(&(*target, source.id()))
                            .is_some_and(|entry| entry.readers.contains_key(&lease.serial))
                })
    });
    if unchanged {
        if let Some(interest) = current.as_ref() {
            for lease in &interest.leases {
                lease.domain.update_interest_demand(
                    lease.target,
                    lease.source,
                    lease.serial,
                    demand,
                );
            }
        }
        return;
    }
    let serial = next_id(&NEXT_INTEREST);
    let leases = desired
        .into_iter()
        .map(|(domain, target)| {
            domain.acquire_interest_for_device(
                target,
                source,
                serial,
                reader_store,
                reader_device,
                publisher,
                uses_placement,
                demand,
            )
        })
        .collect();
    *current = Some(PublicationInterest { request, leases });
}

pub(crate) fn demands(default: &Arc<Domain>, store: usize) -> Vec<PublicationDemand> {
    let mut demands = HashMap::new();
    for domain in store_domains(default, store) {
        for demand in domain.demands_for(store) {
            demands
                .entry(demand.source.id())
                .and_modify(|existing: &mut PublicationDemand| {
                    existing.uses_placement |= demand.uses_placement;
                    existing.requires_transfer |= demand.requires_transfer;
                    coalesce_regions(&mut existing.regions, demand.regions.iter().copied());
                })
                .or_insert(demand);
        }
    }
    demands.into_values().collect()
}

pub(crate) fn publish(default: &Arc<Domain>, store: usize, transfer: TransferSnapshot) -> bool {
    let domains = store_domains(default, store);
    let Some((last, preceding)) = domains.split_last() else {
        return false;
    };
    let mut changed = false;
    for domain in preceding {
        // Every domain must receive the transfer, including those after a
        // changed domain. A short-circuiting `any` would omit readers.
        changed |= domain.publish_transfer(store, transfer.clone());
    }
    last.publish_transfer(store, transfer) || changed
}

/// The domain and demand lifetimes for which a GPU readback was staged.
/// A later lease may request identical pixels under the same version.
#[cfg(any(feature = "wgpu", test))]
pub(crate) struct Readback {
    key: SourceKey,
    version: crate::node::SnapshotVersion,
    recipients: Vec<(Weak<Domain>, u64)>,
}

#[cfg(any(feature = "wgpu", test))]
impl Readback {
    pub(crate) fn begin(
        default: &Arc<Domain>,
        store: usize,
        transfer: &TransferSnapshot,
    ) -> Option<Arc<Self>> {
        static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let key = (store, transfer.source);
        let recipients: Vec<_> = store_domains(default, store)
            .into_iter()
            .filter_map(|domain| {
                let mut state = lock(&domain.state);
                if !state.wants_host_transfer(key)
                    || !state.local_payloads.get(&key).is_some_and(|local| {
                        local.held.is_some() && satisfies_version(local.version, transfer.version)
                    })
                {
                    return None;
                }
                let epoch = *state
                    .readback_epochs
                    .entry(key)
                    .or_insert_with(|| next_id(&NEXT_EPOCH));
                drop(state);
                Some((Arc::downgrade(&domain), epoch))
            })
            .collect();
        (!recipients.is_empty()).then(|| {
            Arc::new(Self {
                key,
                version: transfer.version,
                recipients,
            })
        })
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn covers(&self, next: &Self) -> bool {
        self.version >= next.version
            && next
                .recipients
                .iter()
                .all(|(_, epoch)| self.recipients.iter().any(|(_, prior)| prior == epoch))
    }

    pub(crate) fn complete(&self, transfer: &TransferSnapshot) -> bool {
        if self.key.1 != transfer.source
            || self.version != transfer.version
            || !host_transfer_is_complete(transfer)
        {
            return false;
        }
        let mut changed = false;
        for (domain, epoch) in &self.recipients {
            let Some(domain) = domain.upgrade() else {
                continue;
            };
            let mut state = lock(&domain.state);
            if state.readback_epochs.get(&self.key) != Some(epoch) {
                continue;
            }
            // Native publications can run ahead. Advance the host-byte timeline
            // independently, retaining native metadata and same-device GPU views.
            let mut payload = transfer.clone();
            #[cfg(feature = "wgpu")]
            {
                payload.gpu_images = None;
            }
            let Some(local) = state.local_payloads.get(&self.key) else {
                continue;
            };
            if local.version != payload.version && images_match(&payload, local) {
                payload.version = local.version;
                payload.held.clone_from(&local.held);
            }
            if state
                .payloads
                .get(&self.key)
                .is_some_and(|prior| prior.version >= payload.version)
            {
                continue;
            }
            Arc::make_mut(&mut state.payloads).insert(self.key, Arc::new(payload));
            drop(state);
            domain.notify();
            changed = true;
        }
        changed
    }
}

/// Whether any publication domain associated with `store` still has a live
/// reader for `source`.
#[cfg(test)]
pub(crate) fn wanted(default: &Arc<Domain>, store: usize, source: crate::TextureCacheId) -> bool {
    store_domains(default, store)
        .into_iter()
        .any(|domain| domain.wanted(store, source))
}

/// What foreign transport work any domain associated with `store` still needs
/// for this exact local version.
pub(crate) fn transfer_need(
    default: &Arc<Domain>,
    store: usize,
    source: crate::TextureCacheId,
    version: crate::node::SnapshotVersion,
) -> TransferNeed {
    let key = (store, source);
    let mut need = TransferNeed::default();
    for domain in store_domains(default, store) {
        let state = lock(&domain.state);
        #[cfg(feature = "wgpu")]
        if state.wants_gpu_share(key)
            && state
                .gpu_payloads
                .get(&key)
                .is_none_or(|current| !satisfies_version(current.version, version))
        {
            need.gpu_share = true;
        }
        if state.wants_host_transfer(key)
            && state
                .payloads
                .get(&key)
                .is_none_or(|current| !satisfies_version(current.version, version))
        {
            need.host_bytes = true;
        }
    }
    need
}

/// Whether any domain associated with `store` still needs this exact local
/// version exported. A metadata-only GPU publication remains needed until
/// its complete image set arrives; a complete stable version does no CPU
/// readback/upload work and emits no wake.
#[cfg(test)]
pub(crate) fn transfer_needed(
    default: &Arc<Domain>,
    store: usize,
    source: crate::TextureCacheId,
    version: crate::node::SnapshotVersion,
) -> bool {
    transfer_need(default, store, source, version).any()
}

pub(crate) fn late_local_version(
    default: &Arc<Domain>,
    store: usize,
    source: crate::TextureCacheId,
) -> Option<crate::node::SnapshotVersion> {
    store_domains(default, store)
        .into_iter()
        .map(|domain| domain.late_local_version(store, source))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .max()
}

pub(crate) fn publish_late_local(
    default: &Arc<Domain>,
    store: usize,
    transfer: TransferSnapshot,
) -> bool {
    if late_local_version(default, store, transfer.source).is_none() {
        return false;
    }
    let domains = store_domains(default, store);
    let Some((last, preceding)) = domains.split_last() else {
        return false;
    };
    let mut published = true;
    for domain in preceding {
        published &= domain.publish_late_local(store, transfer.clone());
    }
    last.publish_late_local(store, transfer) && published
}

#[cfg(test)]
pub(crate) fn freeze(default: &Arc<Domain>, reader_store: usize) {
    freeze_for_device(default, reader_store, None);
}

pub(crate) fn freeze_for_device(
    default: &Arc<Domain>,
    reader_store: usize,
    reader_device: Option<GpuDeviceId>,
) {
    let domains = boundary_domains(default, reader_store);
    for domain in domains {
        domain.start_boundary_with_device(reader_store, reader_device);
    }
}

pub(crate) fn finish_boundary(default: &Arc<Domain>, reader: usize) {
    for domain in boundary_domains(default, reader) {
        domain.finish_boundary(reader);
    }
}

pub(crate) fn selected(
    default: &Arc<Domain>,
    reader_store: usize,
    source: crate::TextureCacheId,
    publisher: Option<Publisher>,
) -> Result<Option<ResolvedTransfer>, usize> {
    if let Some(publisher) = publisher {
        let Some(domain) = resolve(publisher, default, reader_store) else {
            return Ok(None);
        };
        return domain.resolved_transfer_at_boundary(reader_store, source, Some(publisher));
    }
    let mut selected: HashMap<usize, ResolvedTransfer> = HashMap::new();
    for domain in store_domains(default, reader_store) {
        match domain.resolved_transfer_at_boundary(reader_store, source, None) {
            Ok(Some(transfer)) => {
                if let Some(existing) = selected.get(&transfer.store) {
                    let same_local = transfer.store == reader_store
                        && existing.snapshot.version == transfer.snapshot.version
                        && existing.snapshot.held == transfer.snapshot.held;
                    if !same_local {
                        return Err(selected.len().max(1) + 1);
                    }
                } else {
                    let _ = selected.insert(transfer.store, transfer);
                }
            }
            Ok(None) => {}
            Err(candidates) => return Err(candidates.max(2)),
        }
    }
    match selected.len() {
        0 => Ok(None),
        1 => Ok(selected.into_values().next()),
        candidates => Err(candidates),
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Resolves a publisher into the explicit domain it names. An unscoped
/// identity follows the application domain already bound to this renderer
/// store by its outer publishing root; without such a binding it uses the
/// compositor default. This is what makes a public `Publisher::window(id)`
/// inside `iced_luminate::application` name that application rather than an
/// unrelated process/compositor default.
pub(crate) fn resolve(
    publisher: Publisher,
    default: &Arc<Domain>,
    store: usize,
) -> Option<Arc<Domain>> {
    if let Some(id) = publisher.domain() {
        read(directory()).get(&id).and_then(Weak::upgrade)
    } else {
        let candidates: Vec<_> = {
            let memberships = read(store_memberships());
            memberships.get(&store).map_or_default(|entry| {
                entry
                    .registered
                    .iter()
                    .filter_map(Weak::upgrade)
                    .collect::<Vec<_>>()
            })
        };
        let mut bound: Vec<_> = candidates
            .into_iter()
            .filter(|domain| {
                lock(&domain.state)
                    .registrations
                    .keys()
                    .any(|(candidate, _)| *candidate == store)
            })
            .collect();
        bound.sort_unstable_by_key(|domain| domain.id);
        bound.dedup_by_key(|domain| domain.id);
        match bound.as_slice() {
            [] => Some(Arc::clone(default)),
            [domain] => Some(Arc::clone(domain)),
            many => {
                crate::diagnostics::log_once!(
                    warn,
                    "renderer store {store} is bound to {} publication domains; an unscoped publisher is unavailable",
                    many.len()
                );
                None
            }
        }
    }
}

struct PublishingState {
    claim: Mutex<Option<Claim>>,
}

impl Default for PublishingState {
    fn default() -> Self {
        Self {
            claim: Mutex::new(None),
        }
    }
}

fn ensure_claim(state: &PublishingState, renderer: &crate::Renderer, publisher: Publisher) {
    let (default, store, device) = crate::renderer::publication_owner(renderer);
    let domain = resolve(publisher, default, store);
    let mut claim = lock(&state.claim);
    if claim.as_ref().is_some_and(|claim| {
        domain
            .as_ref()
            .is_some_and(|domain| claim.matches(domain, store, publisher))
    }) {
        return;
    }
    // Drop the old registration before claiming the new one: two live
    // generations must never be invented by a renderer migration.
    *claim = None;
    *claim = domain.map(|domain| domain.claim_with_device(store, device, publisher));
}

/// A per-window publisher declaration.
///
/// Wrap a window's root content once. The wrapper binds `publisher` to the
/// actual renderer/store drawing that content; every named source drawn by
/// that renderer may then publish under this generation-aware claim. The
/// claim stays live with this widget's tree state and is removed immediately
/// when that state is dropped. Two renderer stores claiming one identity are
/// ambiguous, never resolved by registration or draw order.
#[allow(missing_debug_implementations)]
pub struct Publishing<'a, Message, Theme = iced_core::Theme> {
    publisher: Publisher,
    content: Element<'a, Message, Theme, crate::Renderer>,
}

/// Declares the publisher identity of one window renderer.
#[must_use]
pub fn publishing<'a, Message, Theme>(
    publisher: Publisher,
    content: impl Into<Element<'a, Message, Theme, crate::Renderer>>,
) -> Publishing<'a, Message, Theme> {
    Publishing {
        publisher,
        content: content.into(),
    }
}

impl<Message, Theme> Widget<Message, Theme, crate::Renderer> for Publishing<'_, Message, Theme>
where
    crate::Renderer: renderer::Renderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<PublishingState>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(PublishingState::default())
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &crate::Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        ensure_claim(
            tree.state.downcast_ref::<PublishingState>(),
            renderer,
            self.publisher,
        );
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &crate::Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &crate::Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        self.content.as_widget_mut().update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &crate::Renderer,
    ) -> mouse::Interaction {
        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            viewport,
            renderer,
        )
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut crate::Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        ensure_claim(
            tree.state.downcast_ref::<PublishingState>(),
            renderer,
            self.publisher,
        );
        self.content.as_widget().draw(
            &tree.children[0],
            renderer,
            theme,
            style,
            layout,
            cursor,
            viewport,
        );
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &crate::Renderer,
        viewport: &Rectangle,
        translation: iced_core::Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, crate::Renderer>> {
        self.content.as_widget_mut().overlay(
            &mut tree.children[0],
            layout,
            renderer,
            viewport,
            translation,
        )
    }
}

impl<'a, Message, Theme> From<Publishing<'a, Message, Theme>>
    for Element<'a, Message, Theme, crate::Renderer>
where
    Message: 'a,
    Theme: 'a,
    crate::Renderer: renderer::Renderer + 'a,
{
    fn from(publishing: Publishing<'a, Message, Theme>) -> Self {
        Element::new(publishing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    use iced_runtime::futures::futures::{StreamExt as _, executor::block_on};

    #[test]
    fn wake_task_redraws_for_each_batch_on_a_bounded_stack() {
        std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let scope = PublicationScope::new();
                let mut stream = task::into_stream(scope.wake_task::<()>()).unwrap();
                for _ in 0..10_000 {
                    scope.domain.notify();
                    scope.domain.notify();
                    assert!(matches!(
                        block_on(stream.next()),
                        Some(Action::Window(window::Action::RedrawAll))
                    ));
                    let mut cx = Context::from_waker(Waker::noop());
                    assert!(stream.as_mut().poll_next(&mut cx).is_pending());
                }
                drop(stream);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn assert_closed_scope(domain: &Weak<Domain>, publisher: Publisher, default: &Arc<Domain>) {
        // Parallel lookups may still be using a temporary directory reference.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while domain.strong_count() != 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(domain.strong_count(), 0, "the closed scope was retained");
        assert!(resolve(publisher, default, 1).is_none());
    }

    #[test]
    fn applications_are_isolated_and_dead_scopes_do_not_rebind() {
        let first = PublicationScope::new();
        let second = PublicationScope::new();
        let window = iced_core::window::Id::unique();
        let first_publisher = first.publisher(window);
        let second_publisher = second.publisher(window);
        assert_ne!(first_publisher, second_publisher);

        let first_domain = resolve(first_publisher, &second.domain, 1).unwrap();
        assert_eq!(first_domain.id(), first.domain.id());
        let former_domain = Arc::downgrade(&first_domain);
        drop(first_domain);
        drop(first);

        assert_closed_scope(&former_domain, first_publisher, &second.domain);
        assert_eq!(
            resolve(Publisher::window(window), &second.domain, 1)
                .unwrap()
                .id(),
            second.domain.id()
        );
    }

    #[test]
    fn a_live_claim_can_retain_a_scoped_domain() {
        let scope = PublicationScope::new();
        let publisher = scope.publisher(iced_core::window::Id::unique());
        let default = Domain::new();
        let claim = scope.domain.claim(703, publisher);
        let id = scope.domain.id();
        let former_domain = Arc::downgrade(&scope.domain);
        drop(scope);
        assert_eq!(resolve(publisher, &default, 1).unwrap().id(), id);
        drop(claim);
        assert_closed_scope(&former_domain, publisher, &default);
    }

    #[test]
    fn an_unscoped_publisher_follows_the_renderer_application_domain() {
        let default = Domain::new();
        let application = PublicationScope::new();
        let store = 701;
        let automatic = application.publisher(iced_core::window::Id::unique());
        let _automatic = application.domain.claim(store, automatic);

        let manual = Publisher::window(iced_core::window::Id::unique());
        let resolved = resolve(manual, &default, store).expect("one application binding");
        assert!(Arc::ptr_eq(&resolved, &application.domain));
        let _manual = resolved.claim(store, manual);
        assert_eq!(application.domain.registrations().len(), 2);
        assert_eq!(default.registrations().len(), 0);
    }

    #[test]
    fn an_unscoped_publisher_refuses_two_application_bindings() {
        let default = Domain::new();
        let first = PublicationScope::new();
        let second = PublicationScope::new();
        let store = 702;
        let _first = first
            .domain
            .claim(store, first.publisher(iced_core::window::Id::unique()));
        let _second = second
            .domain
            .claim(store, second.publisher(iced_core::window::Id::unique()));
        assert!(
            resolve(
                Publisher::window(iced_core::window::Id::unique()),
                &default,
                store,
            )
            .is_none(),
            "registration order must not choose an application"
        );
    }

    #[test]
    fn domain_id_allocation_stops_before_it_can_wrap() {
        use std::sync::atomic::AtomicU64;

        let next = AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_id(&next), u64::MAX - 1);
        let exhausted = std::panic::catch_unwind(|| next_id(&next));
        assert!(exhausted.is_err());
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn claims_are_generation_aware_coalesced_and_order_independent() {
        let domain = Domain::new();
        let _store7 = domain.register_store(7);
        let _store9 = domain.register_store(9);
        let a = Publisher::in_domain(iced_core::window::Id::unique(), domain.id());
        let b = Publisher::in_domain(iced_core::window::Id::unique(), domain.id());

        let a1 = domain.claim(7, a);
        let a2 = domain.claim(7, a);
        assert_eq!(a1.registration(), a2.registration());
        let b1 = domain.claim(7, b);
        let foreign = domain.claim(9, a);

        let mut registrations = domain.registrations();
        registrations.sort_unstable_by_key(|registration| registration.serial);
        assert_eq!(registrations.len(), 3);
        assert_eq!(registrations[0], a1.registration());
        assert_eq!(registrations[1], b1.registration());
        assert_eq!(registrations[2], foreign.registration());

        let first_serial = a1.registration().serial;
        drop(a1);
        assert!(
            domain
                .registrations()
                .iter()
                .any(|registration| registration.serial == first_serial)
        );
        drop(a2);
        assert!(
            !domain
                .registrations()
                .iter()
                .any(|registration| registration.serial == first_serial)
        );
        let recreated = domain.claim(7, a);
        assert_ne!(recreated.registration().serial, first_serial);
    }

    fn complete_readback(domain: &Arc<Domain>, store: usize, transfer: &TransferSnapshot) -> bool {
        Readback::begin(domain, store, transfer).is_some_and(|job| job.complete(transfer))
    }

    fn version(content: u64, placement: u64) -> crate::node::SnapshotVersion {
        crate::node::SnapshotVersion {
            generation: 1,
            content,
            placement,
        }
    }

    fn closed_transfer(
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
    ) -> TransferSnapshot {
        TransferSnapshot {
            source,
            version,
            held: None,
            images: Arc::from([]),
            #[cfg(feature = "wgpu")]
            gpu_images: None,
        }
    }

    fn image(encoding: TransferEncoding, bytes: [u8; 4]) -> TransferImage {
        TransferImage {
            size: iced_core::Size::new(1, 1),
            scale: 1.0,
            encoding,
            bytes: Arc::from(bytes),
        }
    }

    fn one_part_transfer(
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
        complete: bool,
    ) -> TransferSnapshot {
        TransferSnapshot {
            source,
            version,
            held: Some(crate::node::SourceHeld {
                extent: iced_core::Rectangle::new(
                    iced_core::Point::ORIGIN,
                    iced_core::Size::new(1.0, 1.0),
                ),
                layout_origin: iced_core::Point::ORIGIN,
                scale: 1.0,
                window_scale: 1.0,
                parts: vec![crate::node::Part {
                    rect: iced_core::Rectangle::new(
                        iced_core::Point::ORIGIN,
                        iced_core::Size::new(1.0, 1.0),
                    ),
                    size: iced_core::Size::new(1, 1),
                    own: None,
                    grid: (0, 0),
                }],
                to_root: iced_animate::transform::Homography::IDENTITY,
                placed: true,
                source_frame: 1,
            }),
            images: if complete {
                Arc::from([image(
                    TransferEncoding::EncodedSrgbPremultipliedRgba8,
                    [7, 0, 0, 255],
                )])
            } else {
                Arc::from([])
            },
            #[cfg(feature = "wgpu")]
            gpu_images: None,
        }
    }

    #[test]
    fn late_local_first_read_keeps_foreign_eligibility_and_completions_frozen() {
        let domain = Domain::new();
        let local = 51;
        let foreign = 52;
        let _local = domain.register_store(local);
        let _foreign = domain.register_store(foreign);
        let publisher = Publisher::in_domain(iced_core::window::Id::unique(), domain.id());
        let _claim = domain.claim(foreign, publisher);
        let source = crate::TextureCache::new();
        let other = crate::TextureCache::new();
        assert!(domain.demand(local, &source, None));
        assert!(domain.demand(local, &other, Some(publisher)));
        assert!(
            domain.publish_transfer(local, one_part_transfer(source.id(), version(8, 3), false))
        );
        domain.start_boundary(local);
        assert_eq!(
            domain.late_local_version(local, source.id()),
            Some(version(8, 3))
        );
        assert!(
            domain.publish_transfer(foreign, one_part_transfer(other.id(), version(4, 1), true))
        );
        assert!(matches!(
            domain.resolve_at_boundary(local, other.id(), Some(publisher)),
            Resolution::Missing
        ));
        assert!(
            domain.publish_late_local(local, one_part_transfer(source.id(), version(9, 4), false))
        );
        let selected = domain
            .resolved_transfer_at_boundary(local, source.id(), None)
            .expect("local source is unambiguous")
            .expect("late local payload");
        assert_eq!(selected.snapshot.version, version(9, 4));
        assert!(matches!(
            domain.resolve_at_boundary(local, other.id(), Some(publisher)),
            Resolution::Missing
        ));
        assert!(
            domain.late_local_version(local, source.id()).is_none(),
            "one local admission cannot refresh itself twice"
        );
        assert!(
            !domain
                .publish_late_local(local, one_part_transfer(source.id(), version(10, 5), false))
        );

        // The next real boundary sees the foreign completion, and that
        // selected source can never be replaced by a new local candidate.
        domain.start_boundary(local);
        assert!(domain.late_local_version(local, other.id()).is_none());
        assert!(
            !domain.publish_late_local(local, one_part_transfer(other.id(), version(5, 2), false))
        );
        let selected = domain
            .resolved_transfer_at_boundary(local, other.id(), None)
            .expect("one foreign source")
            .expect("completed foreign payload");
        assert_eq!(selected.store, foreign);
        assert_eq!(selected.snapshot.version, version(4, 1));

        let fresh = crate::TextureCache::new();
        assert!(domain.demand(local, &fresh, None));
        assert_eq!(
            domain
                .late_local_version(local, fresh.id())
                .expect("eligible fresh local source")
                .content,
            0
        );
        assert!(
            domain.publish_late_local(local, one_part_transfer(fresh.id(), version(1, 1), false))
        );
    }

    #[test]
    fn late_local_first_read_uses_frozen_scoped_claims_and_rejects_ambiguity() {
        let domain = Domain::new();
        let local = 61;
        let foreign = 62;
        let _local = domain.register_store(local);
        let _foreign = domain.register_store(foreign);
        let publisher = Publisher::in_domain(iced_core::window::Id::unique(), domain.id());
        let _claim = domain.claim(local, publisher);
        domain.start_boundary(local);
        // A later competing claim must not change this reader boundary's
        // already-frozen local publisher identity.
        let _later_claim = domain.claim(foreign, publisher);
        let source = crate::TextureCache::new();
        assert!(domain.demand(local, &source, None));
        assert!(
            domain.publish_late_local(local, one_part_transfer(source.id(), version(1, 1), false))
        );
        let selected = domain
            .resolved_transfer_at_boundary(local, source.id(), Some(publisher))
            .expect("the later competing claim is not in this boundary")
            .expect("the frozen local publisher's first source");
        assert_eq!(selected.store, local);

        assert!(
            domain.publish_transfer(foreign, one_part_transfer(source.id(), version(2, 1), true))
        );
        domain.start_boundary(local);
        assert!(matches!(
            domain.resolve_at_boundary(local, source.id(), None),
            Resolution::Ambiguous { candidates: 2 }
        ));
        assert!(domain.late_local_version(local, source.id()).is_none());
        assert!(
            !domain.publish_late_local(local, one_part_transfer(source.id(), version(3, 1), false))
        );
        assert!(matches!(
            domain.resolve_at_boundary(local, source.id(), Some(publisher)),
            Resolution::Ambiguous { candidates: 2 }
        ));
    }

    fn reference_convert(texel: [u8; 4], target: TransferEncoding) -> [u8; 4] {
        let decode = |encoded: f64| {
            if encoded <= 0.040_45 {
                encoded / 12.92
            } else {
                ((encoded + 0.055) / 1.055).powf(2.4)
            }
        };
        let encode = |linear: f64| {
            if linear <= 0.003_130_8 {
                12.92 * linear
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            }
        };
        let alpha = texel[3];
        let cap = (0..=255_u8)
            .rev()
            .find(|&byte| {
                // Classify the reference boundary by its sign, without moving it
                // by a tolerance. The assertion separately proves that the
                // independent f64 reference is not near an ambiguous sign.
                let margin =
                    decode(f64::from(byte) / 255.0) - f64::from(alpha) / 255.0;
                assert!(
                    margin.abs() > 1e-9 || (byte == alpha && (alpha == 0 || alpha == 255)),
                    "reference boundary is not separated: alpha={alpha}, byte={byte}, margin={margin}"
                );
                margin <= 0.0
            })
            .unwrap_or(0);
        let mut out = texel;
        for channel in &mut out[..3] {
            *channel = match target {
                TransferEncoding::EncodedSrgbPremultipliedRgba8 => {
                    if alpha == 0 {
                        0
                    } else if *channel >= cap {
                        alpha
                    } else {
                        let straight = (decode(f64::from(*channel) / 255.0)
                            / (f64::from(alpha) / 255.0))
                            .min(1.0);
                        (encode(straight) * f64::from(alpha)).round() as u8
                    }
                }
                TransferEncoding::LinearPremultipliedEncodedSrgbRgba8 => {
                    if alpha == 0 {
                        0
                    } else {
                        let straight = (f64::from(*channel) / f64::from(alpha)).min(1.0);
                        ((encode(decode(straight) * (f64::from(alpha) / 255.0)) * 255.0).round()
                            as u8)
                            .min(cap)
                    }
                }
            };
        }
        out
    }

    impl Domain {
        fn publish_complete(
            &self,
            store: usize,
            source: &crate::TextureCache,
            version: crate::node::SnapshotVersion,
        ) -> bool {
            self.demand(store, source, None);
            self.publish_transfer(store, one_part_transfer(source.id(), version, true))
        }
    }

    #[test]
    fn resolution_is_ambiguous_by_membership_not_registration_or_draw_order() {
        fn run(reverse: bool) -> (Resolution, Resolution) {
            let domain = Domain::new();
            let source_a = 11;
            let source_b = 12;
            let reader_id = 13;
            let _a = domain.register_store(source_a);
            let _b = domain.register_store(source_b);
            let _reader = domain.register_store(reader_id);
            let publisher = Publisher::window(iced_core::window::Id::unique());
            let (_claim_a, _claim_b) = if reverse {
                (
                    domain.claim(source_b, publisher),
                    domain.claim(source_a, publisher),
                )
            } else {
                (
                    domain.claim(source_a, publisher),
                    domain.claim(source_b, publisher),
                )
            };
            let source = crate::TextureCache::new();
            if reverse {
                assert!(domain.publish_complete(source_b, &source, version(1, 1)));
                assert!(domain.publish_complete(source_a, &source, version(1, 1)));
            } else {
                assert!(domain.publish_complete(source_a, &source, version(1, 1)));
                assert!(domain.publish_complete(source_b, &source, version(1, 1)));
            }
            domain.start_boundary(reader_id);
            (
                domain.resolve_at_boundary(reader_id, source.id(), None),
                domain.resolve_at_boundary(reader_id, source.id(), Some(publisher)),
            )
        }

        for (unnamed, explicit) in [run(false), run(true)] {
            assert_eq!(unnamed, Resolution::Ambiguous { candidates: 2 });
            assert_eq!(explicit, Resolution::Ambiguous { candidates: 2 });
        }
    }

    #[test]
    fn two_identities_on_one_renderer_are_ambiguous_for_both() {
        let domain = Domain::new();
        let source_store = 21;
        let reader_store = 22;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(reader_store);
        let first = Publisher::window(iced_core::window::Id::unique());
        let second = Publisher::window(iced_core::window::Id::unique());
        let _first = domain.claim(source_store, first);
        let _second = domain.claim(source_store, second);
        let source = crate::TextureCache::new();
        assert!(domain.publish_complete(source_store, &source, version(1, 1)));
        domain.start_boundary(reader_store);
        for publisher in [first, second] {
            assert_eq!(
                domain.resolve_at_boundary(reader_store, source.id(), Some(publisher)),
                Resolution::Ambiguous { candidates: 2 }
            );
        }
    }

    #[test]
    fn boundary_freezes_new_reader_availability_and_rejects_late_old_completion() {
        let domain = Domain::new();
        let source_store = 31;
        let reader_store = 32;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(reader_store);
        let _claim = domain.claim(
            source_store,
            Publisher::window(iced_core::window::Id::unique()),
        );
        let source = crate::TextureCache::new();

        domain.start_boundary(reader_store);
        assert!(domain.publish_complete(source_store, &source, version(2, 2)));
        assert!(!domain.publish_complete(source_store, &source, version(1, 1)));
        assert_eq!(
            domain.resolve_at_boundary(reader_store, source.id(), None),
            Resolution::Missing,
            "a first resolve after mid-frame completion keeps the boundary view"
        );

        domain.start_boundary(reader_store);
        assert!(matches!(
            domain.resolve_at_boundary(reader_store, source.id(), None),
            Resolution::Selected {
                store: 31,
                version: crate::node::SnapshotVersion {
                    content: 2,
                    placement: 2,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn an_unclaimed_publication_is_private_to_its_own_renderer() {
        let domain = Domain::new();
        let source_store = 41;
        let foreign_reader = 42;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(foreign_reader);
        let source = crate::TextureCache::new();
        assert!(domain.publish_complete(source_store, &source, version(1, 1)));

        domain.start_boundary(source_store);
        assert!(matches!(
            domain.resolve_at_boundary(source_store, source.id(), None),
            Resolution::Selected { store: 41, .. }
        ));

        domain.start_boundary(foreign_reader);
        assert_eq!(
            domain.resolve_at_boundary(foreign_reader, source.id(), None),
            Resolution::Missing,
            "a foreign unclaimed source is not a public candidate"
        );
    }

    #[test]
    fn a_local_private_source_does_not_win_over_a_claimed_foreign_source() {
        fn run(reverse: bool) -> Resolution {
            let domain = Domain::new();
            let reader_store = 51;
            let foreign_store = 52;
            let _reader = domain.register_store(reader_store);
            let _foreign = domain.register_store(foreign_store);
            let source = crate::TextureCache::new();
            let publisher = Publisher::window(iced_core::window::Id::unique());
            let _claim = domain.claim(foreign_store, publisher);
            if reverse {
                assert!(domain.publish_complete(foreign_store, &source, version(1, 1)));
                assert!(domain.publish_complete(reader_store, &source, version(1, 1)));
            } else {
                assert!(domain.publish_complete(reader_store, &source, version(1, 1)));
                assert!(domain.publish_complete(foreign_store, &source, version(1, 1)));
            }
            domain.start_boundary(reader_store);
            domain.resolve_at_boundary(reader_store, source.id(), None)
        }

        assert_eq!(run(false), Resolution::Ambiguous { candidates: 2 });
        assert_eq!(run(true), Resolution::Ambiguous { candidates: 2 });
    }

    #[test]
    fn demand_targets_private_local_and_public_claims_but_not_foreign_unclaimed() {
        let domain = Domain::new();
        let reader = 61;
        let claimed = 62;
        let unclaimed = 63;
        let _reader = domain.register_store(reader);
        let _claimed = domain.register_store(claimed);
        let _unclaimed = domain.register_store(unclaimed);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(claimed, publisher);
        let source = crate::TextureCache::new();

        assert!(domain.demand(reader, &source, None));
        assert_eq!(domain.demands_for(reader).len(), 1);
        assert_eq!(domain.demands_for(claimed).len(), 1);
        assert!(domain.demands_for(unclaimed).is_empty());
        assert!(
            !domain.demand(reader, &source, None),
            "a stable demand is coalesced"
        );
    }

    #[test]
    fn reader_interest_drop_cancels_demand_and_tracks_placement_dependency() {
        let domain = Domain::new();
        let reader = 64;
        let source_store = 65;
        let _reader = domain.register_store(reader);
        let _source_store = domain.register_store(source_store);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        let mut fixed = None;
        interest(
            &domain,
            reader,
            &source,
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut fixed,
        );
        let demand = demands(&domain, source_store);
        assert_eq!(demand.len(), 1);
        assert!(!demand[0].uses_placement);
        assert!(demand[0].requires_transfer);

        let mut placed = None;
        interest(
            &domain,
            reader,
            &source,
            Some(publisher),
            true,
            crate::node::DemandRegion::Whole,
            &mut placed,
        );
        assert!(demands(&domain, source_store)[0].uses_placement);
        drop(placed);
        assert!(!demands(&domain, source_store)[0].uses_placement);
        drop(fixed);
        assert!(
            demands(&domain, source_store).is_empty(),
            "a TextureCache handle alone is not a live reader"
        );
    }

    #[test]
    fn first_foreign_interest_wakes_an_existing_local_publication_for_export() {
        let domain = Domain::new();
        let source_store = 68;
        let foreign_reader = 69;
        let _source_store = domain.register_store(source_store);
        let _foreign_reader = domain.register_store(foreign_reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        let mut local = None;
        interest(
            &domain,
            source_store,
            &source,
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut local,
        );
        let local_demand = demands(&domain, source_store);
        assert_eq!(local_demand.len(), 1);
        assert!(
            !local_demand[0].requires_transfer,
            "same-store readers consume native immutable textures"
        );
        assert!(
            !wanted(&domain, source_store, source.id()),
            "local metadata demand does not keep a host transfer alive"
        );
        let after_local = domain.finished();

        let mut foreign = None;
        interest(
            &domain,
            foreign_reader,
            &source,
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut foreign,
        );
        assert!(
            domain.finished() > after_local,
            "the first foreign demand wakes an otherwise idle publisher"
        );
        assert!(demands(&domain, source_store)[0].requires_transfer);
        assert!(wanted(&domain, source_store, source.id()));

        drop(foreign);
        assert!(
            !demands(&domain, source_store)[0].requires_transfer,
            "dropping the last foreign lease cancels export work"
        );
        assert!(!wanted(&domain, source_store, source.id()));
        drop(local);
    }

    #[test]
    fn publisher_claim_release_cancels_matching_interests() {
        let domain = Domain::new();
        let reader = 66;
        let source_store = 67;
        let _reader = domain.register_store(reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();
        let mut live = None;
        interest(
            &domain,
            reader,
            &source,
            Some(publisher),
            true,
            crate::node::DemandRegion::Whole,
            &mut live,
        );
        assert_eq!(demands(&domain, source_store).len(), 1);
        drop(claim);
        assert!(
            demands(&domain, source_store).is_empty(),
            "a dropped publisher cannot retain or complete foreign work"
        );
        drop(live);
    }

    #[test]
    fn completion_checks_every_associated_domain_and_never_revives_a_closed_store() {
        let default = Domain::new();
        let scoped = Domain::new();
        let source_store = 86;
        let default_reader = 87;
        let scoped_reader = 88;
        let _default_source = default.register_store(source_store);
        let _default_reader = default.register_store(default_reader);
        let scoped_source = scoped.register_store(source_store);
        let _scoped_reader = scoped.register_store(scoped_reader);
        let default_publisher = Publisher::window(iced_core::window::Id::unique());
        let scoped_publisher = Publisher::window(iced_core::window::Id::unique());
        let _default_claim = default.claim(source_store, default_publisher);
        let scoped_claim = scoped.claim(source_store, scoped_publisher);
        let source = crate::TextureCache::new();

        let mut in_default = None;
        interest(
            &default,
            default_reader,
            &source,
            Some(default_publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut in_default,
        );
        let mut in_scope = None;
        interest(
            &scoped,
            scoped_reader,
            &source,
            Some(scoped_publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut in_scope,
        );
        assert!(wanted(&default, source_store, source.id()));

        drop(in_scope);
        assert!(
            wanted(&default, source_store, source.id()),
            "one associated domain's release cannot cancel another live reader"
        );
        drop(in_default);
        assert!(!wanted(&default, source_store, source.id()));

        let mut closing = None;
        interest(
            &scoped,
            scoped_reader,
            &source,
            Some(scoped_publisher),
            false,
            crate::node::DemandRegion::Whole,
            &mut closing,
        );
        assert!(wanted(&default, source_store, source.id()));
        drop(scoped_claim);
        assert!(
            !wanted(&default, source_store, source.id()),
            "a late callback cannot publish after the exact claim closed"
        );
        drop(scoped_source);
        let _new_generation = scoped.register_store(source_store);
        assert!(
            !wanted(&default, source_store, source.id()),
            "re-registering a numeric store id cannot revive an old interest"
        );
        drop(closing);
    }

    #[test]
    fn frozen_readers_share_payload_maps_and_retire_abandoned_sources_at_frame_end() {
        let domain = Domain::new();
        let store = 10100;
        let publisher = Publisher::in_domain(iced_core::window::Id::unique(), domain.id());
        let _claim = domain.claim(store, publisher);
        let readers: Vec<_> = (10101..10109).collect();
        let mut leases = Vec::new();
        let mut pixels = Vec::new();
        let mut sources = Vec::new();
        for i in 0..128 {
            let source = crate::TextureCache::new();
            let reader = readers[i % readers.len()];
            leases.push(domain.acquire_interest(
                store,
                &source,
                i as u64,
                reader,
                Some(publisher),
                false,
                crate::node::DemandRegion::Whole,
            ));
            let snapshot = one_part_transfer(source.id(), version(1, 1), true);
            pixels.push(Arc::downgrade(&snapshot.images[0].bytes));
            assert!(domain.publish_transfer(store, snapshot));
            sources.push(source);
        }
        for &reader in &readers {
            domain.start_boundary(reader);
            let state = lock(&domain.state);
            let frozen = &state.boundaries[&reader];
            assert!(Arc::ptr_eq(&state.payloads, &frozen.payloads));
            assert!(Arc::ptr_eq(&state.local_payloads, &frozen.local_payloads));
            #[cfg(feature = "wgpu")]
            assert!(Arc::ptr_eq(&state.gpu_payloads, &frozen.gpu_payloads));
        }
        // Retire seven windows. Each retains only its own prior-frame inputs.
        for &reader in &readers[1..] {
            domain.finish_boundary(reader);
            assert_eq!(lock(&domain.state).boundaries[&reader].payloads.len(), 16);
        }
        drop(leases);
        {
            let state = lock(&domain.state);
            assert!(state.interests.is_empty() && state.reader_keys.is_empty());
            assert!(state.local_payloads.is_empty() && state.payloads.is_empty());
            #[cfg(feature = "wgpu")]
            assert!(state.gpu_payloads.is_empty());
            assert!(
                readers[1..]
                    .iter()
                    .all(|reader| state.boundaries[reader].payloads.is_empty())
            );
        }
        // A first read of an unrelated source late in an active frame still
        // observes exactly what was complete at the start of that frame.
        assert!(
            domain
                .resolved_transfer_at_boundary(readers[0], sources[1].id(), Some(publisher))
                .unwrap()
                .is_some()
        );
        assert!(pixels.iter().all(|image| image.strong_count() > 0));
        domain.finish_boundary(readers[0]);
        assert!(pixels.iter().all(|image| image.strong_count() == 0));
    }

    #[test]
    fn foreign_reader_tracks_completed_frames_while_local_publication_runs_ahead() {
        let domain = Domain::new();
        let store = 10501;
        let reader = 10502;
        let _store = domain.register_store(store);
        let _reader = domain.register_store(reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(store, publisher);
        let source = crate::TextureCache::new();
        let _lease = domain.acquire_interest(
            store,
            &source,
            1,
            reader,
            Some(publisher),
            true,
            crate::node::DemandRegion::Whole,
        );
        let frame = |v, full| one_part_transfer(source.id(), version(v, v), full);
        let selected = |target| {
            domain
                .resolved_transfer_at_boundary(target, source.id(), Some(publisher))
                .unwrap()
                .unwrap()
                .snapshot
        };
        assert!(domain.publish_transfer(store, frame(1, true)));
        let mut previous = Readback::begin(&domain, store, &frame(1, false)).unwrap();
        for v in 2..=16 {
            domain.start_boundary(reader);
            let frozen = selected(reader);
            assert!(domain.publish_transfer(store, frame(v, false)));
            assert_eq!(previous.complete(&frame(v - 1, true)), v > 2);
            assert!(Arc::ptr_eq(&frozen, &selected(reader)));
            domain.start_boundary(store);
            assert_eq!(selected(store).version, version(v, v));
            domain.start_boundary(reader);
            assert_eq!(selected(reader).version, version(v - 1, v - 1));
            assert_eq!(selected(reader).images.len(), 1);
            previous = Readback::begin(&domain, store, &frame(v, false)).unwrap();
        }
        assert!(domain.publish_transfer(store, frame(17, true)));
        assert!(!previous.complete(&frame(16, true)));
        domain.start_boundary(reader);
        assert_eq!(selected(reader).version, version(17, 17));
    }

    #[test]
    fn readbacks_expire_on_last_foreign_lease_claim_store_close_and_generation_change() {
        let domain = Domain::new();
        let store = 10503;
        let reader = 10504;
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let registration = domain.register_store(store);
        let claim = domain.claim(store, publisher);
        let source = crate::TextureCache::new();
        let lease = |serial| {
            domain.acquire_interest(
                store,
                &source,
                serial,
                reader,
                Some(publisher),
                true,
                crate::node::DemandRegion::Whole,
            )
        };
        let local = domain.acquire_interest(
            store,
            &source,
            7,
            store,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        let frame = |v, full| one_part_transfer(source.id(), v, full);
        let begin = |v| {
            let metadata = frame(v, false);
            domain.publish_transfer(store, metadata.clone());
            Readback::begin(&domain, store, &metadata).unwrap()
        };
        let first = version(1, 1);
        let original = lease(1);
        let stale = begin(first);
        drop(original);
        let restored = lease(2);
        let current = begin(first);
        #[cfg(feature = "wgpu")]
        assert!(!stale.covers(&current));
        assert!(!stale.complete(&frame(first, true)));
        drop(claim);
        let new_claim = domain.claim(store, publisher);
        let reclaimed = lease(3);
        let reclaimed_job = begin(first);
        assert!(!current.complete(&frame(first, true)));

        drop((local, restored, reclaimed, new_claim, registration));
        let _reopened = domain.claim(store, publisher);
        let _lease = lease(4);
        let before_close = begin(first);
        assert!(!reclaimed_job.complete(&frame(first, true)));
        assert!(domain.publish_transfer(store, closed_transfer(source.id(), version(2, 1))));
        let before_generation = begin(version(3, 1));
        assert!(!before_close.complete(&frame(first, true)));
        let later = crate::node::SnapshotVersion {
            generation: 2,
            ..first
        };
        let latest = begin(later);
        assert!(!before_generation.complete(&frame(version(3, 1), true)));
        assert!(latest.complete(&frame(later, true)));
    }

    #[test]
    fn readback_only_reaches_domains_that_requested_it_at_staging() {
        let first = Domain::new();
        let later = Domain::new();
        let store = 10505;
        let reader = 10506;
        let _first = first.register_store(store);
        let _later = later.register_store(store);
        let source = crate::TextureCache::new();
        let _lease = first.acquire_interest(
            store,
            &source,
            1,
            reader,
            None,
            true,
            crate::node::DemandRegion::Whole,
        );
        let metadata = one_part_transfer(source.id(), version(1, 1), false);
        let pixels = one_part_transfer(source.id(), metadata.version, true);
        assert!(publish(&first, store, metadata.clone()));
        let pending = Readback::begin(&first, store, &metadata).unwrap();
        let _lease = later.acquire_interest(
            store,
            &source,
            2,
            reader,
            None,
            true,
            crate::node::DemandRegion::Whole,
        );
        assert!(publish(&first, store, metadata.clone()));
        let both = Readback::begin(&first, store, &metadata).unwrap();
        #[cfg(feature = "wgpu")]
        assert!(!pending.covers(&both));
        let placed = version(1, 2);
        assert!(first.publish_transfer(store, one_part_transfer(source.id(), placed, false)));
        assert!(pending.complete(&pixels));
        assert_eq!(
            lock(&first.state).payloads[&(store, source.id())].version,
            placed
        );
        assert!(lock(&later.state).payloads.is_empty());
        assert!(both.complete(&pixels));
        assert_eq!(
            lock(&later.state).payloads[&(store, source.id())].version,
            metadata.version
        );
    }

    #[test]
    fn local_only_demand_releases_host_pixels_and_callbacks_require_a_current_announcement() {
        let domain = Domain::new();
        let store = 10200;
        let _store = domain.register_store(store);
        let source = crate::TextureCache::new();
        let local = domain.acquire_interest(
            store,
            &source,
            1,
            store,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        let foreign = domain.acquire_interest(
            store,
            &source,
            2,
            store + 1,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        let full = one_part_transfer(source.id(), version(1, 1), true);
        let image = Arc::downgrade(&full.images[0].bytes);
        assert!(domain.publish_transfer(store, full));
        domain.start_boundary(store);
        domain.finish_boundary(store);
        drop(foreign);
        assert_eq!(image.strong_count(), 0);
        let stale = || one_part_transfer(source.id(), version(1, 1), true);
        assert!(!complete_readback(&domain, store, &stale()));
        assert!(
            domain
                .resolved_transfer_at_boundary(store, source.id(), None)
                .unwrap()
                .is_some()
        );
        drop(local);
        assert!(!complete_readback(&domain, store, &stale()));
        let _again = domain.acquire_interest(
            store,
            &source,
            3,
            store + 1,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        assert!(!complete_readback(&domain, store, &stale()));
        assert!(
            domain.publish_transfer(store, one_part_transfer(source.id(), version(2, 1), false))
        );
        assert!(!complete_readback(&domain, store, &stale()));
        assert!(complete_readback(
            &domain,
            store,
            &one_part_transfer(source.id(), version(2, 1), true)
        ));
    }

    #[test]
    fn foreign_pixels_can_be_exported_again_after_placement_demand_ends() {
        let domain = Domain::new();
        let store = 10300;
        let _store = domain.register_store(store);
        let source = crate::TextureCache::new();
        let _local = domain.acquire_interest(
            store,
            &source,
            1,
            store,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        let placed = domain.acquire_interest(
            store,
            &source,
            2,
            store + 1,
            None,
            true,
            crate::node::DemandRegion::Whole,
        );
        assert!(
            domain.publish_transfer(store, one_part_transfer(source.id(), version(7, 3), true))
        );
        drop(placed);
        let _fixed = domain.acquire_interest(
            store,
            &source,
            3,
            store + 1,
            None,
            false,
            crate::node::DemandRegion::Whole,
        );
        let fixed = version(7, 0);
        assert!(transfer_needed(&domain, store, source.id(), fixed));
        assert!(complete_readback(
            &domain,
            store,
            &one_part_transfer(source.id(), fixed, true)
        ));
        assert!(!transfer_needed(&domain, store, source.id(), fixed));
        assert_eq!(
            lock(&domain.state).payloads[&(store, source.id())].version,
            version(7, 3)
        );
    }

    #[test]
    fn payload_completion_is_atomic_and_late_versions_cannot_replace_it() {
        let domain = Domain::new();
        let source_store = 71;
        let reader_store = 72;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(reader_store);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();
        assert!(domain.demand(reader_store, &source, None));

        assert!(
            domain.publish_transfer(source_store, closed_transfer(source.id(), version(2, 2)),)
        );
        assert!(
            !domain.publish_transfer(source_store, closed_transfer(source.id(), version(1, 9)),)
        );
        domain.start_boundary(reader_store);
        assert_eq!(
            domain.resolve_at_boundary(reader_store, source.id(), None),
            Resolution::Missing
        );
        let selected = domain
            .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(selected.store, source_store);
        assert_eq!(selected.snapshot.version, version(2, 2));
        assert!(selected.snapshot.held.is_none());
        assert!(selected.snapshot.images.is_empty());
    }

    #[test]
    fn closed_sources_reopen_locally_before_the_foreign_transfer_completes() {
        let domain = Domain::new();
        let local = 75;
        let foreign = 76;
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _local = domain.register_store(local);
        let _claim = domain.claim(foreign, publisher);
        let source = crate::TextureCache::new();
        assert!(domain.demand(local, &source, None));
        for store in [local, foreign] {
            assert!(domain.publish_transfer(store, closed_transfer(source.id(), version(1, 1))));
        }
        domain.start_boundary(local);
        assert_eq!(
            domain.late_local_version(local, source.id()),
            Some(version(1, 1))
        );
        assert!(
            domain.publish_late_local(local, one_part_transfer(source.id(), version(2, 1), false))
        );

        assert!(domain.publish_transfer(
            foreign,
            one_part_transfer(source.id(), version(2, 1), false)
        ));
        domain.start_boundary(local);
        assert!(
            matches!(domain.resolve_at_boundary(local, source.id(), None), Resolution::Selected { store, .. } if store == local)
        );
        assert!(
            domain.publish_transfer(foreign, one_part_transfer(source.id(), version(2, 1), true))
        );
        assert!(
            matches!(domain.resolve_at_boundary(local, source.id(), None), Resolution::Selected { store, .. } if store == local)
        );
        domain.start_boundary(local);
        assert_eq!(
            domain.resolve_at_boundary(local, source.id(), None),
            Resolution::Ambiguous { candidates: 2 }
        );

        assert!(domain.publish_transfer(local, closed_transfer(source.id(), version(3, 1))));
        domain.start_boundary(local);
        assert!(
            matches!(domain.resolve_at_boundary(local, source.id(), None), Resolution::Selected { store, .. } if store == foreign)
        );
        assert_eq!(domain.late_local_version(local, source.id()), None);
    }

    #[test]
    fn local_metadata_does_not_displace_the_latest_complete_foreign_payload() {
        let domain = Domain::new();
        let source_store = 73;
        let reader_store = 74;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(reader_store);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();
        assert!(domain.demand(reader_store, &source, None));

        assert!(domain.publish_transfer(
            source_store,
            one_part_transfer(source.id(), version(1, 1), true),
        ));
        assert!(!transfer_needed(
            &domain,
            source_store,
            source.id(),
            version(1, 1),
        ));
        assert!(domain.publish_transfer(
            source_store,
            one_part_transfer(source.id(), version(2, 2), false),
        ));
        assert!(transfer_needed(
            &domain,
            source_store,
            source.id(),
            version(2, 2),
        ));

        domain.start_boundary(source_store);
        let local = domain
            .resolved_transfer_at_boundary(source_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(local.snapshot.version, version(2, 2));
        assert!(local.snapshot.images.is_empty());

        domain.start_boundary(reader_store);
        let foreign = domain
            .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(foreign.snapshot.version, version(1, 1));
        assert_eq!(foreign.snapshot.images.len(), 1);

        assert!(domain.publish_transfer(
            source_store,
            one_part_transfer(source.id(), version(2, 2), true),
        ));
        assert!(!transfer_needed(
            &domain,
            source_store,
            source.id(),
            version(2, 2),
        ));
        assert!(
            !domain.publish_transfer(
                source_store,
                one_part_transfer(source.id(), version(2, 2), false),
            ),
            "a duplicate metadata announcement cannot downgrade completion"
        );
        domain.start_boundary(reader_store);
        let foreign = domain
            .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(foreign.snapshot.version, version(2, 2));
        assert_eq!(foreign.snapshot.images.len(), 1);
    }

    #[test]
    fn storage_conversion_is_explicit_and_same_backend_is_byte_identical() {
        let wgpu = image(
            TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            [73, 0, 0, 17],
        );
        let same = wgpu.bytes_for(wgpu.encoding);
        assert!(Arc::ptr_eq(&same, &wgpu.bytes));
        let tiny = wgpu.bytes_for(TransferEncoding::EncodedSrgbPremultipliedRgba8);
        assert_eq!(&*tiny, &[17, 0, 0, 17]);
        assert_eq!(
            &*tiny,
            &reference_convert(
                [73, 0, 0, 17],
                TransferEncoding::EncodedSrgbPremultipliedRgba8
            )
        );

        let tiny = image(
            TransferEncoding::EncodedSrgbPremultipliedRgba8,
            [17, 0, 0, 17],
        );
        let same = tiny.bytes_for(tiny.encoding);
        assert!(Arc::ptr_eq(&same, &tiny.bytes));
        let wgpu = tiny.bytes_for(TransferEncoding::LinearPremultipliedEncodedSrgbRgba8);
        assert_eq!(&*wgpu, &[73, 0, 0, 17]);
        assert_eq!(
            &*wgpu,
            &reference_convert(
                [17, 0, 0, 17],
                TransferEncoding::LinearPremultipliedEncodedSrgbRgba8
            )
        );

        for alpha in 0..=255_u8 {
            for working in 0..=alpha {
                let input = image(
                    TransferEncoding::EncodedSrgbPremultipliedRgba8,
                    [working, working, working, alpha],
                );
                let actual = input.bytes_for(TransferEncoding::LinearPremultipliedEncodedSrgbRgba8);
                assert_eq!(
                    &*actual,
                    &reference_convert(
                        [working, working, working, alpha],
                        TransferEncoding::LinearPremultipliedEncodedSrgbRgba8
                    ),
                    "encoded-premultiplied {working} at alpha {alpha}"
                );
            }
            let cap = iced_animate::__internal::premultiplied::srgb_cap()[usize::from(alpha)];
            for cache in 0..=cap {
                let input = image(
                    TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                    [cache, cache, cache, alpha],
                );
                let actual = input.bytes_for(TransferEncoding::EncodedSrgbPremultipliedRgba8);
                assert_eq!(
                    &*actual,
                    &reference_convert(
                        [cache, cache, cache, alpha],
                        TransferEncoding::EncodedSrgbPremultipliedRgba8
                    ),
                    "linear-premultiplied {cache} at alpha {alpha}"
                );
            }
        }
    }

    #[test]
    fn an_explicit_scope_routes_demand_completion_and_boundary_selection() {
        let default = Domain::new();
        let scope = PublicationScope::new();
        let reader_store = 81;
        let source_store = 82;
        let _reader = default.register_store(reader_store);
        let publisher = scope.publisher(iced_core::window::Id::unique());
        let _claim = scope.domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        assert!(demand(&default, reader_store, &source, Some(publisher)));
        assert_eq!(demands(&default, source_store).len(), 1);
        assert!(publish(
            &default,
            source_store,
            closed_transfer(source.id(), version(3, 4)),
        ));
        freeze(&default, reader_store);
        let selected = selected(&default, reader_store, source.id(), Some(publisher))
            .unwrap()
            .unwrap();
        assert_eq!(selected.store, source_store);
        assert_eq!(selected.snapshot.version, version(3, 4));
    }

    #[test]
    fn an_unscoped_reader_can_select_a_scoped_window_in_its_application() {
        let default = Domain::new();
        let scope = PublicationScope::new();
        let reader_store = 84;
        let source_store = 85;
        let _reader = scope.domain.claim(
            reader_store,
            scope.publisher(iced_core::window::Id::unique()),
        );
        let window = iced_core::window::Id::unique();
        let scoped = scope.publisher(window);
        let unscoped = Publisher::window(window);
        let claim = scope.domain.claim(source_store, scoped);
        let alias = resolve(unscoped, &default, source_store)
            .expect("the source's application domain")
            .claim(source_store, unscoped);
        assert_eq!(claim.registration(), alias.registration());

        let source = crate::TextureCache::new();
        let mut reader = None;
        interest(
            &default,
            reader_store,
            &source,
            Some(unscoped),
            false,
            crate::node::DemandRegion::Whole,
            &mut reader,
        );
        let requested = demands(&default, source_store);
        assert_eq!(requested.len(), 1);
        assert_eq!(requested[0].source.id(), source.id());
        assert!(requested[0].requires_transfer);

        assert!(publish(
            &default,
            source_store,
            closed_transfer(source.id(), version(3, 4))
        ));
        freeze(&default, reader_store);
        for publisher in [scoped, unscoped] {
            let transfer = selected(&default, reader_store, source.id(), Some(publisher))
                .unwrap()
                .expect("both handles name the same completed publication");
            assert_eq!(transfer.store, source_store);
            assert_eq!(transfer.claim_generation, Some(claim.registration().serial));
        }

        let unrelated = PublicationScope::new();
        assert!(
            selected(
                &default,
                reader_store,
                source.id(),
                Some(unrelated.publisher(window))
            )
            .unwrap()
            .is_none()
        );
        drop(claim);
        assert_eq!(demands(&default, source_store).len(), 1);
        drop(alias);
        assert!(demands(&default, source_store).is_empty());
    }

    #[test]
    fn an_unscoped_manual_claim_joins_the_app_domain_and_conflicts_explicitly() {
        let default = Domain::new();
        let automatic = PublicationScope::new();
        let store = 83;
        let _default_store = default.register_store(store);
        let _automatic_store = automatic.domain.register_store(store);
        let manual_publisher = Publisher::window(iced_core::window::Id::unique());
        let automatic_publisher = automatic.publisher(iced_core::window::Id::unique());
        let _automatic = automatic.domain.claim(store, automatic_publisher);
        let manual_domain =
            resolve(manual_publisher, &default, store).expect("the automatic application binding");
        assert!(Arc::ptr_eq(&manual_domain, &automatic.domain));
        let _manual = manual_domain.claim(store, manual_publisher);
        let source = crate::TextureCache::new();
        let transfer = one_part_transfer(source.id(), version(13, 21), true);

        assert!(automatic.domain.demand(store, &source, None));
        assert!(publish(&default, store, transfer));
        freeze(&default, store);

        assert!(
            matches!(selected(&default, store, source.id(), None), Err(2)),
            "two identities on one renderer must not gain an order-dependent winner"
        );
        for publisher in [manual_publisher, automatic_publisher] {
            assert!(matches!(
                selected(&default, store, source.id(), Some(publisher)),
                Err(2)
            ));
        }
    }

    #[test]
    fn publication_wakes_are_scoped_and_stable_states_do_not_spin() {
        fn poll(past: &mut Pin<Box<impl Future<Output = u64>>>) -> Poll<u64> {
            let mut context = Context::from_waker(Waker::noop());
            past.as_mut().poll(&mut context)
        }

        let scope = PublicationScope::new();
        let unrelated = PublicationScope::new();
        let store = 91;
        let reader = 92;
        let source = crate::TextureCache::new();
        let publisher = scope.publisher(iced_core::window::Id::unique());
        let _reader = scope.domain.register_store(reader);

        let mut wake = Box::pin(scope.domain.wakes.changed_after(scope.domain.finished()));
        let unrelated_revision = unrelated.domain.finished();
        assert!(poll(&mut wake).is_pending());

        let claim = scope.domain.claim(store, publisher);
        let claim_revision = match poll(&mut wake) {
            Poll::Ready(revision) => revision,
            Poll::Pending => panic!("a new publisher claim must wake its application"),
        };
        assert_eq!(unrelated.domain.finished(), unrelated_revision);

        let mut wake = Box::pin(scope.domain.wakes.changed_after(claim_revision));
        assert!(poll(&mut wake).is_pending());
        assert!(scope.domain.demand(reader, &source, Some(publisher)));
        let demand_revision = match poll(&mut wake) {
            Poll::Ready(revision) => revision,
            Poll::Pending => panic!("a first source demand must wake an idle publisher"),
        };

        assert!(!scope.domain.demand(reader, &source, Some(publisher)));
        assert_eq!(scope.domain.finished(), demand_revision);

        let mut wake = Box::pin(scope.domain.wakes.changed_after(demand_revision));
        assert!(poll(&mut wake).is_pending());
        assert!(
            scope
                .domain
                .publish_transfer(store, closed_transfer(source.id(), version(8, 13)),)
        );
        let completion_revision = match poll(&mut wake) {
            Poll::Ready(revision) => revision,
            Poll::Pending => panic!("a completed transfer must wake an idle reader"),
        };

        assert!(
            !scope
                .domain
                .publish_transfer(store, closed_transfer(source.id(), version(8, 13)),)
        );
        assert_eq!(scope.domain.finished(), completion_revision);
        assert_eq!(unrelated.domain.finished(), unrelated_revision);

        drop(claim);
        assert!(scope.domain.finished() > completion_revision);
    }

    #[test]
    fn store_registration_drop_wakes_publication_events() {
        let scope = PublicationScope::new();
        let registration = scope.domain.register_store(9101);
        let mut events = Box::pin(publication_events(Arc::downgrade(&scope.domain)));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(events.as_mut().poll_next(&mut cx).is_pending());

        drop(registration);
        assert_eq!(block_on(events.next()), Some(()));
    }

    #[test]
    fn wakes_do_not_pin_domain_and_terminate_cleanly_on_drop() {
        let scope = PublicationScope::new();
        let weak = Arc::downgrade(&scope.domain);
        let mut stream = task::into_stream(scope.wake_task::<()>()).unwrap();
        let mut events = Box::pin(publication_events(Arc::downgrade(&scope.domain)));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(stream.as_mut().poll_next(&mut cx).is_pending());
        assert!(events.as_mut().poll_next(&mut cx).is_pending());

        drop(scope);
        assert_eq!(
            weak.strong_count(),
            0,
            "wake streams must hold Weak<Domain> and never pin the domain"
        );
        assert!(block_on(stream.next()).is_none());
        assert!(block_on(events.next()).is_none());
    }

    #[test]
    fn wait_for_complete_returns_immediately_for_mismatched_domain() {
        let first = PublicationScope::new();
        let second = PublicationScope::new();
        let foreign_publisher = second.publisher(iced_core::window::Id::unique());
        let source = crate::TextureCache::new();

        let mut future = Box::pin(first.wait_for_complete(foreign_publisher, source.id()));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            matches!(future.as_mut().poll(&mut cx), Poll::Ready(())),
            "mismatched domain must return immediately instead of hanging forever"
        );
    }

    #[test]
    fn multi_domain_selected_detects_foreign_ambiguity_instead_of_overwriting() {
        let default = Domain::new();
        let scoped = Domain::new();
        let reader_store = 9201;
        let foreign_store = 9202;
        let _r1 = default.register_store(reader_store);
        let _r2 = scoped.register_store(reader_store);
        let pub_default = Publisher::window(iced_core::window::Id::unique());
        let pub_scoped = Publisher::in_domain(iced_core::window::Id::unique(), scoped.id());
        let _c1 = default.claim(foreign_store, pub_default);
        let _c2 = scoped.claim(foreign_store, pub_scoped);
        let source = crate::TextureCache::new();
        assert!(default.demand(reader_store, &source, None));
        assert!(scoped.demand(reader_store, &source, None));
        assert!(default.publish_transfer(
            foreign_store,
            one_part_transfer(source.id(), version(1, 1), true),
        ));
        assert!(scoped.publish_transfer(
            foreign_store,
            one_part_transfer(source.id(), version(2, 1), true),
        ));
        freeze(&default, reader_store);
        assert!(
            matches!(selected(&default, reader_store, source.id(), None), Err(2)),
            "two domains publishing the same foreign store must be ambiguous, not overwritten"
        );
    }

    #[test]
    fn metadata_only_publish_does_not_wake_foreign_subscribers_before_pixels_arrive() {
        let domain = Domain::new();
        let source_store = 9301;
        let foreign_reader = 9302;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(foreign_reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();
        let _lease = domain.acquire_interest(
            source_store,
            &source,
            1,
            foreign_reader,
            Some(publisher),
            true,
            crate::node::DemandRegion::Whole,
        );
        let before = domain.finished();

        // Metadata-only local update must not wake foreign subscribers.
        assert!(domain.publish_transfer(
            source_store,
            one_part_transfer(source.id(), version(1, 1), false),
        ));
        assert_eq!(
            domain.finished(),
            before,
            "metadata-only local announcement must not emit a redundant foreign wake"
        );

        // Full transfer completion wakes foreign subscribers once.
        assert!(domain.publish_transfer(
            source_store,
            one_part_transfer(source.id(), version(1, 1), true),
        ));
        assert_eq!(
            domain.finished(),
            before + 1,
            "complete foreign transfer wakes subscribers exactly once"
        );
    }

    #[test]
    fn second_cross_window_reader_with_new_demand_wakes_idle_publisher() {
        let domain = Domain::new();
        let source_store = 9401;
        let foreign_reader = 9402;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(foreign_reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        let region_a = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 0.0),
            iced_core::Size::new(64.0, 64.0),
        ));
        let region_b = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 8_000.0),
            iced_core::Size::new(64.0, 64.0),
        ));

        // First foreign reader wakes the publisher.
        let before_first = domain.finished();
        let _lease_a = domain.acquire_interest(
            source_store,
            &source,
            1,
            foreign_reader,
            Some(publisher),
            false,
            region_a,
        );
        assert_eq!(
            domain.finished(),
            before_first + 1,
            "first foreign reader must wake the publisher"
        );

        // Second foreign reader over a different tile must immediately wake
        // the idle publisher even though `readers.is_empty()`, `uses_placement`,
        // and `any(foreign)` are all unchanged.
        let before_second = domain.finished();
        let _lease_b = domain.acquire_interest(
            source_store,
            &source,
            2,
            foreign_reader,
            Some(publisher),
            false,
            region_b,
        );
        assert_eq!(
            domain.finished(),
            before_second + 1,
            "second cross-window reader with a new demand region must wake the publisher"
        );

        // A third foreign reader over an already-demanded region must not
        // spuriously wake the publisher.
        let before_dup = domain.finished();
        let _lease_dup = domain.acquire_interest(
            source_store,
            &source,
            3,
            foreign_reader,
            Some(publisher),
            false,
            region_a,
        );
        assert_eq!(
            domain.finished(),
            before_dup,
            "duplicate foreign demand region must not emit a redundant wake"
        );

        // A same-store reader over yet another region does not emit a
        // cross-window wake because its own store is already driving the frame.
        let region_c = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 12_000.0),
            iced_core::Size::new(64.0, 64.0),
        ));
        let before_local = domain.finished();
        let _lease_local = domain.acquire_interest(
            source_store,
            &source,
            4,
            source_store,
            Some(publisher),
            false,
            region_c,
        );
        assert_eq!(
            domain.finished(),
            before_local,
            "same-store reader acquisition should not trigger a cross-window wake"
        );
    }

    #[test]
    fn removing_foreign_reader_with_disjoint_demand_wakes_idle_publisher() {
        let domain = Domain::new();
        let source_store = 9501;
        let foreign_reader = 9502;
        let _source = domain.register_store(source_store);
        let _reader = domain.register_store(foreign_reader);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        let region_a = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 0.0),
            iced_core::Size::new(64.0, 64.0),
        ));
        let region_b = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 8_000.0),
            iced_core::Size::new(64.0, 64.0),
        ));

        let lease_a = domain.acquire_interest(
            source_store,
            &source,
            1,
            foreign_reader,
            Some(publisher),
            false,
            region_a,
        );
        let lease_a_dup = domain.acquire_interest(
            source_store,
            &source,
            2,
            foreign_reader,
            Some(publisher),
            false,
            region_a,
        );
        let lease_b = domain.acquire_interest(
            source_store,
            &source,
            3,
            foreign_reader,
            Some(publisher),
            false,
            region_b,
        );

        // Removing a duplicate foreign reader over an identical region does
        // not shrink demanded regions and must not emit a redundant wake.
        let before_dup_drop = domain.finished();
        drop(lease_a_dup);
        assert_eq!(
            domain.finished(),
            before_dup_drop,
            "dropping a duplicate foreign reader over the same region must not spuriously wake"
        );

        // Removing the only foreign reader over `region_b` while `lease_a`
        // remains must immediately wake the idle publisher so it can shed
        // `region_b`'s tile.
        let before_disjoint_drop = domain.finished();
        drop(lease_b);
        assert_eq!(
            domain.finished(),
            before_disjoint_drop + 1,
            "dropping a foreign reader holding a disjoint region must wake the publisher"
        );

        // Dropping a `Whole` foreign reader when only bounded `lease_a`
        // remains must also wake the publisher.
        let lease_whole = domain.acquire_interest(
            source_store,
            &source,
            4,
            foreign_reader,
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
        );
        let before_whole_drop = domain.finished();
        drop(lease_whole);
        assert_eq!(
            domain.finished(),
            before_whole_drop + 1,
            "dropping a Whole foreign reader when only bounded readers remain must wake the publisher"
        );

        // Dropping the last reader wakes the publisher as well.
        let before_last_drop = domain.finished();
        drop(lease_a);
        assert_eq!(
            domain.finished(),
            before_last_drop + 1,
            "dropping the final foreign reader must wake the publisher"
        );
    }

    #[test]
    fn forgetting_foreign_reader_store_wakes_idle_publisher() {
        let domain = Domain::new();
        let source_store = 9601;
        let reader_store_a = 9602;
        let reader_store_b = 9603;
        let _source = domain.register_store(source_store);
        let _reader_a = domain.register_store(reader_store_a);
        let _reader_b = domain.register_store(reader_store_b);
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(source_store, publisher);
        let source = crate::TextureCache::new();

        let region_a = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 0.0),
            iced_core::Size::new(64.0, 64.0),
        ));
        let region_b = crate::node::DemandRegion::source_local(iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 8_000.0),
            iced_core::Size::new(64.0, 64.0),
        ));

        remember_reader(reader_store_a, &domain);
        remember_reader(reader_store_b, &domain);
        let _lease_a = domain.acquire_interest(
            source_store,
            &source,
            1,
            reader_store_a,
            Some(publisher),
            false,
            region_a,
        );
        let _lease_b = domain.acquire_interest(
            source_store,
            &source,
            2,
            reader_store_b,
            Some(publisher),
            false,
            region_b,
        );

        // Forgetting `reader_store_b` shrinks demanded regions from
        // `{region_a, region_b}` to `{region_a}` and must wake the publisher.
        let before_b = domain.finished();
        forget_reader(reader_store_b);
        assert_eq!(
            domain.finished(),
            before_b + 1,
            "forgetting a foreign reader store holding a disjoint region must wake the publisher"
        );

        // Forgetting the remaining foreign reader store `reader_store_a` drops
        // the interest completely and must also wake the publisher.
        let before_a = domain.finished();
        forget_reader(reader_store_a);
        assert_eq!(
            domain.finished(),
            before_a + 1,
            "forgetting the last foreign reader store must wake the publisher"
        );
    }

    #[test]
    fn device_aware_demands_distinguish_same_device_gpu_and_late_host_readers() {
        let domain = Domain::new();
        let dev_a = GpuDeviceId::next();
        let dev_b = GpuDeviceId::next();
        assert_ne!(dev_a, dev_b);

        let publisher_store = 9701;
        let same_dev_reader = 9702;
        let cross_dev_reader = 9703;
        let software_reader = 9704;
        let _pub_reg = domain.register_store_with_device(publisher_store, Some(dev_a));
        let publisher = Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim_with_device(publisher_store, Some(dev_a), publisher);
        let source = crate::TextureCache::new();
        let v1 = version(1, 1);

        // Same-device reader joins first: GPU share needed (under wgpu), zero host transfer.
        let _same_lease = domain.acquire_interest_for_device(
            publisher_store,
            &source,
            1,
            same_dev_reader,
            Some(dev_a),
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
        );
        let need = transfer_need(&domain, publisher_store, source.id(), v1);
        assert_eq!(need.gpu_share, cfg!(feature = "wgpu"));
        assert!(!need.host_bytes, "same-device reader needs no host bytes");

        // Late-joining software reader must wake the publisher and flip host_bytes on.
        let rev_before_soft = domain.finished();
        let soft_lease = domain.acquire_interest_for_device(
            publisher_store,
            &source,
            2,
            software_reader,
            None,
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
        );
        assert_eq!(
            domain.finished(),
            rev_before_soft + 1,
            "late-joining software reader must wake publisher when only same-device GPU readers existed"
        );
        let need = transfer_need(&domain, publisher_store, source.id(), v1);
        assert_eq!(need.gpu_share, cfg!(feature = "wgpu"));
        assert!(need.host_bytes, "software reader requires host bytes");

        // Cross-device reader also needs host bytes; dropping software reader keeps host_bytes on.
        let cross_lease = domain.acquire_interest_for_device(
            publisher_store,
            &source,
            3,
            cross_dev_reader,
            Some(dev_b),
            Some(publisher),
            false,
            crate::node::DemandRegion::Whole,
        );
        drop(soft_lease);
        let need = transfer_need(&domain, publisher_store, source.id(), v1);
        assert!(
            need.host_bytes,
            "cross-device GPU reader still requires host bytes"
        );

        // Dropping the last host reader clears host_bytes and wakes the domain.
        let rev_before_drop = domain.finished();
        drop(cross_lease);
        assert_eq!(domain.finished(), rev_before_drop + 1);
        let need = transfer_need(&domain, publisher_store, source.id(), v1);
        assert_eq!(need.gpu_share, cfg!(feature = "wgpu"));
        assert!(
            !need.host_bytes,
            "host transfer demand drops back to false once only same-device GPU reader remains"
        );
    }
}
