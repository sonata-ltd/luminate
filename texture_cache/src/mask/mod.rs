//! Single-channel alpha masks for CSS `clip-path` and `mask` layers.
//!
//! Combines [`iced_animate::compositing::clip_path`] rasterisation with
//! [`iced_animate::compositing::mask`] layer evaluation and premultiplied-sRGB
//! image decoding into a single `u8` alpha mask (`R8Unorm` on `wgpu`,
//! `Arc<Vec<u8>>` on `tiny-skia`) fused into the filter/mask pipeline.

mod eval;
mod image_cache;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use iced_core::{Rectangle, Size};

pub(crate) use eval::rasterise_combined_mask;
pub(crate) use image_cache::{DecodedMaskImage, MaskImageCache};

static NEXT_MASK_ID: AtomicU64 = AtomicU64::new(1);

/// Unique identity of an uploaded single-channel alpha mask; shared by all
/// clones of a [`MaskHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MaskId(u64);

/// Lightweight cloneable handle to an uploaded alpha mask, with an `Arc<()>`
/// liveness token matching [`TextureCache`](crate::TextureCache).
///
/// When the last handle drops, the store prunes its GPU texture or CPU buffer
/// at the next `begin_frame()`.
#[derive(Debug, Clone)]
pub(crate) struct MaskHandle {
    id: MaskId,
    liveness: Arc<()>,
}

impl MaskHandle {
    /// Allocates a fresh mask handle with a unique [`MaskId`].
    #[must_use]
    pub(crate) fn new() -> Self {
        let id = NEXT_MASK_ID
            .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            })
            .unwrap_or_else(|_| panic!("alpha mask identity space exhausted"));
        Self {
            id: MaskId(id),
            liveness: Arc::new(()),
        }
    }

    /// The stable identity shared by every clone of this handle.
    #[must_use]
    pub(crate) const fn id(&self) -> MaskId {
        self.id
    }

    /// Weak liveness token tracked by backend stores for frame-boundary pruning.
    #[must_use]
    pub(crate) fn liveness(&self) -> Weak<()> {
        Arc::downgrade(&self.liveness)
    }
}

impl Default for MaskHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for MaskHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for MaskHandle {}

impl std::hash::Hash for MaskHandle {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

/// An uploaded single-channel alpha mask aligned 1:1 with a
/// [`FilterJob`](crate::effect::FilterJob)'s target rectangle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AlphaMaskJob {
    /// Uploaded mask texture/buffer handle.
    pub(crate) handle: MaskHandle,
    /// Size of the job's output region covered by this mask, in texels.
    pub(crate) size: Size<u32>,
    /// Sub-window origin `[x, y]` inside `handle`'s mask texture (`[0, 0]` for
    /// a whole mask; shifted when [`FilterJob::output_window`] slices a job).
    pub(crate) origin: [i32; 2],
    /// Semantic content stamp of the mask's texels (changes whenever
    /// `clip_path`, `mask`, `content_bounds`, `target_rect`, or `scale`
    /// changes, even when `handle` is reused in place).
    pub(crate) stamp: u64,
}

impl AlphaMaskJob {
    /// Creates an [`AlphaMaskJob`] covering the full uploaded mask at origin
    /// `[0, 0]`.
    #[must_use]
    pub(crate) fn new(handle: MaskHandle, size: Size<u32>, stamp: u64) -> Self {
        Self {
            handle,
            size,
            origin: [0, 0],
            stamp,
        }
    }

    /// Restricts this job to a sub-window offset by `(dx, dy)` texels from the
    /// parent job's origin.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub(crate) fn sub_window(&self, dx: i64, dy: i64, size: Size<u32>) -> Option<Self> {
        let ox = i64::from(self.origin[0]).checked_add(dx)?;
        let oy = i64::from(self.origin[1]).checked_add(dy)?;
        Some(Self {
            handle: self.handle.clone(),
            size,
            origin: [i32::try_from(ox).ok()?, i32::try_from(oy).ok()?],
            stamp: self.stamp,
        })
    }
}

/// One bounded, mutually-disjoint tile of the `Reader`-role alpha mask for
/// `GroupMode::MaskedFilteredGroup` (`op == 6`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReaderMaskPart {
    /// Uploaded single-channel `R8Unorm` alpha mask texture for this tile.
    pub(crate) mask: AlphaMaskJob,
    /// Logical rectangle covered by `mask`'s stored texels (including any
    /// 1-texel reconstruction gutter) in layer-local coordinates.
    pub(crate) bounds: Rectangle,
    /// Texel rectangle covered by `mask`'s stored texels (including any
    /// 1-texel gutter) in the layer's mask texel lattice.
    pub(crate) storage: crate::effect::TexelRect,
    /// Mutually-disjoint owned texel rectangle within the full reader mask
    /// lattice (`None` when a single tile covers the entire reader footprint).
    pub(crate) owned: Option<crate::effect::TexelRect>,
    /// Internal partition edges `[top, right, bottom, left]` between sibling
    /// mask tiles.
    pub(crate) split_edges: [bool; 4],
}
