//! Store-local immutable named F reuse. Capture roots and P/G never enter this cache.

use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::{Arc, Weak};

use iced_animate::transform::{Affine, Matrix3d};

use super::{StoredPart, StoredPicture};
use crate::glass_graph::{self, Tile};
use crate::runs::{GlassBackdrop, Run};

pub(crate) const ENTRY_LIMIT: usize = 8;
/// Native level-zero retention budget, not a rendering/allocation limit.
pub(crate) use crate::glass_graph::NAMED_F_BYTE_LIMIT as BYTE_LIMIT;

#[derive(Clone)]
pub(crate) struct Key {
    exact: Arc<[u8]>,
    owners: Vec<Weak<crate::snapshot_mip::Pixels>>,
    pub(crate) origin: (i32, i32),
    input: Tile,
}

impl Key {
    fn alive(&self) -> bool {
        self.owners.iter().all(|owner| owner.strong_count() > 0)
    }

    fn same(&self, other: &Self) -> bool {
        self.exact == other.exact
            && self.owners.len() == other.owners.len()
            && self
                .owners
                .iter()
                .zip(&other.owners)
                .all(|(a, b)| a.ptr_eq(b))
    }

    pub(crate) fn matches_input(&self, input: Tile) -> bool {
        self.input == input
    }
}

/// A retained cache value cannot hide an unavailable or malformed current
/// frozen source. The full evaluator owns the error on a failed validation.
pub(crate) fn available(
    run: &Run,
    pieces: &[usize],
    frozen: &crate::context_gpu::FrozenSources,
) -> bool {
    let Some(GlassBackdrop::Named(first)) = pieces
        .first()
        .and_then(|piece| run.elements[*piece].plane.glass.as_ref())
        .map(|glass| &glass.backdrop)
    else {
        return false;
    };
    pieces.iter().all(|piece| {
        let Some(glass) = run.elements[*piece].plane.glass.as_ref() else {
            return false;
        };
        let GlassBackdrop::Named(named) = &glass.backdrop else {
            return false;
        };
        let same_grid = match (first.window, named.window) {
            (None, None) => true,
            (Some(a), Some(b)) => a[2..] == b[2..],
            _ => false,
        };
        same_grid
            && first.source_scale == named.source_scale
            && first.to_target == named.to_target
            && first.filter == named.filter
            && first.filter_scale == named.filter_scale
            && first.lattice_shift == named.lattice_shift
            && frozen
                .views
                .get(&named.cache.id())
                .is_some_and(|(_, size)| *size == named.size)
            && named.snapshot_area.as_ref().is_none_or(|area| {
                frozen
                    .views
                    .get(&area.cache.id())
                    .is_some_and(|(_, size)| *size == area.size)
            })
    })
}

/// Computed before AREA preparation rewrites selected source handles/maps.
#[derive(Clone, Default)]
pub(crate) struct Keys(Vec<(crate::TextureCacheId, Key)>);

impl Keys {
    pub(crate) fn new(store: &crate::record::WgpuCacheStore, run: &Run, to_device: Affine) -> Self {
        let mut groups: Vec<(crate::TextureCacheId, Vec<usize>)> = Vec::new();
        for (index, element) in run.elements.iter().enumerate() {
            let Some(glass) = &element.plane.glass else {
                continue;
            };
            if let Some((_, pieces)) = groups.iter_mut().find(|(id, _)| *id == glass.identity) {
                pieces.push(index);
            } else {
                groups.push((glass.identity, vec![index]));
            }
        }
        Self(
            groups
                .into_iter()
                .filter_map(|(id, pieces)| key(store, run, &pieces, to_device).map(|key| (id, key)))
                .collect(),
        )
    }

    pub(crate) fn get(&self, identity: crate::TextureCacheId) -> Option<&Key> {
        self.0
            .iter()
            .find(|(id, _)| *id == identity)
            .map(|(_, key)| key)
    }
}

fn relative(tile: Tile, origin: (i32, i32)) -> Option<Tile> {
    Some(Tile::new(
        tile.x0.checked_sub(origin.0)?,
        tile.y0.checked_sub(origin.1)?,
        tile.x1.checked_sub(origin.0)?,
        tile.y1.checked_sub(origin.1)?,
    ))
}

fn shifted(tile: Tile, delta: (i32, i32)) -> Option<Tile> {
    Some(Tile::new(
        tile.x0.checked_add(delta.0)?,
        tile.y0.checked_add(delta.1)?,
        tile.x1.checked_add(delta.0)?,
        tile.y1.checked_add(delta.1)?,
    ))
}

/// Keep the cover construction's inverse-outer-map, integer endpoints and
/// pixel-centre additions exact in f32. Unproved large-coordinate/projective
/// cases retain the ordinary complete evaluator, with no rendering fallback.
fn bounded(value: i64) -> bool {
    value.unsigned_abs() <= 1 << 20
}

#[allow(
    clippy::too_many_lines,
    reason = "keep the exact reuse proof and its recorded operands together"
)]
fn key(
    store: &crate::record::WgpuCacheStore,
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
) -> Option<Key> {
    let [scale_x, shear_y, shear_x, scale_y, shift_x, shift_y] = to_device.to_array();
    if [scale_x, shear_y, shear_x, scale_y] != [1., 0., 0., 1.]
        || ![shift_x, shift_y]
            .iter()
            .all(|v| v.is_finite() && v.fract() == 0. && v.abs() <= (1 << 20) as f32)
    {
        return None;
    }
    let payload = run.elements[*pieces.first()?].plane.glass.as_ref()?;
    let GlassBackdrop::Named(first) = &payload.backdrop else {
        return None;
    };
    let resolved = crate::effect::FrostPlan::resolve(&payload.frost, first.filter_scale)?;
    let reach = i32::try_from(resolved.reach()).ok()?;
    let regions = glass_graph::reader_piece_regions(run, pieces, to_device, reach).ok()?;
    let input = regions.iter().map(|(_, tile)| *tile).reduce(Tile::union)?;
    // All pieces received the same reach, so unpadding the union restores
    // the exact union of the original Reader footprints.
    let pane = input.grown(-reach).ok()?;
    let origin = (pane.x0, pane.y0);
    let mut exact = glass_graph::ExactHasher::default();
    // A changed diagnostic partition/allocation regime must execute its own
    // storage path, rather than silently reuse windows from an earlier cap.
    crate::effect::gpu::side_limit(&store.gpu().device).hash(&mut exact);
    crate::diagnostics::settings().glass_tiles.hash(&mut exact);
    let mut owners = Vec::new();
    let mut families = Vec::new();
    relative(pane, origin)?.hash(&mut exact);
    relative(input, origin)?.hash(&mut exact);
    crate::effect::hash_frost(&payload.frost, &mut exact);
    payload.mirror.hash(&mut exact);
    regions.len().hash(&mut exact);
    for (piece, grown) in regions {
        if ![grown.x0, grown.y0, grown.x1, grown.y1]
            .iter()
            .all(|v| bounded(i64::from(*v)))
        {
            return None;
        }
        let glass = run.elements[piece].plane.glass.as_ref()?;
        let GlassBackdrop::Named(named) = &glass.backdrop else {
            return None;
        };
        let sampling = named.snapshot.as_ref()?;
        // Existing prepared reads and clip/near-plane coverage require their
        // own equivalence proof. They continue through the full evaluator.
        if named.sample_read.is_some()
            || named.snapshot_area.is_some()
            || named.source_clip.is_some()
            || named.destination_clip.is_some()
            || glass.reader.clip.is_some()
            || glass.reader.piece.is_some()
        {
            return None;
        }
        let source = glass_graph::named_source_plane(named).ok()?;
        let source_map = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(source.transform));
        let reader_map = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(glass.reader.transform));
        if !source_map.is_affine() || !reader_map.is_affine() {
            return None;
        }
        let read = crate::sampling::WindowRead::new(&source, to_device, named.size)?;
        let dimensions = super::size(grown).ok()?;
        if crate::snapshot_mip::uniformly_minified(read.read, (grown.x0, grown.y0), dimensions)
            != Some(false)
        {
            return None;
        }
        let logical = sampling.pixels.level_size(0);
        let operands = read
            .read
            .area_input((i64::from(origin.0), i64::from(origin.1)), logical)?;
        let anchors = [
            i64::from(origin.0).checked_sub(operands.pixel[0])?,
            i64::from(origin.1).checked_sub(operands.pixel[1])?,
        ];
        if !anchors.iter().chain(&operands.source).all(|v| bounded(*v)) {
            return None;
        }
        // Keep both exact canonical AREA operands and the actual Point copy
        // flag. Translation changes only integer pixel-minus-device-anchor.
        operands.h.map(f32::to_bits).hash(&mut exact);
        operands.pixel.hash(&mut exact);
        operands.source.hash(&mut exact);
        operands.near.to_bits().hash(&mut exact);
        operands.logical.hash(&mut exact);
        read.read.uniform()[2][3].to_bits().hash(&mut exact);
        [read.grid.0.to_bits(), read.grid.1.to_bits()].hash(&mut exact);
        read.offset.hash(&mut exact);
        read.domain.hash(&mut exact);
        read.owned.map(f32::to_bits).hash(&mut exact);
        named.source.hash(&mut exact);
        named.space.hash(&mut exact);
        named.cache.id().hash(&mut exact);
        named.epoch.hash(&mut exact);
        named.size.width.hash(&mut exact);
        named.size.height.hash(&mut exact);
        named.source_scale.to_bits().hash(&mut exact);
        named.filter_scale.to_bits().hash(&mut exact);
        glass_graph::hash_quality(named.filter, &mut exact);
        named.window.map(|w| w.map(f32::to_bits)).hash(&mut exact);
        glass_graph::hash_owned(named.sample_owned, &mut exact);
        glass_graph::hash_sample_family(named.sample_family, &mut families, &mut exact);
        sampling
            .source_clip
            .map(|clip| clip.map(f32::to_bits))
            .hash(&mut exact);
        sampling.filtered.hash(&mut exact);
        sampling.pixels.content_version.hash(&mut exact);
        owners.push(Arc::downgrade(&sampling.pixels));
        relative(grown, origin)?.hash(&mut exact);
        let anchor = (
            i64::from(input.x0).checked_add(named.lattice_shift.0)?,
            i64::from(input.y0).checked_add(named.lattice_shift.1)?,
        );
        // Matrix-only domains translate together with no spatial sampling.
        // Check the far endpoints too: a saturated translated domain would
        // not obey that equivalence. Blur/Shadow retain their exact anchor.
        i64::from(input.x1).checked_add(named.lattice_shift.0)?;
        i64::from(input.y1).checked_add(named.lattice_shift.1)?;
        (!resolved.position_independent())
            .then_some(anchor)
            .hash(&mut exact);
        crate::effect::hash_frost(&glass.frost, &mut exact);
        glass.mirror.hash(&mut exact);
        // Coverage geometry remains part of the descriptor, even though B
        // currently uses its complete grown rectangular support. Ordering
        // support, blocks and nested scopes do not affect a named source.
        let mut reader = (*glass.reader).clone();
        reader.transform = Matrix3d::IDENTITY;
        reader.support = None;
        reader.nested_order.clear();
        reader.block = 0;
        glass_graph::hash_plane_geometry(&reader, &mut exact);
        let normalized = crate::read::Map64::translate(-f64::from(origin.0), -f64::from(origin.1))
            .then_after(reader_map);
        normalized.0.map(f64::to_bits).hash(&mut exact);
    }
    Some(Key {
        exact: exact.exact.into(),
        owners,
        origin,
        input,
    })
}

struct Entry {
    key: Key,
    picture: StoredPicture,
    bytes: u64,
    idle: u32,
}

#[derive(Default)]
pub(crate) struct Cache {
    entries: VecDeque<Entry>,
    bytes: u64,
}

impl Cache {
    pub(crate) fn frame_boundary(&mut self) {
        for entry in &mut self.entries {
            entry.idle = entry.idle.saturating_add(1);
        }
        self.prune();
    }

    fn prune(&mut self) {
        self.entries
            .retain(|entry| entry.key.alive() && entry.idle <= crate::effect::DERIVED_IDLE_FRAMES);
        self.bytes = self.entries.iter().map(|entry| entry.bytes).sum();
    }

    pub(crate) fn get(&mut self, key: &Key) -> Option<StoredPicture> {
        self.prune();
        let at = self.entries.iter().position(|entry| entry.key.same(key))?;
        let delta = (
            key.origin.0.checked_sub(self.entries[at].key.origin.0)?,
            key.origin.1.checked_sub(self.entries[at].key.origin.1)?,
        );
        let mut entry = self.entries.remove(at)?;
        let result = rebase(&entry.picture, delta);
        entry.idle = 0;
        self.entries.push_back(entry);
        result
    }

    pub(crate) fn insert(&mut self, key: Key, picture: StoredPicture) {
        self.prune();
        let Some(bytes) = picture.parts.iter().try_fold(0_u64, |bytes, part| {
            let size = super::size(part.storage).ok()?;
            bytes.checked_add(
                u64::from(size.width)
                    .checked_mul(u64::from(size.height))?
                    .checked_mul(4)?,
            )
        }) else {
            return;
        };
        if bytes > BYTE_LIMIT || !key.alive() {
            return;
        }
        while self.entries.len() >= ENTRY_LIMIT || self.bytes + bytes > BYTE_LIMIT {
            let Some(old) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= old.bytes;
        }
        self.bytes += bytes;
        self.entries.push_back(Entry {
            key,
            picture,
            bytes,
            idle: 0,
        });
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Metadata-only translation: native views/cache tokens and the complete
/// local Sampling owner survive unchanged. No filtering or rounding occurs.
fn rebase(picture: &StoredPicture, delta: (i32, i32)) -> Option<StoredPicture> {
    let parts = picture
        .parts
        .iter()
        .map(|part| {
            Some(StoredPart {
                cache: part.cache.clone(),
                view: part.view.clone(),
                storage: shifted(part.storage, delta)?,
                owned: shifted(part.owned, delta)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(StoredPicture {
        parts: parts.into(),
        region: shifted(picture.region, delta)?,
        sampling: picture.sampling.clone(),
    })
}
