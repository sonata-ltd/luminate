//! Store-local immutable named F reuse. Capture roots and P/G never enter this cache.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

use iced_animate::transform::{Affine, Matrix3d};

use super::{StoredPart, StoredPicture};
use crate::glass_graph::{self, Tile};
use crate::glass_graph::{GlassBackdrop, Run};

pub(crate) const ENTRY_LIMIT: usize = 8;
/// Native level-zero retention budget, not a rendering/allocation limit.
pub(crate) use crate::glass_graph::NAMED_F_BYTE_LIMIT as BYTE_LIMIT;

#[derive(Clone)]
pub(crate) struct Key {
    digest: u64,
    exact: Arc<[u8]>,
    owners: Vec<Weak<crate::snapshot::Pixels>>,
    pub(crate) origin: (i32, i32),
    input: Tile,
}

impl Key {
    fn alive(&self) -> bool {
        self.owners.iter().all(|owner| owner.strong_count() > 0)
    }

    fn same(&self, other: &Self) -> bool {
        self.digest == other.digest
            && self.exact == other.exact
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
    key_with_limits(
        crate::effect::gpu::side_limit(&store.gpu().device),
        crate::diagnostics::settings().glass_tiles,
        run,
        pieces,
        to_device,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "keep the exact reuse proof and its recorded operands together"
)]
fn key_with_limits(
    side_limit: i64,
    glass_tiles: Option<u32>,
    run: &Run,
    pieces: &[usize],
    to_device: Affine,
) -> Option<Key> {
    let [scale_x, shear_y, shear_x, scale_y, shift_x, shift_y] = to_device.to_array();
    let uniform_scale = scale_x.is_finite()
        && scale_x > 0.0
        && scale_x == scale_y
        && shear_x == 0.0
        && shear_y == 0.0;
    let integer_shift = [shift_x, shift_y]
        .iter()
        .all(|v| v.is_finite() && v.fract() == 0. && v.abs() <= (1 << 20) as f32);
    if !uniform_scale || !integer_shift {
        return None;
    }
    let payload = run.elements[*pieces.first()?].plane.glass.as_ref()?;
    let GlassBackdrop::Named(first) = &payload.backdrop else {
        return None;
    };
    let resolved = crate::effect::FrostPlan::resolve(&payload.frost, first.filter_scale)?;
    let regions =
        glass_graph::reader_piece_regions(run, pieces, to_device, Some(&resolved)).ok()?;
    let input = regions.iter().map(|(_, tile)| *tile).reduce(Tile::union)?;
    let pane = glass_graph::reader_region(run, pieces, to_device).ok()?;
    let origin = (pane.x0, pane.y0);
    let mut exact = glass_graph::ExactHasher::default();
    // A changed diagnostic partition/allocation regime or HiDPI display scale
    // must execute its own storage path rather than reuse an earlier regime.
    side_limit.hash(&mut exact);
    glass_tiles.hash(&mut exact);
    scale_x.to_bits().hash(&mut exact);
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
        let logical = sampling.pixels.level_size(0);
        if crate::snapshot::mip_level_for_read(
            &read.read,
            (grown.x0 as f32 + 0.5, grown.y0 as f32 + 0.5),
            logical,
        ) != 0
        {
            return None;
        }
        let (h_bits, rel_anchor, src_anchor, limit_bits, is_copy) =
            read.read.translation_invariant_key(origin)?;
        if !rel_anchor
            .iter()
            .chain(&[src_anchor.0, src_anchor.1])
            .all(|v| bounded(*v))
        {
            return None;
        }
        h_bits.hash(&mut exact);
        rel_anchor.hash(&mut exact);
        src_anchor.hash(&mut exact);
        limit_bits.hash(&mut exact);
        is_copy.hash(&mut exact);
        [logical.width, logical.height].hash(&mut exact);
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
    let digest = exact.finish();
    Some(Key {
        digest,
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
        // Deduplicate identical keys so repeated inserts replace in place
        // instead of holding duplicate entries against ENTRY_LIMIT/BYTE_LIMIT.
        if let Some(at) = self.entries.iter().position(|entry| entry.key.same(&key))
            && let Some(existing) = self.entries.remove(at)
        {
            self.bytes = self.bytes.saturating_sub(existing.bytes);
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

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::filter::{Filter, FilterList};
    use iced_core::{Point, Rectangle, Size};

    fn fixture_run(scale_factor: f32) -> (Run, crate::snapshot::Sampling) {
        let root = crate::TextureCache::new();
        let source = crate::TextureCache::new();
        let identity = crate::TextureCache::new();
        let tex_size = Size::new(
            (32.0 * scale_factor).round() as u32,
            (32.0 * scale_factor).round() as u32,
        );
        let sampling =
            crate::snapshot::Sampling::filtered(tex_size, vec![(source.clone(), (0, 0), tex_size)])
                .expect("sampling");
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(32.0, 32.0));
        let mut plane =
            crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
        plane.op = crate::glass_graph::RunOp::Replace { opacity: 1.0 };
        plane.glass = Some(crate::glass_graph::GlassPlane {
            identity: identity.id(),
            root: root.id(),
            authored_scope: None,
            backdrop: GlassBackdrop::Named(crate::node::NamedGlassSource {
                source: source.id(),
                cache: source.clone(),
                size: tex_size,
                source_scale: scale_factor,
                space: crate::node::NamedSourceSpace::Scope,
                to_target: Matrix3d::with_scale(32.0, 32.0, 1.0),
                filter: crate::FilterQuality::Bilinear,
                filter_scale: scale_factor,
                lattice_shift: (0, 0),
                window: None,
                sample_family: 0,
                sample_owned: None,
                sample_read: None,
                snapshot: Some(sampling.clone()),
                source_clip: None,
                destination_clip: None,
                epoch: 1,
                placement_epoch: 1,
            }),
            reader: Box::new(plane.clone()),
            source,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 0.0,
                corners: iced_core::border::Radius::default(),
                filter: FilterList::new([Filter::Invert(1.0)]),
            },
            mirror: false,
            filtered: None,
        });
        (
            Run {
                root,
                elements: vec![crate::glass_graph::RunElement { plane, block: 0 }],
                clip: bounds,
            },
            sampling,
        )
    }

    #[test]
    fn named_cache_key_supports_hidpi_uniform_scales_and_rejects_nonuniform() {
        let mut keys = Vec::new();
        for scale in [1.0_f32, 1.25, 1.5, 2.0] {
            let (run, _sampling) = fixture_run(scale);
            let to_device = Affine::with_scale(scale, scale);
            let k = key_with_limits(8192, None, &run, &[0], to_device);
            assert!(
                k.is_some(),
                "named_cache::key must succeed at HiDPI scale {scale}"
            );
            keys.push((scale, k.unwrap()));
        }
        // Distinct scales must produce distinct keys.
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert!(
                    !keys[i].1.same(&keys[j].1),
                    "scales {} and {} must not share a key",
                    keys[i].0,
                    keys[j].0
                );
            }
        }
        // Non-uniform scale and shear must still be rejected.
        let (run, _sampling) = fixture_run(1.0);
        assert!(key_with_limits(8192, None, &run, &[0], Affine::with_scale(1.5, 2.0)).is_none());
        assert!(key_with_limits(8192, None, &run, &[0], Affine::with_scale(-1.0, -1.0)).is_none());
    }

    #[test]
    fn named_cache_insert_deduplicates_identical_keys() {
        let (run, sampling) = fixture_run(2.0);
        let to_device = Affine::with_scale(2.0, 2.0);
        let k1 = key_with_limits(8192, None, &run, &[0], to_device).expect("2x key");
        let k2 = key_with_limits(8192, None, &run, &[0], to_device).expect("2x key");
        assert!(k1.same(&k2));

        // Use an empty-parts StoredPicture so we don't need a GPU device to
        // verify Cache::insert deduplication semantics.
        let picture = StoredPicture {
            parts: Arc::from([]),
            region: Tile::new(0, 0, 64, 64),
            sampling,
        };
        let mut cache = Cache::default();
        cache.insert(k1, picture.clone());
        assert_eq!(cache.len(), 1);
        cache.insert(k2, picture);
        assert_eq!(
            cache.len(),
            1,
            "inserting an identical key must deduplicate"
        );
    }
}
