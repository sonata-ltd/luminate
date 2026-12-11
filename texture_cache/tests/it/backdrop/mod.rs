//! Backdrop filters and glass: in 3D contexts and flattened, at rest,
//! frosted panes, the glass cache, reads across scenes and previous-frame
//! feedback.
mod cross_scene;
mod equivalence;
mod feedback_lifetime;
mod flattens;
mod frosted;
mod frosted_gpu;
mod glass_cache;
mod glass_order;
mod glass_reach;
mod glass_scale;
mod glass_tiles;
mod in_3d;
mod minified;
mod rest;
