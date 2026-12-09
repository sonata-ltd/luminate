//! The retained scene: layers composited apart from their parent, the
//! software backend end to end, display lists, when a cache records, culled
//! discovery, and the retained scene against what must and must not show.
mod culled_discovery;
mod culling;
mod custom_renderer;
mod layers;
mod members;
mod pager_handoff;
mod records;
mod retained_scene;
mod software_backend;
