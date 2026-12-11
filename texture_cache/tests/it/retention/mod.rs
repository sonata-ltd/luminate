//! Retained rendering equals a fresh build: random mutation sequences
//! frame by frame (exact on the same backend), how far a change reaches, and
//! the frames a soft-edged motion asks for.
mod differential;
mod eviction;
mod footprint;
mod propagation;
mod refresh;
mod settling;
