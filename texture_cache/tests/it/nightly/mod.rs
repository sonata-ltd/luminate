//! Measurements, run in the nightly tier only (`--run-ignored all`,
//! filter `test(/(^|::)nightly::/)`, in release): they print timings and assert
//! nothing a pull request depends on.
mod gradient_timing;
mod perf;
