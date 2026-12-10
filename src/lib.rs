//! Neighbour search and pointcloud indexing, as a Python extension and a Rust library
//!
//! The Python module needs the `python` feature, which the wheel build turns on. Rust
//! users get the spatial indices without it, so without pyo3 or numpy:
//!
//! ```toml
//! oxvox = "1.2"
//! ```
//!
//! [`index::kdtree::KdTree`] and [`index::KnnCollector`] take f32 or f64 points.

pub mod index;

#[cfg(feature = "python")]
mod python;
