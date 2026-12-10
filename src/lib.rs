//! Neighbour search and pointcloud indexing, as a Python extension and a Rust library
//!
//! The Python module needs the `python` feature, which the wheel build turns on. Rust
//! users get the spatial indices without it, so without pyo3 or numpy:
//!
//! ```toml
//! oxvox = "1.2"
//! ```
//!
//! [`index::kdtree::KdTree`] and [`index::KnnCollector`] take f32 or f64 points:
//!
//! ```
//! use oxvox::index::kdtree::KdTree;
//! use oxvox::index::{KnnCollector, NeighbourIndex};
//!
//! let points: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
//! let tree = KdTree::from_points(&points);
//! let mut nearest = KnnCollector::new(2, f64::INFINITY, 0.0);
//! tree.search(&[0.1, 0.0, 0.0], &mut nearest, &mut ());
//! // (squared distance, stored position), nearest first; map positions back to `points`
//! let found: Vec<u32> = nearest
//!     .sorted()
//!     .iter()
//!     .map(|&(_, stored)| tree.original_indices()[stored as usize])
//!     .collect();
//! assert_eq!(found, [0, 1]);
//! ```

pub mod index;

#[cfg(feature = "python")]
mod python;
