//! # lau-sheaf-spectrum
//!
//! Spectral sheaf theory: the intersection of sheaf cohomology and spectral graph theory.
//!
//! ## Core Concepts
//!
//! - **Sheaf Laplacian**: L = D^T D where D is the coboundary operator
//! - **Hodge Decomposition**: H⁰(𝓕) ≅ ker(L), exact/coexact splitting
//! - **Spectral Gaps**: Relation to synchronization on graphs
//! - **Sheaf Diffusion**: Heat equation dx/dt = -Lx converges to harmonic sections
//! - **Connection Laplacian**: For vector bundles over graphs
//! - **Sheaf Neural Networks**: Diffusion-based graph learning
//! - **Persistent Sheaf Cohomology**: Filtration → barcode

pub mod connection;
pub mod diffusion;
mod error;
pub mod graph;
pub mod hodge;
pub mod laplacian;
pub mod neural;
pub mod persistent;
pub mod sheaf;
pub mod synchronization;

pub use connection::*;
pub use diffusion::*;
pub use error::{SheafError, MAX_DIM, MAX_VERTICES};
pub use graph::*;
pub use hodge::*;
pub use laplacian::*;
pub use neural::*;
pub use persistent::*;
pub use sheaf::*;
pub use synchronization::*;

pub mod prelude {
    pub use crate::connection::ConnectionLaplacian;
    pub use crate::diffusion::SheafDiffusion;
    pub use crate::graph::Graph;
    pub use crate::hodge::HodgeDecomposition;
    pub use crate::laplacian::SheafLaplacian;
    pub use crate::neural::SheafNNLayer;
    pub use crate::persistent::PersistentSheaf;
    pub use crate::sheaf::{Sheaf, VectorSheaf};
    pub use crate::synchronization::synchronization_gap;
}
