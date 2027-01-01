//! Persistent sheaf cohomology: filtration → barcode of H⁰ and H⁰.
//!
//! We compute persistent cohomology by progressively adding edges (by weight)
//! and tracking how H⁰ (connected components in the sheaf sense) changes.

use serde::{Deserialize, Serialize};

use crate::error::{require, SheafError};
use crate::graph::Graph;
use crate::laplacian::SheafLaplacian;
use crate::sheaf::Sheaf;

/// A bar in the persistence barcode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bar {
    pub birth: f64,
    pub death: Option<f64>, // None = infinite bar
    pub dim: usize,         // 0 for H⁰, 1 for H¹
}

/// Barcode: collection of persistence bars.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Barcode {
    pub bars: Vec<Bar>,
}

impl Default for Barcode {
    fn default() -> Self {
        Self::new()
    }
}

impl Barcode {
    pub fn new() -> Self {
        Barcode { bars: Vec::new() }
    }

    /// Number of bars.
    pub fn len(&self) -> usize {
        self.bars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bars.is_empty()
    }

    /// Betti numbers at a given filtration value.
    pub fn betti_at(&self, t: f64) -> (usize, usize) {
        let b0 = self
            .bars
            .iter()
            .filter(|b| b.dim == 0 && b.birth <= t && b.death.is_none_or(|d| d > t))
            .count();
        let b1 = self
            .bars
            .iter()
            .filter(|b| b.dim == 1 && b.birth <= t && b.death.is_none_or(|d| d > t))
            .count();
        (b0, b1)
    }
}

/// Persistent sheaf cohomology computation.
pub struct PersistentSheaf {
    /// The full graph.
    pub graph: Graph,
    /// The sheaf.
    pub sheaf: Sheaf,
}

impl PersistentSheaf {
    /// Create a new persistent sheaf computation.
    pub fn new(graph: Graph, sheaf: Sheaf) -> Self {
        PersistentSheaf { graph, sheaf }
    }

    /// H0 bars of the filtration that adds edges by weight. Vertices are
    /// there from t = 0, so weights must be finite and not negative.
    pub fn compute_persistent_h0(&self) -> Result<Barcode, SheafError> {
        Ok(self.filtration()?.0)
    }

    /// The same as `compute_persistent_h0`.
    pub fn compute_persistent_h0_exact(&self) -> Result<Barcode, SheafError> {
        self.compute_persistent_h0()
    }

    /// H1 bars of the same filtration. A graph has no 2-cells, so none dies.
    pub fn compute_h1_bars(&self) -> Result<Barcode, SheafError> {
        Ok(self.filtration()?.1)
    }

    fn filtration(&self) -> Result<(Barcode, Barcode), SheafError> {
        self.sheaf.check(&self.graph)?;
        let m = self.graph.num_edges();
        let total = self.sheaf.total_vertex_dim();
        require(
            (m as u128) * (total as u128).pow(3) <= 10_000_000_000,
            "the filtration is too large",
        )?;
        let weight = |e: usize| {
            self.graph
                .weight(self.graph.edges[e].0, self.graph.edges[e].1)
        };
        require(
            (0..m).all(|e| weight(e).is_finite() && weight(e) >= 0.0),
            "weights must be finite and not negative",
        )?;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| weight(a).total_cmp(&weight(b)));

        let born = |t: f64, dim| Bar {
            birth: t,
            death: None,
            dim,
        };
        let mut h0 = Barcode {
            bars: vec![born(0.0, 0); total],
        };
        let mut h1 = Barcode::new();
        let mut kernel = total;
        let mut subgraph = Graph::new(self.graph.n)?;
        let mut sub = Sheaf {
            vertex_dims: self.sheaf.vertex_dims.clone(),
            edge_dims: Vec::new(),
            restriction_maps: Vec::new(),
        };

        for &e in &order {
            let (u, v) = self.graph.edges[e];
            let w = weight(e);
            subgraph.add_weighted_edge(u, v, w)?;
            sub.edge_dims.push(self.sheaf.edge_dims[e]);
            sub.restriction_maps
                .push(self.sheaf.restriction_maps[e].clone());
            let next = SheafLaplacian::build(&sub, &subgraph)?
                .kernel_dim()
                .min(kernel);
            let killed = kernel - next;
            for bar in h0
                .bars
                .iter_mut()
                .filter(|b| b.death.is_none())
                .take(killed)
            {
                bar.death = Some(w);
            }
            // Equations of the new edge that removed nothing are new cycles.
            for _ in killed..self.sheaf.edge_dims[e] {
                h1.bars.push(born(w, 1));
            }
            kernel = next;
        }
        Ok((h0, h1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_persistent_h0_empty_graph() {
        let g = Graph::new(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // 3 disconnected vertices: 3 bars, all infinite
        assert_eq!(barcode.len(), 3);
        for bar in &barcode.bars {
            assert!(bar.death.is_none());
        }
    }

    #[test]
    fn test_persistent_h0_connected() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // Path(3) connected: 3 bars born, 2 die → 1 infinite
        assert_eq!(barcode.len(), 3);
        let infinite = barcode.bars.iter().filter(|b| b.death.is_none()).count();
        assert_eq!(infinite, 1);
    }

    #[test]
    fn test_persistent_h0_complete() {
        let g = Graph::complete(4).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // 4 vertices, 6 edges: 4 bars, 3 die → 1 infinite
        assert_eq!(barcode.len(), 4);
        let infinite = barcode.bars.iter().filter(|b| b.death.is_none()).count();
        assert_eq!(infinite, 1);
    }

    #[test]
    fn test_betti_at_start() {
        let g = Graph::complete(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // At t=0: 3 components
        let (b0, _) = barcode.betti_at(0.0);
        assert_eq!(b0, 3);
    }

    #[test]
    fn test_betti_at_infinity() {
        let g = Graph::complete(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // At t=∞: 1 component
        let (b0, _) = barcode.betti_at(100.0);
        assert_eq!(b0, 1);
    }

    #[test]
    fn test_persistent_h0_dim2() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 2).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        // 3 vertices × 2 = 6 bars, 2 edges × 2 = 4 die → 2 infinite
        assert_eq!(barcode.len(), 6);
        let infinite = barcode.bars.iter().filter(|b| b.death.is_none()).count();
        assert_eq!(infinite, 2);
    }

    #[test]
    fn test_barcode_serialization() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0().unwrap();
        let json = serde_json::to_string(&barcode).unwrap();
        let deserialized: Barcode = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.len(), barcode.len());
    }

    #[test]
    fn test_exact_persistent_h0() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let ps = PersistentSheaf::new(g, s);
        let barcode = ps.compute_persistent_h0_exact().unwrap();
        assert_eq!(barcode.len(), 3);
        let infinite = barcode.bars.iter().filter(|b| b.death.is_none()).count();
        assert_eq!(infinite, 1);
    }
}
