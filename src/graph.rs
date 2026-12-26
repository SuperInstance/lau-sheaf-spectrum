//! Simple undirected graph representation.

use crate::error::{require, SheafError, MAX_VERTICES};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// Undirected graph with optional edge weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Graph {
    /// Number of vertices.
    pub n: usize,
    /// Adjacency: vertex → set of neighbors.
    pub adj: Vec<BTreeSet<usize>>,
    /// Edge list: (u, v) with u < v.
    pub edges: Vec<(usize, usize)>,
    /// Edge weights (optional). Maps (u,v) → weight, defaults to 1.0.
    #[serde(with = "triples")]
    pub weights: HashMap<(usize, usize), f64>,
}

/// JSON keys must be strings, so weights are saved as (u, v, w) triples.
mod triples {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::collections::HashMap;

    pub fn serialize<S: Serializer>(
        m: &HashMap<(usize, usize), f64>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let mut t: Vec<_> = m.iter().map(|(&(u, v), &w)| (u, v, w)).collect();
        t.sort_by_key(|a| (a.0, a.1));
        s.collect_seq(t)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<HashMap<(usize, usize), f64>, D::Error> {
        let t = Vec::<(usize, usize, f64)>::deserialize(d)?;
        Ok(t.into_iter().map(|(u, v, w)| ((u, v), w)).collect())
    }
}

impl Graph {
    /// Create an empty graph with `n` vertices.
    pub fn new(n: usize) -> Result<Self, SheafError> {
        require(n <= MAX_VERTICES, "too many vertices")?;
        Ok(Graph {
            n,
            adj: vec![BTreeSet::new(); n],
            edges: Vec::new(),
            weights: HashMap::new(),
        })
    }

    /// Add an undirected edge (u, v).
    /// Adds an edge of weight 1. Adding it again changes nothing.
    pub fn add_edge(&mut self, u: usize, v: usize) -> Result<(), SheafError> {
        self.check_edge(u, v)?;
        if !self.adj[u].contains(&v) {
            self.insert(u, v, 1.0);
        }
        Ok(())
    }

    fn check_edge(&self, u: usize, v: usize) -> Result<(), SheafError> {
        require(
            u < self.n && v < self.n && u != v && self.adj.len() == self.n,
            "an edge needs two different vertices of the graph",
        )
    }

    fn insert(&mut self, u: usize, v: usize, w: f64) {
        self.adj[u].insert(v);
        self.adj[v].insert(u);
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        self.edges.push((a, b));
        self.weights.insert((a, b), w);
    }

    /// Add a weighted undirected edge.
    pub fn add_weighted_edge(&mut self, u: usize, v: usize, w: f64) -> Result<(), SheafError> {
        self.check_edge(u, v)?;
        require(w.is_finite(), "the weight must be finite")?;
        if self.adj[u].contains(&v) {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            self.weights.insert((a, b), w);
        } else {
            self.insert(u, v, w);
        }
        Ok(())
    }

    /// Number of edges.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Degree of vertex v.
    pub fn degree(&self, v: usize) -> usize {
        self.adj.get(v).map_or(0, BTreeSet::len)
    }

    /// Get edge weight (1.0 if unweighted).
    pub fn weight(&self, u: usize, v: usize) -> f64 {
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        *self.weights.get(&(a, b)).unwrap_or(&1.0)
    }

    /// Oriented edge endpoints. Returns (tail, head) for edge index `ei`.
    /// Convention: edge i → (edges[i].0, edges[i].1).
    pub fn edge_endpoints(&self, ei: usize) -> Option<(usize, usize)> {
        self.edges.get(ei).copied()
    }

    /// Build a complete graph on n vertices.
    pub fn complete(n: usize) -> Result<Self, SheafError> {
        require(n <= 1024, "a complete graph is limited to 1024 vertices")?;
        let mut g = Self::new(n)?;
        for u in 0..n {
            for v in (u + 1)..n {
                g.insert(u, v, 1.0);
            }
        }
        Ok(g)
    }

    pub fn path(n: usize) -> Result<Self, SheafError> {
        let mut g = Self::new(n)?;
        for i in 0..n.saturating_sub(1) {
            g.insert(i, i + 1, 1.0);
        }
        Ok(g)
    }

    pub fn cycle(n: usize) -> Result<Self, SheafError> {
        let mut g = Self::path(n)?;
        if n > 2 {
            g.add_edge(n - 1, 0)?;
        }
        Ok(g)
    }

    /// Check if the graph is connected via BFS.
    pub fn is_connected(&self) -> bool {
        if self.n == 0 {
            return true;
        }
        if self.adj.len() != self.n || self.adj.iter().flatten().any(|&u| u >= self.n) {
            return false;
        }
        let mut visited = vec![false; self.n];
        let mut queue = vec![0usize];
        visited[0] = true;
        let mut count = 1;
        while let Some(v) = queue.pop() {
            for &u in &self.adj[v] {
                if !visited[u] {
                    visited[u] = true;
                    count += 1;
                    queue.push(u);
                }
            }
        }
        count == self.n
    }

    /// Incidence matrix B (n × m) with orientation.
    /// B[v, e] = +1 if v is tail, -1 if v is head, 0 otherwise.
    pub fn incidence_matrix(&self) -> nalgebra::DMatrix<f64> {
        let m = self.num_edges();
        let mut b = nalgebra::DMatrix::zeros(self.n, m);
        for (ei, &(u, v)) in self.edges.iter().enumerate() {
            b[(u, ei)] = 1.0;
            b[(v, ei)] = -1.0;
        }
        b
    }

    /// Standard graph Laplacian L = D - A.
    pub fn laplacian(&self) -> nalgebra::DMatrix<f64> {
        let b = self.incidence_matrix();
        &b * &b.transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_complete_graph_edges() {
        let g = Graph::complete(4).unwrap();
        assert_eq!(g.num_edges(), 6);
        assert_eq!(g.degree(0), 3);
    }

    #[test]
    fn test_path_graph() {
        let g = Graph::path(4).unwrap();
        assert_eq!(g.num_edges(), 3);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 2);
        assert!(g.is_connected());
    }

    #[test]
    fn test_cycle_graph() {
        let g = Graph::cycle(5).unwrap();
        assert_eq!(g.num_edges(), 5);
        for v in 0..5 {
            assert_eq!(g.degree(v), 2);
        }
    }

    #[test]
    fn test_graph_laplacian() {
        let g = Graph::path(3).unwrap();
        let l = g.laplacian();
        // L = [[1,-1,0],[-1,2,-1],[0,-1,1]]
        assert_relative_eq!(l[(0, 0)], 1.0);
        assert_relative_eq!(l[(0, 1)], -1.0);
        assert_relative_eq!(l[(1, 1)], 2.0);
        assert_relative_eq!(l[(2, 2)], 1.0);
    }

    #[test]
    fn test_connectivity() {
        let mut g = Graph::new(4).unwrap();
        g.add_edge(0, 1).unwrap();
        g.add_edge(2, 3).unwrap();
        assert!(!g.is_connected());
        g.add_edge(1, 2).unwrap();
        assert!(g.is_connected());
    }
}
