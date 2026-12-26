//! Sheaf Laplacian: L = D^T D where D is the coboundary operator.

use nalgebra::DMatrix;

use crate::error::{sorted_eigen, zero_tol, SheafError};
use crate::graph::Graph;
use crate::sheaf::Sheaf;

/// Sheaf Laplacian and its spectral properties.
pub struct SheafLaplacian {
    /// The Laplacian matrix L = D^T D.
    pub l: DMatrix<f64>,
    /// Eigenvalues (sorted ascending).
    pub eigenvalues: Vec<f64>,
    /// Eigenvectors (columns), corresponding to eigenvalues.
    pub eigenvectors: DMatrix<f64>,
}

impl SheafLaplacian {
    /// Build the sheaf Laplacian from a sheaf on a graph.
    pub fn build(sheaf: &Sheaf, graph: &Graph) -> Result<Self, SheafError> {
        let d = sheaf.coboundary(graph)?;
        let l = &d.transpose() * &d;
        let (eigenvalues, eigenvectors) = sorted_eigen(&l)?;
        Ok(SheafLaplacian {
            l,
            eigenvalues,
            eigenvectors,
        })
    }

    /// Eigenvalues at or below this count as zero.
    pub fn zero_tol(&self) -> f64 {
        zero_tol(&self.eigenvalues)
    }

    pub fn smallest_eigenvalue(&self) -> f64 {
        self.eigenvalues.first().copied().unwrap_or(f64::NAN)
    }

    /// Spectral gap: smallest nonzero eigenvalue.
    pub fn spectral_gap(&self) -> Option<f64> {
        let tol = self.zero_tol();
        self.eigenvalues.iter().find(|&&ev| ev > tol).copied()
    }

    /// Dimension of the kernel (= multiplicity of eigenvalue 0).
    pub fn kernel_dim(&self) -> usize {
        self.eigenvalues
            .iter()
            .filter(|&&ev| ev.abs() <= self.zero_tol())
            .count()
    }

    /// Trace of the Laplacian.
    pub fn trace(&self) -> f64 {
        self.eigenvalues.iter().sum()
    }

    /// Fiedler value: second smallest eigenvalue (synonym for spectral gap on connected graphs).
    pub fn fiedler_value(&self) -> Option<f64> {
        self.spectral_gap()
    }

    /// Get the matrix reference.
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_constant_sheaf_laplacian_is_graph_laplacian() {
        // For a constant sheaf with d=1, the sheaf Laplacian equals the graph Laplacian.
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        let gl = g.laplacian();
        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(sl.l[(i, j)], gl[(i, j)], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_psd_property() {
        let g = Graph::cycle(5).unwrap();
        let s = Sheaf::constant(&g, 2).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        for &ev in &sl.eigenvalues {
            assert!(ev >= -1e-8, "eigenvalue {} is negative", ev);
        }
    }

    #[test]
    fn test_kernel_dim_constant_connected() {
        // Constant sheaf d=2 on connected graph: kernel dim = 2.
        let g = Graph::path(4).unwrap();
        let s = Sheaf::constant(&g, 2).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        assert_eq!(sl.kernel_dim(), 2);
    }

    #[test]
    fn test_spectral_gap_positive_connected() {
        let g = Graph::complete(5).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        assert!(sl.spectral_gap().unwrap() > 1e-6);
    }

    #[test]
    fn test_trace() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 1).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        // Trace of path(3) Laplacian = 1 + 2 + 1 = 4
        assert_relative_eq!(sl.trace(), 4.0, epsilon = 1e-8);
    }

    #[test]
    fn test_spectral_gap_complete_vs_path() {
        // Complete graph should have larger spectral gap than path.
        let g_comp = Graph::complete(5).unwrap();
        let g_path = Graph::path(5).unwrap();
        let s1 = Sheaf::constant(&g_comp, 1).unwrap();
        let s2 = Sheaf::constant(&g_path, 1).unwrap();
        let sl_comp = SheafLaplacian::build(&s1, &g_comp).unwrap();
        let sl_path = SheafLaplacian::build(&s2, &g_path).unwrap();
        assert!(sl_comp.spectral_gap().unwrap() > sl_path.spectral_gap().unwrap());
    }

    #[test]
    fn test_laplacian_symmetric() {
        let g = Graph::cycle(6).unwrap();
        let s = Sheaf::constant(&g, 3).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        for i in 0..sl.l.nrows() {
            for j in 0..sl.l.ncols() {
                assert_relative_eq!(sl.l[(i, j)], sl.l[(j, i)], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_dimension_2_sheaf() {
        let g = Graph::path(3).unwrap();
        let s = Sheaf::constant(&g, 2).unwrap();
        let sl = SheafLaplacian::build(&s, &g).unwrap();
        // Total vertex dim = 6, so Laplacian is 6×6
        assert_eq!(sl.l.nrows(), 6);
        assert_eq!(sl.l.ncols(), 6);
        // Kernel should be 2-dimensional (constant sections)
        assert_eq!(sl.kernel_dim(), 2);
    }
}
