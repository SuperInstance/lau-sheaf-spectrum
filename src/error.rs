/// A graph, sheaf or setting that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheafError(pub String);

impl std::fmt::Display for SheafError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SheafError {}

pub(crate) fn require(ok: bool, what: &str) -> Result<(), SheafError> {
    if ok {
        Ok(())
    } else {
        Err(SheafError(what.to_string()))
    }
}

/// Most vertices in a graph.
pub const MAX_VERTICES: usize = 100_000;
/// Largest total stalk dimension: the matrices are dense.
pub const MAX_DIM: usize = 4096;

/// Eigenvalues in ascending order of a finite symmetric matrix.
pub(crate) fn sorted_eigen(
    m: &nalgebra::DMatrix<f64>,
) -> Result<(Vec<f64>, nalgebra::DMatrix<f64>), SheafError> {
    let n = m.nrows();
    require(m.iter().all(|x| x.is_finite()), "the matrix is not finite")?;
    if n == 0 {
        return Ok((vec![], nalgebra::DMatrix::zeros(0, 0)));
    }
    let eig = nalgebra::SymmetricEigen::try_new(m.clone(), f64::EPSILON, 1000 * n)
        .ok_or_else(|| SheafError("the eigenvalue solver did not converge".to_string()))?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    let values = order.iter().map(|&i| eig.eigenvalues[i]).collect();
    let columns: Vec<_> = order
        .iter()
        .map(|&i| eig.eigenvectors.column(i).into_owned())
        .collect();
    Ok((values, nalgebra::DMatrix::from_columns(&columns)))
}

/// Eigenvalues at or below this count as zero: relative to the largest one.
pub(crate) fn zero_tol(ascending: &[f64]) -> f64 {
    ascending.last().copied().unwrap_or(0.0).abs() * 1e-10
}
