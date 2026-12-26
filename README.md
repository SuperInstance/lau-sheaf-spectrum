# lau-sheaf-spectrum

**Spectral sheaf theory: sheaf Laplacians, Hodge decomposition, sheaf diffusion, connection Laplacians, sheaf neural networks, synchronization, and persistent sheaf cohomology.**

`lau-sheaf-spectrum` sits at the intersection of **sheaf theory** and **spectral graph theory**. A cellular sheaf on a graph assigns vector spaces (stalks) to vertices and edges with linear restriction maps. The **sheaf Laplacian** L = DᵀD generalizes the graph Laplacian, and its spectral properties encode the global structure of the sheaf: harmonic sections, synchronization feasibility, diffusion behavior, and cohomology.

This crate provides the spectral toolkit for working with such sheaves — from computing eigenvalues to running forward passes of sheaf network layers (there is no training).

## Key Idea

On a graph G with a sheaf F:

1. Each vertex v gets a vector space F(v) = R^{d_v}
2. Each edge e = (u,v) gets a vector space F(e) = R^{d_e}
3. Restriction maps F_{v→e}: F(v) → F(e) connect them

The **coboundary operator** D: C⁰(F) → C¹(F) encodes the signed restriction maps. The **sheaf Laplacian** L = DᵀD is the central object:

| Spectral property | Meaning |
|---|---|
| ker(L) = H⁰(F) | Space of harmonic (globally consistent) sections |
| Spectral gap λ₂ | Controls synchronization feasibility and diffusion speed |
| Eigenvalue multiplicity of 0 | Dimension of H⁰ (number of independent global sections) |
| Full spectrum | Determines diffusion, neural network behavior, and connectivity |

For a constant sheaf (identity restrictions, uniform dimension d), the sheaf Laplacian is just the Kronecker product L_graph ⊗ I_d, and H⁰ ≅ R^d (d copies of the constant functions).

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-sheaf-spectrum = "0.2"
```

Requires **Rust 2021 edition**. Dependencies:

- [`nalgebra`](https://crates.io/crates/nalgebra) 0.33 (with `serde-serialize`) — linear algebra and eigendecomposition
- [`serde`](https://crates.io/crates/serde) 1 + [`serde_json`](https://crates.io/crates/serde_json) 1 — serialization
- [`approx`](https://crates.io/crates/approx) 0.5 (dev only) — approximate equality in tests

## Quick Start

### Build a graph and constant sheaf

```rust
use lau_sheaf_spectrum::prelude::*;

// Create graphs
let g = Graph::complete(5).unwrap();
let path = Graph::path(4).unwrap();
let cycle = Graph::cycle(6).unwrap();

// Constant sheaf: every vertex gets R^d, every restriction is identity
let sheaf = Sheaf::constant(&g, 3).unwrap(); // 3D stalks
```

### Sheaf Laplacian and spectral analysis

```rust
use lau_sheaf_spectrum::prelude::*;
let g = Graph::complete(5).unwrap();
let sheaf = Sheaf::constant(&g, 1).unwrap();
let sl = SheafLaplacian::build(&sheaf, &g).unwrap();

println!("Matrix size: {}×{}", sl.l.nrows(), sl.l.ncols());
println!("Kernel dim (H⁰): {}", sl.kernel_dim());
println!("Spectral gap: {:?}", sl.spectral_gap());
println!("Fiedler value: {:?}", sl.fiedler_value());
println!("Trace: {:.2}", sl.trace());
println!("Eigenvalues: {:?}", sl.eigenvalues);
```

### Hodge decomposition

```rust
use lau_sheaf_spectrum::prelude::*;
use nalgebra::DVector;
let g = Graph::complete(5).unwrap();
let sheaf = Sheaf::constant(&g, 1).unwrap();
let hodge = HodgeDecomposition::compute(&sheaf, &g).unwrap();

println!("Betti-0 (harmonic dim): {}", hodge.betti_0());
println!("Image dim: {}", hodge.image_dim);

// Any section splits into harmonic + image components
let x = DVector::from_fn(sheaf.total_vertex_dim(), |i, _| (i as f64 + 1.0).sin());
let (harmonic, image) = hodge.decompose(&x);

println!("Is harmonic: {}", hodge.is_harmonic(&harmonic));
```

### Sheaf diffusion (heat equation)

```rust
use lau_sheaf_spectrum::prelude::*;
use nalgebra::DVector;
let g = Graph::complete(5).unwrap();
let sheaf = Sheaf::constant(&g, 1).unwrap();
let diff = SheafDiffusion::new(&sheaf, &g).unwrap();

// Continuous: x(t) = exp(-tL) x(0)
let x0 = DVector::from_vec(vec![10.0, -5.0, 3.0, -8.0, 0.0]);
let xt = diff.evolve(&x0, 10.0);

// Discrete steps
let trajectory = diff.step(&x0, 0.01, 500).unwrap();
let energies = diff.energy_trajectory(&x0, 0.01, 500).unwrap();

// Convergence check
let (xf, converged) = diff.converge_to_harmonic(&x0, 0.01, 5000, 1e-3).unwrap();
println!("Converged: {}", converged);
```

### Connection Laplacian

```rust
use lau_sheaf_spectrum::prelude::*;
use nalgebra::DMatrix;

let g = Graph::cycle(4).unwrap();
let d = 2;
let angle = std::f64::consts::PI / 4.0;
let rotation = DMatrix::from_row_slice(2, 2, &[
    angle.cos(), -angle.sin(),
    angle.sin(),  angle.cos(),
]);

// Non-trivial connection: rotation on each edge
let connections: Vec<DMatrix<f64>> = (0..g.num_edges()).map(|_| rotation.clone()).collect();
let cl = ConnectionLaplacian::build(&g, d, connections).unwrap();

println!("Spectral gap: {:?}", cl.spectral_gap());
println!("Kernel dim: {}", cl.kernel_dim());
```

### Sheaf neural network

```rust
use lau_sheaf_spectrum::prelude::*;
use lau_sheaf_spectrum::neural::{Activation, SheafConvNet};
use nalgebra::DMatrix;
let g = Graph::cycle(4).unwrap();
let s = Sheaf::constant(&g, 2).unwrap();
let sl = SheafLaplacian::build(&s, &g).unwrap();

// Single layer: X' = σ((I - tL) X W)
let layer = SheafNNLayer::new(3, 5, 0.1, Activation::ReLU).unwrap();
let x = DMatrix::zeros(s.total_vertex_dim(), 3);
let out = layer.forward(&x, &sl).unwrap();

// Multi-layer network
let net = SheafConvNet::new(&[3, 8, 4], 0.1, Activation::Tanh).unwrap();
let out = net.forward(&x, &sl).unwrap();
```

### Synchronization and consensus

```rust
use lau_sheaf_spectrum::prelude::*;
use nalgebra::DVector;
use lau_sheaf_spectrum::synchronization::{synchronization_gap, is_synchronizable, ConsensusProblem};

let g = Graph::complete(4).unwrap();
let s = Sheaf::constant(&g, 1).unwrap();

let gap = synchronization_gap(&s, &g).unwrap();
let syncable = is_synchronizable(&s, &g).unwrap();

// Multi-agent consensus
let cp = ConsensusProblem::standard(Graph::complete(3).unwrap(), 2).unwrap();
let x0 = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
let consensus = cp.solve(&x0).unwrap();
let disagreement = cp.disagreement(&x0).unwrap();
```

### Persistent sheaf cohomology

```rust
use lau_sheaf_spectrum::prelude::*;
use nalgebra::DVector;
let g = Graph::path(4).unwrap();
let s = Sheaf::constant(&g, 1).unwrap();
let ps = PersistentSheaf::new(g, s);

// H0 bars
let barcode = ps.compute_persistent_h0().unwrap();

// H1 bars
let h1 = ps.compute_h1_bars().unwrap();

let (b0, b1) = barcode.betti_at(0.0);
println!("Betti-0 at t=0: {}", b0);
```

## API Reference

### Graph (`graph`)

| Type/Method | Description |
|---|---|
| `Graph` | Undirected graph with optional edge weights |
| `Graph::complete(n)` | Complete graph K_n |
| `Graph::path(n)` | Path graph P_n |
| `Graph::cycle(n)` | Cycle graph C_n |
| `Graph::laplacian()` | Unweighted graph Laplacian L = D − A |
| `Graph::incidence_matrix()` | Oriented incidence matrix B |

### Sheaf (`sheaf`)

| Type | Description |
|---|---|
| `Sheaf` | Cellular sheaf: vertex/edge stalks + restriction maps |
| `Sheaf::constant(g, d)` | Constant sheaf (identity restrictions, uniform dim d) |
| `Sheaf::coboundary(g)` | Build the coboundary operator D |
| `VectorSheaf` | Sheaf with a specific section assignment |

### Sheaf Laplacian (`laplacian`)

| Type/Method | Description |
|---|---|
| `SheafLaplacian` | L = DᵀD with eigendecomposition |
| `.kernel_dim()` | dim ker(L) = dim H⁰ |
| `.spectral_gap()` | Smallest nonzero eigenvalue |
| `.fiedler_value()` | The same as `spectral_gap()`: the smallest non-zero eigenvalue |
| `.trace()` | Sum of eigenvalues |

### Hodge Decomposition (`hodge`)

| Type/Method | Description |
|---|---|
| `HodgeDecomposition` | Orthogonal splitting C⁰ = ker(L) ⊕ im(Dᵀ) |
| `.betti_0()` | dim H⁰ |
| `.decompose(x)` | Split into (harmonic, image) components |
| `.is_harmonic(x)` | Check if x ∈ ker(L) |

### Sheaf Diffusion (`diffusion`)

| Type/Method | Description |
|---|---|
| `SheafDiffusion` | Heat equation dx/dt = −Lx on sheaves |
| `.evolve(x0, t)` | Continuous: x(t) = exp(−tL)x₀ |
| `.step(x0, dt, n)` | Discrete: x_{k+1} = (I − dt·L)x_k |
| `.converge_to_harmonic(...)` | Run until Lx ≈ 0 |
| `.energy_trajectory(...)` | E(x) = xᵀLx at each step |
| `.convergence_rate()` | Spectral gap |

### Connection Laplacian (`connection`)

| Type/Method | Description |
|---|---|
| `ConnectionLaplacian` | L_conn for vector bundles with transition maps |
| `.build(g, d, connections)` | From explicit connection maps per edge |
| `.trivial(g, d)` | Identity connections → standard Laplacian |
| `.spectral_gap()` | Smallest nonzero eigenvalue |
| `.kernel_dim()` | Dimension of flat sections |

### Sheaf Neural Networks (`neural`)

| Type | Description |
|---|---|
| `SheafNNLayer` | Single layer: σ((I − tL) X W) |
| `SheafConvNet` | Multi-layer sheaf convolutional network |
| `Activation` | Identity, ReLU, LeakyReLU, Tanh, Sigmoid |

### Synchronization (`synchronization`)

| Function/Type | Description |
|---|---|
| `synchronization_gap(sheaf, graph)` | Spectral gap of sheaf Laplacian |
| `is_synchronizable(sheaf, graph)` | Is there a global section other than zero? |
| `ConsensusProblem` | Multi-agent consensus via harmonic projection |

### Persistent Sheaf Cohomology (`persistent`)

| Type/Method | Description |
|---|---|
| `PersistentSheaf` | Filtration → barcode |
| `Bar` | Single bar: birth, death, dimension |
| `Barcode` | Collection of bars with betti_at(t) |
| `.compute_persistent_h0()` | H0 bars, from the kernel after each edge |
| `.compute_persistent_h0_exact()` | The same |
| `.compute_h1_bars()` | H1 bars (none dies on a graph) |

## How It Works

### 1. Graph → Sheaf → Coboundary

Given a graph G = (V, E) and a sheaf F:
- Vertex stalk: F(v) = R^{d_v} for each v ∈ V
- Edge stalk: F(e) = R^{d_e} for each e ∈ E  
- Restriction maps: F_{v→e}: R^{d_v} → R^{d_e}

The **coboundary operator** D is a matrix of size (Σ d_e) × (Σ d_v). For edge e = (u, v):

```text
D_e = [−F_{u→e} | F_{v→e}]
```

(the negative goes on the tail, positive on the head).

### 2. Sheaf Laplacian = DᵀD

L is positive semi-definite, symmetric, and its kernel dimension equals dim H⁰(F). Eigendecomposition is computed via nalgebra's `symmetric_eigen`.

### 3. Hodge Decomposition

The space of 0-cochains splits:

```text
C⁰(F) = ker(L) ⊕ im(Dᵀ)
```

ker(L) = harmonic sections ≅ H⁰(F). This is computed by separating eigenvectors by a threshold of 10⁻¹⁰ times the largest eigenvalue.

### 4. Diffusion

The heat equation dx/dt = −Lx has solution x(t) = exp(−tL) x₀. Using eigendecomposition:

```text
x(t) = Σ_k exp(−λ_k t) ⟨v_k, x₀⟩ v_k
```

As t → ∞, only the harmonic components (λ_k = 0) survive, projecting x₀ onto H⁰.

### 5. Connection Laplacian

For a vector bundle with connection (transition) maps ρ_{uv} on each edge:

```text
L_conn = block matrix:
  (u,u): deg(u) · I
  (u,v): −ρ_{vu}
```

The trivial connection (ρ = I) recovers the sheaf Laplacian for the constant sheaf. Non-trivial connections model twisted/rotated data.

### 6. Sheaf Neural Networks

Each layer computes:

```text
X' = σ((I − tL) X W)
```

where t is the diffusion time, L is the sheaf Laplacian, W is a learnable weight matrix, and σ is an activation. This generalizes graph convolutional networks to the sheaf setting.

### 7. Synchronization

A sheaf **supports synchronization** if H⁰(F) ≠ 0 (some assignment other than zero agrees on every edge). The spectral gap measures *how quickly* agents can synchronize. Consensus is computed by projecting initial states onto the harmonic subspace.

### 8. Persistent Cohomology

Edges are added in order of increasing weight. At each step, the sheaf Laplacian's kernel dimension is checked:
- If H⁰ drops by d, d bars die at this weight
- Remaining bars are infinite

The Laplacian is rebuilt at each step. Equations of a new edge that do not shrink H⁰ start H¹ bars. Weights must be finite and not negative.

## The Math

### Cellular Sheaves on Graphs

A **cellular sheaf** F on a graph G = (V, E) assigns:
- A vector space F(v) to each vertex v
- A vector space F(e) to each edge e
- Linear maps F_{v→e}: F(v) → F(e) for each incidence v ∈ e

A **global section** s assigns a vector s(v) ∈ F(v) to each vertex such that F_{u→e}(s(u)) = F_{v→e}(s(v)) for every edge e = (u,v).

### The Coboundary Complex

The **coboundary operator** D: C⁰(F) → C¹(F) maps 0-cochains (vertex assignments) to 1-cochains (edge assignments):

```text
(Ds)(e) = F_{v→e}(s(v)) − F_{u→e}(s(u))
```

A section s is global iff Ds = 0 (closed 0-cochain).

### Cohomology

```text
H⁰(F) = ker(D)           (global sections)
H¹(F) = ker(D*)/im(D)    (obstructions)
```

where D* is the adjoint. In matrix terms: H⁰ = ker(L) where L = DᵀD.

### Spectral Gap and Algebraic Connectivity

For connected graphs with constant sheaf of dimension d:
- λ₁ = 0 with multiplicity d (constant sections)
- λ₂ = algebraic connectivity × d
- λ₂ > 0 guarantees synchronization converges at rate O(exp(−λ₂t))

### Connection Laplacian

For SO(d)-valued connections (rotations), the connection Laplacian's kernel consists of **flat sections**: assignments where s(v) = ρ_{vu} s(u) for all edges. If only the zero section is flat, the connection is frustrated and the graph does not **synchronize**.

## Errors and limits

Building graphs, sheaves, Laplacians, diffusion and layers returns `Result`. Matrices are dense, so total stalk dimension is at most `MAX_DIM` (4096) and a graph has at most `MAX_VERTICES` (100,000) vertices. Connection matrices must be orthogonal. A vector of the wrong length given to `evolve` or a projection gives NaN.

Run the tests with `cargo test`.

## License

MIT
