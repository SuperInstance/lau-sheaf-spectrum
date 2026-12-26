# Changelog

## 0.2.0

- Fixed: `is_synchronizable` gave the opposite answer; H1 bars were always empty; the H0 barcode ignored the restriction maps; `from_raw` used the first vertex dimension for all; small non-zero maps counted as zero.
- Fixed: a `Graph` with edges could not be written as JSON; panics and unbounded allocations on bad input.
- Changed (breaking): constructors and most operations return `Result`; `from_raw` takes the graph; `vertex_section` and `edge_endpoints` return `Option`; connection matrices must be orthogonal.
- One old test expected a constant sheaf to be unsynchronizable; it was corrected.
