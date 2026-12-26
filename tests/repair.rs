use lau_sheaf_spectrum::synchronization::is_synchronizable;
use lau_sheaf_spectrum::*;

#[test]
fn a_constant_sheaf_is_synchronizable() {
    let g = Graph::path(4).unwrap();
    assert!(is_synchronizable(&Sheaf::constant(&g, 1).unwrap(), &g).unwrap());
}

#[test]
fn a_cycle_has_one_h1_bar() {
    let g = Graph::cycle(4).unwrap();
    let s = Sheaf::constant(&g, 1).unwrap();
    let bars = PersistentSheaf::new(g, s).compute_h1_bars().unwrap();
    assert_eq!(bars.betti_at(2.0), (0, 1));
}

#[test]
fn the_barcode_uses_the_restriction_maps() {
    // one edge asking x0 = 2 x1 on two lines, and a second asking x0 = x1
    let mut g = Graph::new(2).unwrap();
    g.add_edge(0, 1).unwrap();
    let mut s = Sheaf::constant(&g, 2).unwrap();
    s.restriction_maps[0].1 = nalgebra::DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
    s.restriction_maps[0].0 = s.restriction_maps[0].1.clone();
    let b = PersistentSheaf::new(g, s).compute_persistent_h0().unwrap();
    assert_eq!(b.betti_at(2.0).0, 3);
}

#[test]
fn small_maps_are_not_zero_maps() {
    let mut g = Graph::new(2).unwrap();
    g.add_edge(0, 1).unwrap();
    let mut s = Sheaf::constant(&g, 1).unwrap();
    s.restriction_maps[0].0 *= 1e-6;
    s.restriction_maps[0].1 *= 1e-6;
    assert_eq!(SheafLaplacian::build(&s, &g).unwrap().kernel_dim(), 1);
}

#[test]
fn a_weighted_graph_saves_and_loads() {
    let mut g = Graph::new(3).unwrap();
    g.add_weighted_edge(2, 0, 0.5).unwrap();
    let back: Graph = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
    assert_eq!(back.weight(0, 2), 0.5);
}

#[test]
fn stalks_of_different_sizes() {
    let g = Graph::path(2).unwrap();
    let s = Sheaf::from_raw(
        &g,
        vec![1, 2],
        vec![1],
        vec![(vec![1.0], vec![1.0, 1.0])],
    )
    .unwrap();
    assert_eq!(SheafLaplacian::build(&s, &g).unwrap().kernel_dim(), 2);
}
