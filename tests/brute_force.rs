#![allow(clippy::needless_range_loop)] // the oracles index like the formulas
use network_science::community::modularity;
use network_science::{betweenness_centrality, Graph};
use std::collections::HashMap;

pub fn rng(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 3) as usize
}

fn random_graph(s: &mut u64) -> (Graph, usize) {
    let n = 1 + rng(s) % 8;
    let p = rng(s) % 100;
    let mut g = Graph::with_n_nodes(n);
    for u in 0..n {
        for v in u + 1..n {
            if rng(s) % 100 < p {
                g.add_edge(u, v);
            }
        }
    }
    (g, n)
}

#[test]
fn modularity_matches_the_pairwise_definition() {
    let mut s = 11;
    for _ in 0..500 {
        let (g, n) = random_graph(&mut s);
        let part: HashMap<usize, usize> = (0..n).map(|v| (v, rng(&mut s) % 3)).collect();
        let m = g.edge_count() as f64;
        let mut q = 0.0;
        if m > 0.0 {
            for u in 0..n {
                for v in 0..n {
                    if part[&u] == part[&v] {
                        let a = f64::from(u8::from(g.has_edge(u, v)));
                        q += a - (g.degree(u) * g.degree(v)) as f64 / (2.0 * m);
                    }
                }
            }
            q /= 2.0 * m;
        }
        assert!((modularity(&g, &part) - q).abs() < 1e-9, "{q}");
    }
}

/// All shortest paths from s to t, by depth-first enumeration.
fn paths(g: &Graph, path: &mut Vec<usize>, t: usize, out: &mut Vec<Vec<usize>>) {
    let last = path[path.len() - 1];
    if last == t {
        out.push(path.clone());
        return;
    }
    for v in g.neighbors(last) {
        if !path.contains(&v) {
            path.push(v);
            paths(g, path, t, out);
            path.pop();
        }
    }
}

#[test]
fn betweenness_matches_path_enumeration() {
    let mut seed = 5;
    for _ in 0..300 {
        let (g, n) = random_graph(&mut seed);
        let mut want = vec![0.0; n];
        for s in 0..n {
            for t in s + 1..n {
                let mut all = Vec::new();
                paths(&g, &mut vec![s], t, &mut all);
                let Some(short) = all.iter().map(Vec::len).min() else {
                    continue;
                };
                all.retain(|p| p.len() == short);
                for p in &all {
                    for &v in &p[1..p.len() - 1] {
                        want[v] += 1.0 / all.len() as f64;
                    }
                }
            }
        }
        let got = betweenness_centrality(&g);
        for v in 0..n {
            let norm = if n > 2 {
                ((n - 1) * (n - 2)) as f64 / 2.0
            } else {
                1.0
            };
            assert!((got[&v] - want[v] / norm).abs() < 1e-9);
        }
    }
}

#[test]
fn louvain_partitions_cannot_be_improved_by_merging() {
    use network_science::louvain;
    let mut s = 3;
    for _ in 0..300 {
        let (g, n) = random_graph(&mut s);
        let part = louvain(&g);
        let q = modularity(&g, &part);
        let single: HashMap<usize, usize> = (0..n).map(|v| (v, v)).collect();
        assert!(q >= modularity(&g, &single) - 1e-12);
        for a in 0..n {
            for b in 0..n {
                let merged = part
                    .iter()
                    .map(|(&v, &c)| (v, if c == a { b } else { c }))
                    .collect();
                assert!(modularity(&g, &merged) <= q + 1e-9);
            }
        }
    }
}

#[test]
fn pagerank_and_eigenvector_match_dense_iteration() {
    use network_science::{eigenvector_centrality, pagerank};
    let mut s = 9;
    for _ in 0..200 {
        let (g, n) = random_graph(&mut s);
        let mut x = vec![1.0 / n as f64; n];
        for _ in 0..300 {
            x = (0..n)
                .map(|v| {
                    let mut sum = 0.15 / n as f64;
                    for u in 0..n {
                        if g.degree(u) == 0 {
                            sum += 0.85 * x[u] / n as f64;
                        } else if g.has_edge(u, v) {
                            sum += 0.85 * x[u] / g.degree(u) as f64;
                        }
                    }
                    sum
                })
                .collect();
        }
        let pr = pagerank(&g, 0.85, 1000, 1e-12);
        assert!((0..n).all(|v| (pr[&v] - x[v]).abs() < 1e-9));
    }
    let mut star = Graph::new();
    for leaf in 1..5 {
        star.add_edge(0, leaf);
    }
    let e = eigenvector_centrality(&star, 1000, 1e-12);
    assert!((e[&0] / e[&1] - 2.0).abs() < 1e-6);
}

#[test]
fn edge_cases() {
    use network_science::community::nmi;
    use network_science::watts_strogatz;
    let lone = Graph::with_n_nodes(3).largest_component();
    assert_eq!(lone.node_count(), 1);
    assert_eq!(watts_strogatz(10, 3, 0.5).node_count(), 0);
    assert!(network_science::small_world_coefficient(&Graph::new()).is_nan());
    let one: HashMap<usize, usize> = [(0, 0), (1, 0)].into();
    assert_eq!(nmi(&one, &one), 1.0);
}
