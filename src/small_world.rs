//! Small-world properties.

use crate::graph::Graph;

/// Average shortest path length in the graph (over the largest component).
pub fn average_path_length(graph: &Graph) -> f64 {
    let lc = graph.largest_component();
    let nodes = lc.nodes();
    let n = nodes.len();
    if n <= 1 {
        return 0.0;
    }

    let mut total = 0usize;
    let mut count = 0usize;
    for &node in &nodes {
        let dists = lc.bfs_distances(node);
        for (&other, &d) in &dists {
            if other != node {
                total += d;
                count += 1;
            }
        }
    }

    if count == 0 {
        return 0.0;
    }
    // Each pair counted twice
    total as f64 / count as f64
}

/// Local clustering coefficient for a single node.
pub fn local_clustering_coefficient(graph: &Graph, node: usize) -> f64 {
    let neighbors = graph.neighbors(node);
    let k = neighbors.len();
    if k < 2 {
        return 0.0;
    }

    let neighbor_set: std::collections::HashSet<usize> = neighbors.iter().copied().collect();
    let mut triangles = 0usize;
    for &u in &neighbors {
        for v in graph.neighbors(u) {
            if neighbor_set.contains(&v) {
                triangles += 1;
            }
        }
    }

    // Each triangle counted 2 times (u->v and v->u), divide by 2
    triangles as f64 / (k * (k - 1)) as f64
}

/// Global (average) clustering coefficient.
pub fn clustering_coefficient(graph: &Graph) -> f64 {
    let nodes = graph.nodes();
    if nodes.is_empty() {
        return 0.0;
    }

    let sum: f64 = nodes
        .iter()
        .map(|&n| local_clustering_coefficient(graph, n))
        .sum();
    sum / nodes.len() as f64
}

/// Transitivity (global clustering coefficient) — ratio of triangles to triplets.
pub fn transitivity(graph: &Graph) -> f64 {
    let nodes = graph.nodes();
    let mut triangles = 0usize;
    let mut triplets = 0usize;

    for &v in &nodes {
        let neighbors = graph.neighbors(v);
        let k = neighbors.len();
        if k < 2 {
            continue;
        }
        triplets += k * (k - 1) / 2;

        let _neighbor_set: std::collections::HashSet<usize> = neighbors.iter().copied().collect();
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                if graph.has_edge(neighbors[i], neighbors[j]) {
                    triangles += 1;
                }
            }
        }
    }

    if triplets == 0 {
        return 0.0;
    }
    // triangles is counted once per vertex (3 times per actual triangle)
    // transitivity = 3 * actual_triangles / connected_triples = triangles / triplets
    triangles as f64 / triplets as f64
}

/// Small-world coefficient: sigma = (C/C_random) / (L/L_random), against a
/// random graph with the same n and mean degree k: C_random is the edge density
/// and L_random is about ln n / ln k. NaN when the comparison is not defined
/// (mean degree 1 or less, or no paths).
pub fn small_world_coefficient(graph: &Graph) -> f64 {
    small_world_metrics(graph).0
}

/// Returns (sigma, C/C_random, L/L_random); see [`small_world_coefficient`].
pub fn small_world_metrics(graph: &Graph) -> (f64, f64, f64) {
    let n = graph.node_count() as f64;
    let m = graph.edge_count() as f64;
    let mean_degree = 2.0 * m / n;
    if n < 2.0 || mean_degree.is_nan() || mean_degree <= 1.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let c_random = mean_degree / (n - 1.0);
    let l_random = n.ln() / mean_degree.ln();
    let gamma = clustering_coefficient(graph) / c_random;
    let l = average_path_length(graph);
    let lambda = if l > 0.0 { l / l_random } else { f64::NAN };
    (gamma / lambda, gamma, lambda)
}
