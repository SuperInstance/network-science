//! Community detection algorithms.

use crate::graph::Graph;
use std::collections::{BTreeMap, HashMap};

/// Modularity of a partition: the sum over communities of
/// `edges_inside / m - (degree_sum / 2m)^2`. `membership[node] = community_id`;
/// a node missing from the map counts as a community of its own.
pub fn modularity(graph: &Graph, membership: &HashMap<usize, usize>) -> f64 {
    let m = graph.edge_count() as f64;
    if m == 0.0 {
        return 0.0;
    }
    let community = |v: usize| match membership.get(&v) {
        Some(&c) => (false, c),
        None => (true, v),
    };
    // community -> (twice the inner edges, degree sum)
    let mut totals: BTreeMap<(bool, usize), (usize, usize)> = BTreeMap::new();
    for (&u, nbs) in graph.adjacency() {
        let cu = community(u);
        let entry = totals.entry(cu).or_insert((0, 0));
        entry.1 += nbs.len();
        entry.0 += nbs.iter().filter(|&&v| community(v) == cu).count();
    }
    totals
        .values()
        .map(|&(inside, degree)| inside as f64 / (2.0 * m) - (degree as f64 / (2.0 * m)).powi(2))
        .sum()
}

/// One level of Louvain: move nodes while modularity rises. `links[i]` holds
/// (neighbour, weight) pairs; `degree[i]` includes self-loops.
fn local_moves(links: &[Vec<(usize, f64)>], degree: &[f64], two_m: f64) -> Vec<usize> {
    let mut community: Vec<usize> = (0..links.len()).collect();
    let mut total = degree.to_vec();
    for _ in 0..100 {
        let mut moved = false;
        for i in 0..links.len() {
            let own = community[i];
            total[own] -= degree[i];
            let mut weight: BTreeMap<usize, f64> = BTreeMap::new();
            weight.insert(own, 0.0);
            for &(j, w) in &links[i] {
                *weight.entry(community[j]).or_insert(0.0) += w;
            }
            let gain = |c: usize, w: f64| w - total[c] * degree[i] / two_m;
            let mut best = (own, gain(own, weight[&own]));
            for (&c, &w) in &weight {
                if gain(c, w) > best.1 + 1e-9 {
                    best = (c, gain(c, w));
                }
            }
            total[best.0] += degree[i];
            community[i] = best.0;
            moved |= best.0 != own;
        }
        if !moved {
            break;
        }
    }
    community
}

/// Louvain community detection (local moves, then merging communities into
/// single nodes, repeated). A heuristic: the partition need not have the
/// highest possible modularity. Returns a mapping from node to community ID.
pub fn louvain(graph: &Graph) -> HashMap<usize, usize> {
    let mut nodes = graph.nodes();
    nodes.sort_unstable();
    let index: HashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut links: Vec<Vec<(usize, f64)>> = nodes
        .iter()
        .map(|&v| {
            let mut nbs: Vec<(usize, f64)> = graph
                .neighbors(v)
                .into_iter()
                .map(|w| (index[&w], 1.0))
                .collect();
            nbs.sort_by_key(|&(w, _)| w);
            nbs
        })
        .collect();
    let mut degree: Vec<f64> = links.iter().map(|l| l.len() as f64).collect();
    let two_m: f64 = degree.iter().sum();
    let mut member: Vec<usize> = (0..nodes.len()).collect();

    while two_m > 0.0 && !degree.is_empty() {
        let community = local_moves(&links, &degree, two_m);
        let mut new_id: HashMap<usize, usize> = HashMap::new();
        let ids: Vec<usize> = community
            .iter()
            .map(|&c| {
                let next = new_id.len();
                *new_id.entry(c).or_insert(next)
            })
            .collect();
        if new_id.len() == links.len() {
            break;
        }
        let mut merged: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); new_id.len()];
        let mut merged_degree = vec![0.0; new_id.len()];
        for (i, nbs) in links.iter().enumerate() {
            merged_degree[ids[i]] += degree[i];
            for &(j, w) in nbs {
                if ids[i] != ids[j] {
                    *merged[ids[i]].entry(ids[j]).or_insert(0.0) += w;
                }
            }
        }
        for c in &mut member {
            *c = ids[*c];
        }
        links = merged
            .into_iter()
            .map(|m| m.into_iter().collect())
            .collect();
        degree = merged_degree;
    }

    let mut remap: HashMap<usize, usize> = HashMap::new();
    nodes
        .iter()
        .zip(member)
        .map(|(&node, c)| {
            let next = remap.len();
            (node, *remap.entry(c).or_insert(next))
        })
        .collect()
}

/// Label propagation community detection.
pub fn label_propagation(graph: &Graph, max_iter: usize) -> HashMap<usize, usize> {
    let nodes = graph.nodes();
    if nodes.is_empty() {
        return HashMap::new();
    }

    let mut labels: HashMap<usize, usize> = HashMap::new();
    for (i, &node) in nodes.iter().enumerate() {
        labels.insert(node, i);
    }

    let mut rng = rand::thread_rng();
    use rand::seq::SliceRandom;

    for _ in 0..max_iter {
        let mut order = nodes.clone();
        order.shuffle(&mut rng);
        let mut changed = false;

        for &node in &order {
            let neighbors = graph.neighbors(node);
            if neighbors.is_empty() {
                continue;
            }

            // Count labels among neighbors
            let mut label_counts: HashMap<usize, usize> = HashMap::new();
            for &nb in &neighbors {
                *label_counts.entry(labels[&nb]).or_insert(0) += 1;
            }

            // Keep the current label when it ties for most common.
            let Some((&best_label, &best)) = label_counts.iter().max_by_key(|&(_, count)| *count)
            else {
                continue;
            };

            if label_counts.get(&labels[&node]) != Some(&best) {
                labels.insert(node, best_label);
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    // Renumber
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut next_id = 0;
    for node in &nodes {
        let c = labels[node];
        let mapped = *remap.entry(c).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        labels.insert(*node, mapped);
    }

    labels
}

/// Get communities from membership map.
pub fn get_communities(membership: &HashMap<usize, usize>) -> Vec<Vec<usize>> {
    let mut communities: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&node, &comm) in membership {
        communities.entry(comm).or_default().push(node);
    }
    communities.into_values().collect()
}

/// Normalized mutual information between two partitions (simplified).
pub fn nmi(membership1: &HashMap<usize, usize>, membership2: &HashMap<usize, usize>) -> f64 {
    // Only nodes present in both partitions are compared.
    let nodes: Vec<usize> = membership1
        .keys()
        .copied()
        .filter(|v| membership2.contains_key(v))
        .collect();
    let n = nodes.len() as f64;
    if n == 0.0 {
        return 0.0;
    }

    // Get community sets
    let mut comms1: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut comms2: HashMap<usize, Vec<usize>> = HashMap::new();
    for &node in &nodes {
        if let Some(&c1) = membership1.get(&node) {
            comms1.entry(c1).or_default().push(node);
        }
        if let Some(&c2) = membership2.get(&node) {
            comms2.entry(c2).or_default().push(node);
        }
    }

    let mut h1 = 0.0;
    for comm in comms1.values() {
        let p = comm.len() as f64 / n;
        if p > 0.0 {
            h1 -= p * p.ln();
        }
    }

    let mut h2 = 0.0;
    for comm in comms2.values() {
        let p = comm.len() as f64 / n;
        if p > 0.0 {
            h2 -= p * p.ln();
        }
    }

    // Two one-community partitions are identical.
    if h1 == 0.0 && h2 == 0.0 {
        return 1.0;
    }
    if h1 == 0.0 || h2 == 0.0 {
        return 0.0;
    }

    // Compute MI
    let mut mi = 0.0;
    let _set2: std::collections::HashSet<usize> = comms2.keys().copied().collect();
    for c1_list in comms1.values() {
        let set1: std::collections::HashSet<usize> = c1_list.iter().copied().collect();
        for c2_list in comms2.values() {
            let set2_nodes: std::collections::HashSet<usize> = c2_list.iter().copied().collect();
            let inter = set1.intersection(&set2_nodes).count() as f64;
            if inter > 0.0 {
                let p_joint = inter / n;
                let p1 = set1.len() as f64 / n;
                let p2 = set2_nodes.len() as f64 / n;
                mi += p_joint * (p_joint / (p1 * p2)).ln();
            }
        }
    }

    2.0 * mi / (h1 + h2)
}
