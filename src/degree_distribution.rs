//! Degree distribution analysis.

use crate::graph::Graph;
use std::collections::HashMap;

/// Histogram of degrees.
pub fn degree_histogram(graph: &Graph) -> HashMap<usize, usize> {
    let mut hist: HashMap<usize, usize> = HashMap::new();
    for &node in graph.adjacency().keys() {
        *hist.entry(graph.degree(node)).or_insert(0) += 1;
    }
    hist
}

/// Complementary cumulative distribution function (CCDF) of degrees.
/// Returns sorted (degree, P(K >= degree)) pairs.
pub fn degree_ccdf(graph: &Graph) -> Vec<(usize, f64)> {
    let hist = degree_histogram(graph);
    let n = graph.node_count() as f64;
    if n == 0.0 {
        return vec![];
    }

    let mut degrees: Vec<usize> = hist.keys().copied().collect();
    degrees.sort();

    let total: usize = hist.values().sum();
    let mut ccdf = Vec::new();
    let mut cum = 0usize;
    for &d in &degrees {
        ccdf.push((d, 1.0 - cum as f64 / total as f64));
        cum += hist[&d];
    }
    ccdf
}

/// Fit a discrete power law `P(k) ~ k^(-alpha)`, `k >= x_min`, by maximum
/// likelihood, choosing the `x_min` with the smallest Kolmogorov-Smirnov
/// distance (Clauset, Shalizi, Newman). Returns `(alpha, x_min)`.
///
/// A fit is returned for almost any graph. It does not show that the degrees
/// follow a power law.
pub fn power_law_fit(graph: &Graph) -> Option<(f64, usize)> {
    best_fit(graph).map(|fit| (fit.alpha, fit.x_min))
}

struct Fit {
    alpha: f64,
    x_min: usize,
    ks: f64,
    tail: usize,
}

const MAX_ALPHA: f64 = 20.0;

fn best_fit(graph: &Graph) -> Option<Fit> {
    let mut degrees: Vec<usize> = graph
        .nodes()
        .iter()
        .map(|&n| graph.degree(n))
        .filter(|&d| d > 0)
        .collect();
    degrees.sort_unstable();

    let mut best: Option<Fit> = None;
    let mut start = 0;
    while start < degrees.len() {
        let x_min = degrees[start];
        let tail = &degrees[start..];
        start += tail.iter().take_while(|&&d| d == x_min).count();
        // At least two distinct values and 10 % of the data.
        if tail.len() < 2 || tail.len() < degrees.len() / 10 || tail[tail.len() - 1] == x_min {
            continue;
        }
        let sum_log: f64 = tail.iter().map(|&d| (d as f64).ln()).sum();
        // Golden-section search on the convex negative log-likelihood.
        let cost = |a: f64| tail.len() as f64 * zeta(a, x_min).ln() + a * sum_log;
        let (mut lo, mut hi) = (1.000_001, MAX_ALPHA);
        for _ in 0..60 {
            let a = hi - (hi - lo) * 0.618_033_988_749_895;
            let b = lo + (hi - lo) * 0.618_033_988_749_895;
            if cost(a) < cost(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        let alpha = (lo + hi) / 2.0;
        if alpha > MAX_ALPHA - 0.01 {
            continue;
        }
        let ks = ks_distance(tail, alpha, x_min);
        if best.as_ref().is_none_or(|b| ks < b.ks) {
            best = Some(Fit {
                alpha,
                x_min,
                ks,
                tail: tail.len(),
            });
        }
    }
    best
}

/// Hurwitz zeta: sum of `k^(-s)` for `k >= q`, by Euler-Maclaurin, `s > 1`.
fn zeta(s: f64, q: usize) -> f64 {
    let head: f64 = (q..q + 10).map(|k| (k as f64).powf(-s)).sum();
    let a = (q + 10) as f64;
    head + a.powf(1.0 - s) / (s - 1.0) + 0.5 * a.powf(-s) + s / 12.0 * a.powf(-s - 1.0)
        - s * (s + 1.0) * (s + 2.0) / 720.0 * a.powf(-s - 3.0)
}

/// Largest gap between the empirical and fitted CDFs. `tail` is sorted.
fn ks_distance(tail: &[usize], alpha: f64, x_min: usize) -> f64 {
    let all = zeta(alpha, x_min);
    let cdf_below = |d: usize| 1.0 - zeta(alpha, d) / all;
    let n = tail.len() as f64;
    let mut worst: f64 = 0.0;
    let mut i = 0;
    while i < tail.len() {
        let d = tail[i];
        worst = worst.max((i as f64 / n - cdf_below(d)).abs());
        while i < tail.len() && tail[i] == d {
            i += 1;
        }
        worst = worst.max((i as f64 / n - cdf_below(d + 1)).abs());
    }
    worst
}

/// A screen for heavy-tailed degrees, not a statistical test of scale-freeness.
/// True only if the fit has 2 < alpha < 4, at least 50 nodes in a tail spanning
/// a factor of 4 or more, and a KS distance below `1.36 / sqrt(tail)`.
pub fn is_scale_free(graph: &Graph) -> bool {
    let Some(fit) = best_fit(graph) else {
        return false;
    };
    let largest = graph
        .nodes()
        .iter()
        .map(|&n| graph.degree(n))
        .max()
        .unwrap_or(0);
    fit.alpha > 2.0
        && fit.alpha < 4.0
        && fit.tail >= 50
        && largest / fit.x_min >= 4
        && fit.ks <= 1.36 / (fit.tail as f64).sqrt()
}

/// Gini coefficient of the degree distribution (measure of inequality).
pub fn degree_gini(graph: &Graph) -> f64 {
    let mut degrees: Vec<f64> = graph
        .nodes()
        .iter()
        .map(|&n| graph.degree(n) as f64)
        .collect();
    if degrees.is_empty() {
        return 0.0;
    }
    degrees.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let n = degrees.len() as f64;
    let mean = degrees.iter().sum::<f64>() / n;
    if mean == 0.0 {
        return 0.0;
    }

    let mut sum_diff = 0.0;
    for i in 0..degrees.len() {
        for j in 0..degrees.len() {
            sum_diff += (degrees[i] - degrees[j]).abs();
        }
    }

    sum_diff / (2.0 * n * n * mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeta_and_ks_match_direct_sums() {
        for (s, q) in [(2.5, 1), (3.0, 4), (4.5, 2)] {
            let direct: f64 = (q..2_000_000).rev().map(|k| (k as f64).powf(-s)).sum();
            assert!((zeta(s, q) - direct).abs() < 1e-6, "{s} {q}");
            let tail = [q, q, q + 1, q + 3, q + 3, q + 9];
            let mut cdf = 0.0;
            let mut worst: f64 = 0.0;
            for k in q..q + 2000 {
                cdf += (k as f64).powf(-s) / direct;
                let emp = tail.iter().filter(|&&d| d <= k).count() as f64 / 6.0;
                worst = worst.max((emp - cdf).abs());
            }
            assert!((ks_distance(&tail, s, q) - worst).abs() < 1e-6);
        }
    }
}
