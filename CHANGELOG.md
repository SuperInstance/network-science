# Changelog

## 0.2.0

- Modularity now counts all same-community pairs; betweenness is no longer doubled.
- Louvain compares against staying put and merges communities.
- Power-law fit uses the exact discrete likelihood and a correct KS distance.
- `is_scale_free` is much stricter.
- Small-world coefficient uses ln n / ln k; NaN where undefined.
- Eigenvector centrality converges on bipartite graphs; PageRank keeps total rank.
- Fixed: CCDF is P(K >= k), mixing matrix sums to 1, one-node largest component,
  critical threshold below zero, `steps = 0` and `n = 0` panics.
- `watts_strogatz` returns an empty graph for impossible `k` instead of panicking.
- Loading an inconsistent saved graph is an error.
- `node_percolation` reports the real starting fraction, which is below 1 for a disconnected graph.
- Licence field now says MIT, as the LICENSE file does.
