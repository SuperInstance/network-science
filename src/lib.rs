//! # network-science
//!
//! A comprehensive network science library implementing models, centrality measures,
//! community detection, epidemic spreading, and social network analysis.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

pub mod agent_network;
pub mod assortativity;
pub mod centrality;
pub mod community;
pub mod degree_distribution;
pub mod epidemic;
pub mod graph;
pub mod models;
pub mod resilience;
pub mod small_world;

pub use agent_network::{AgentNetwork, AgentNetworkAnalyzer};
pub use assortativity::{degree_assortativity, mixing_matrix};
pub use centrality::{
    betweenness_centrality, closeness_centrality, degree_centrality, eigenvector_centrality,
    pagerank,
};
pub use community::{label_propagation, louvain};
pub use degree_distribution::{degree_histogram, is_scale_free, power_law_fit};
pub use epidemic::{epidemic_threshold, sir_model, sis_model};
pub use graph::{DirectedGraph, Graph};
pub use models::{barabasi_albert, erdos_renyi, watts_strogatz};
pub use resilience::{edge_percolation, node_percolation, targeted_attack};
pub use small_world::{average_path_length, clustering_coefficient, small_world_coefficient};
// Re-export Agent struct for convenience
pub use agent_network::Agent;
