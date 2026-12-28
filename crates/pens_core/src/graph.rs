

struct Node {
  embedding: Vec<usize>, // Embedding ESM2: 480 dimensões, fp16.
  accession: String,
  family: String,
}

pub struct Graph {
  nodes: Vec<Node>,
}

pub fn add_node(embedding: Vec<usize>, accession: String, family: String) {
  
}

pub fn add_edge() {
  
}

pub fn create_graph() {
  
}