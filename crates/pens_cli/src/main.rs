use clap::Parser;
use std:: path::PathBuf;
use pens_core::Graph;
use pens_core::create_graph;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Cli {
  #[arg(short = 'i', long = "input")]
  input: PathBuf,

  #[arg(short = 'o', long = "output")]
  output: PathBuf,
  
  #[arg(short = 't', long = "threads", default_value_t = 4)]
  threads: usize,
}

fn main() {
  let args = Cli::parse();

  let input_path: PathBuf = args.input;
  let output_path: PathBuf = args.output;
  let threads: usize = args.threads;


}