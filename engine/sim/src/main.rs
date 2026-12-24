//! shoal-sim: run controllers (parallel probabilistic state machines) on
//! scenarios, many seeds at once, one run per core.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = shoal_sim::cli::main_with(&args, None) {
        eprintln!("shoal-sim: {}", e);
        std::process::exit(2);
    }
}
