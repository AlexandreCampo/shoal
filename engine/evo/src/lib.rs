//! shoal-engine: the engine. Modules and supermodules (format 2) compiled to one network per robot (`graph`), read from a
//! library (`spec`), run on the simulator, and evolved (`evolve`).

pub mod evolve;
pub mod graph;
pub mod spec;
pub mod wiring;
pub mod imitate;
pub mod symmetry;
pub mod ties;
