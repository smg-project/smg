#![no_main]

use grand_central_fuzz::{fuzz_target, run, shaped, shaped::Shaped};

// The bases are read at the start: one that cannot be read fails the run, not its first input.
fuzz_target!(init: drop(shaped::bases()), |document: Shaped| run(document.0.as_bytes()));
