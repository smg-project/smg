#![no_main]

use grand_central_fuzz::{fuzz_target, run, shaped::Shaped};

fuzz_target!(|document: Shaped| run(document.0.as_bytes()));
