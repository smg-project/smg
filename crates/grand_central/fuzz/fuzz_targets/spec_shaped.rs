#![no_main]

use grand_central_fuzz::{fuzz_target, run, shaped};

fuzz_target!(|data: &[u8]| run(shaped::document(data).as_bytes()));
