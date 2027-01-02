#![no_main]

use grand_central_fuzz::fuzz_target;

fuzz_target!(|data: &[u8]| grand_central_fuzz::run(data));
