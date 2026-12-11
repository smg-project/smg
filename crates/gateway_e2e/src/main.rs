//! `gateway-e2e`: runs the end-to-end cells of the policy spec (see the
//! crate's README and `lib.rs`). It runs on Unix only.

use std::process::ExitCode;

#[cfg(unix)]
mod cli;

#[cfg(unix)]
fn main() -> ExitCode {
    cli::main()
}

#[cfg(not(unix))]
#[expect(
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]
fn main() -> ExitCode {
    eprintln!("gateway-e2e runs on Unix only");
    ExitCode::FAILURE
}
