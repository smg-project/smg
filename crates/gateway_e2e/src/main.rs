//! `gateway-e2e`: runs the end-to-end cells of the policy spec (see the
//! crate's README and `lib.rs`). It runs on Unix only.

use std::process::ExitCode;

/// The exit code of a run that could not be made: no measurement of the
/// cells. A run that was made ends with the code its outcomes give.
const NO_RUN: u8 = 2;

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
    ExitCode::from(NO_RUN)
}
