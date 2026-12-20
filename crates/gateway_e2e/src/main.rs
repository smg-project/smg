use std::process::ExitCode;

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
