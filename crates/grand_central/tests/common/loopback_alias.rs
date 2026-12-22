use std::{
    io::ErrorKind,
    net::{IpAddr, TcpListener},
};

#[expect(
    clippy::print_stderr,
    reason = "a skip says so; the harness shows it under --nocapture"
)]
pub fn answers_or_skip(ip: IpAddr, test: &str) -> bool {
    let refused = TcpListener::bind((ip, 0)).err().map(|error| error.kind());
    let skip = skips(cfg!(target_os = "linux"), ip, refused);
    if skip {
        eprintln!(
            "{ip} is no address of this host: skipping {test}. \
             On macOS, `sudo ifconfig lo0 alias {ip} up` adds it."
        );
    }
    !skip
}

/// Only a missing address skips, and never a loopback one on Linux: the case runs and its own bind
/// fails, rather than passing unrun.
pub fn skips(on_linux: bool, ip: IpAddr, refused: Option<ErrorKind>) -> bool {
    refused == Some(ErrorKind::AddrNotAvailable) && !(on_linux && ip.is_loopback())
}
