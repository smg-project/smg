//! Whether this host answers a pair's second loopback address, included by
//! path in each test binary that starts a standby there. Linux answers all
//! of `127.0.0.0/8`; macOS answers `127.0.0.2` only once an alias is made.

use std::{
    io::ErrorKind,
    net::{IpAddr, TcpListener},
};

/// Whether a case that binds `ip` runs here ([`skips`]). Where it skips,
/// says on stderr that `test` is skipped and how to add `ip`.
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

/// Whether a case that binds `ip` skips, given the error of a probe bind
/// there, if any. Only a missing address skips, and never a loopback one on
/// Linux: the case runs and its own bind fails, rather than passing unrun.
pub fn skips(on_linux: bool, ip: IpAddr, refused: Option<ErrorKind>) -> bool {
    refused == Some(ErrorKind::AddrNotAvailable) && !(on_linux && ip.is_loopback())
}
