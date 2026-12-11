//! Whether this host answers a pair's second loopback address, included by
//! path in each test binary that starts a standby there. Linux answers all
//! of `127.0.0.0/8`; macOS answers `127.0.0.2` only once an alias is made.

use std::{
    io::ErrorKind,
    net::{IpAddr, TcpListener},
};

/// Whether `ip` is an address of this host. Where it is not, says on stderr
/// that `test` is skipped and how to make it one. A bind refused for another
/// reason counts as answered: the case's own bind then fails with it.
#[expect(
    clippy::print_stderr,
    reason = "a skip says so; the harness shows it under --nocapture"
)]
pub fn answers_or_skip(ip: IpAddr, test: &str) -> bool {
    let absent =
        TcpListener::bind((ip, 0)).is_err_and(|error| error.kind() == ErrorKind::AddrNotAvailable);
    if absent {
        eprintln!(
            "{ip} is no address of this host: skipping {test}. \
             On macOS, `sudo ifconfig lo0 alias {ip} up` adds it."
        );
    }
    !absent
}

#[test]
fn the_first_loopback_address_answers() {
    assert!(answers_or_skip(
        IpAddr::from([127, 0, 0, 1]),
        "the_first_loopback_address_answers"
    ));
}

#[test]
fn an_address_no_interface_holds_is_skipped() {
    // 192.0.2.0/24 is reserved for documentation: no host holds it.
    assert!(!answers_or_skip(
        IpAddr::from([192, 0, 2, 1]),
        "an_address_no_interface_holds_is_skipped"
    ));
}
