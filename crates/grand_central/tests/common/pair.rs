use std::{
    io::{self, ErrorKind},
    net::{IpAddr, Ipv4Addr, TcpListener},
    sync::atomic::{AtomicUsize, Ordering},
};

/// These numbers lie below the range the host hands to a bind of port `0`, so no other bind can be
/// handed a pair's number.
pub fn ports(ip: IpAddr) -> impl Iterator<Item = u16> {
    const SPAN: u16 = 4096;
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let low = std::fs::read_to_string("/proc/sys/net/ipv4/ip_local_port_range")
        .ok()
        .and_then(|range| range.split_whitespace().next()?.parse::<u16>().ok())
        .filter(|low| *low > 3 * SPAN)
        .unwrap_or(32_768);
    let leads = ip == IpAddr::V4(Ipv4Addr::LOCALHOST);
    let base = low - if leads { 2 * SPAN } else { SPAN };
    let spread = std::process::id().wrapping_mul(0x9E37_79B1) >> 20;
    let start = usize::try_from(spread).unwrap_or(0);
    (0..SPAN).map(move |_| {
        let drawn = start.wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed)) % usize::from(SPAN);
        base + u16::try_from(drawn).unwrap_or(0)
    })
}

pub fn free(ip: IpAddr, port: u16) -> io::Result<bool> {
    match TcpListener::bind((ip, port)) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::AddrInUse => Ok(false),
        Err(error) => Err(error),
    }
}
