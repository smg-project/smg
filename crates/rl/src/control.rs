/// An operator may label a wildcard bind host; the only host known reachable is the worker's own,
/// so use it, and a worker with no host (`ipc://`) keeps the label.
pub fn resolve_control_url(advertised: &str, worker_url: &str) -> String {
    let advertised = advertised.trim().trim_end_matches('/');
    let Some((scheme, rest)) = advertised.split_once("://") else {
        return advertised.to_string();
    };
    let (authority, path) = rest.split_once('/').map_or((rest, ""), |(a, p)| (a, p));
    let (host, port) = split_host_port(authority);
    if !is_wildcard_host(host) {
        return advertised.to_string();
    }
    let worker_host = worker_url
        .split_once("://")
        .map_or(worker_url, |(_, r)| r)
        .split('/')
        .next()
        .map(|authority| split_host_port(authority).0)
        .unwrap_or("");
    if worker_host.is_empty() {
        return advertised.to_string();
    }
    let mut out = format!("{scheme}://{worker_host}");
    if let Some(port) = port {
        out.push(':');
        out.push_str(port);
    }
    if !path.is_empty() {
        out.push('/');
        out.push_str(path);
    }
    out
}

fn is_wildcard_host(host: &str) -> bool {
    matches!(host, "" | "0.0.0.0" | "::" | "[::]")
}

/// `host:port` → (`host`, `Some(port)`), with IPv6 brackets kept on the host.
fn split_host_port(authority: &str) -> (&str, Option<&str>) {
    if let Some(end) = authority
        .strip_prefix('[')
        .and_then(|_| authority.find(']'))
    {
        let host = &authority[..=end];
        let port = authority[end + 1..].strip_prefix(':');
        return (host, port);
    }
    match authority.rsplit_once(':') {
        Some((host, port)) if !host.contains(':') => (host, Some(port)),
        _ => (authority, None),
    }
}

#[cfg(test)]
#[path = "../tests/unit/control/tests.rs"]
mod tests;
