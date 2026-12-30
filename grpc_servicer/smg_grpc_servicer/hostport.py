"""``host:port`` strings for grpc-python, with IPv6 literals in brackets.

grpc-core splits a ``host:port`` target at its last colon, so a bare IPv6
literal does not survive the join: ``::`` becomes ``:::50051`` (a bind that
fails with "Misformatted domain name") and ``::1`` becomes ``::1:50051`` (a
dial that never connects). Every Python servicer joins its listen address and
its warm-up target through these helpers, so ``--host ::`` and ``--host [::]``
both work, as they do for the gateway.
"""

from __future__ import annotations

import ipaddress
import socket

_LOOPBACK = {"0.0.0.0": "127.0.0.1", "::": "::1"}
_MAX_PORT_TEXT_LEN = 64


def bracket_if_ipv6(host: str) -> str:
    """Return ``host`` ready for a ``host:port`` join: an IPv6 literal in
    brackets; IPv4 addresses, hostnames and already-bracketed literals as
    they are."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def host_port(host: str, port: int) -> str:
    """``host:port`` with an IPv6 ``host`` bracketed."""
    return f"{bracket_if_ipv6(host)}:{port}"


def loopback_target(host: str, port: int) -> str:
    """The target to dial a server bound to ``host`` from the same machine:
    a wildcard bind is not routable as a destination, so it maps to the
    loopback address of its family; any other host is dialed as given."""
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    return host_port(_LOOPBACK.get(bare, bare), port)


def host_flags(host: str) -> tuple[bool, bool]:
    """Return ``(is_loopback, is_unspecified)`` for a bare IP literal or hostname."""
    if host == "*":
        return False, True
    if host.lower() == "localhost":
        return True, False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False, False
    return addr.is_loopback, addr.is_unspecified


def hostname_resolves_only_loopback(host: str) -> bool:
    """Return whether a non-literal hostname resolves solely to loopback/unspecified IPs.

    Catches Debian/Ubuntu ``/etc/hosts`` entries that map a machine's own
    hostname to ``127.0.1.1``. Returns ``False`` for IP literals, wildcards,
    or hostnames that cannot be resolved in the local environment.
    """
    if host == "*" or host.lower() == "localhost":
        return False
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return False
    resolved: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for _family, _socktype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved.append(ipaddress.ip_address(raw_ip))
        except ValueError:
            continue
    return bool(resolved) and all(addr.is_loopback or addr.is_unspecified for addr in resolved)


def overlaps_ipv4_loopback(host: str) -> bool:
    """Return whether a local bind on ``host`` can collide with ``127.0.0.1``."""
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    _, is_wildcard = host_flags(bare)
    if is_wildcard or bare.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(bare)
    except ValueError:
        try:
            infos = socket.getaddrinfo(bare, None)
        except (OSError, UnicodeError):
            return False
        for _family, _socktype, _proto, _canon, sockaddr in infos:
            raw_ip = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved = ipaddress.ip_address(raw_ip)
            except ValueError:
                continue
            if isinstance(resolved, ipaddress.IPv6Address) and resolved.ipv4_mapped is not None:
                resolved = resolved.ipv4_mapped
            if str(resolved) == "127.0.0.1":
                return True
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return str(addr) == "127.0.0.1"


def split_tcp_host_port(endpoint: str) -> tuple[str, str | None]:
    """Return ``(bare_host, port)`` for a ``tcp://`` endpoint (brackets stripped for IPv6)."""
    authority = endpoint[len("tcp://") :]
    if authority.startswith("["):
        end = authority.find("]")
        if end == -1:
            return authority, None
        rest = authority[end + 1 :]
        port = rest[1:] if rest.startswith(":") else None
        return authority[1:end], port
    if ":" in authority:
        host, port = authority.rsplit(":", 1)
        return host, port
    return authority, None


def parse_tcp_port(raw: str | None, *, allow_zero: bool = False) -> int | None:
    """Parse an ASCII decimal TCP port (1..65535, or 0..65535 when ``allow_zero``).

    Accepts zero-padded ports such as ``020000`` while bounding raw input length
    before ``int()`` so oversized digit strings never raise ``ValueError``.
    """
    if not raw or len(raw) > _MAX_PORT_TEXT_LEN or not (raw.isascii() and raw.isdigit()):
        return None
    stripped = raw.lstrip("0") or "0"
    if len(stripped) > 5:
        return None
    port = int(stripped)
    lower = 0 if allow_zero else 1
    return port if lower <= port <= 65535 else None
