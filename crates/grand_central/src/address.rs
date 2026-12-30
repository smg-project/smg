/// The marker the gateway writes for an address it cannot parse.
pub(crate) const UNPARSABLE: &str = "<unparsable address>";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Address<'a> {
    /// The scheme through its `://`; empty where the address has none.
    pub(crate) scheme: &'a str,
    pub(crate) userinfo: bool,
    pub(crate) host: &'a str,
    pub(crate) tail: &'a str,
}

/// `None` for an address with an `@` past the authority's end: a userinfo holding a raw `/`, `?` or
/// `#` reads like a path or query holding an `@`.
pub(crate) fn split(address: &str) -> Option<Address<'_>> {
    let start = address
        .split_once("://")
        .filter(|(scheme, _)| is_scheme(scheme))
        .map_or(0, |(scheme, _)| scheme.len() + "://".len());
    let (scheme, rest) = address.split_at(start);
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    if tail.contains('@') {
        return None;
    }
    let (userinfo, host) = authority
        .rsplit_once('@')
        .map_or((false, authority), |(_userinfo, host)| (true, host));
    Some(Address {
        scheme,
        userinfo,
        host,
        tail,
    })
}

fn is_scheme(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}
