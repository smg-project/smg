//! Every hop's host is checked, and the checked addresses are pinned for the HTTP client's resolver
//! so a DNS answer cannot change between the check and the connect; behind an egress proxy the
//! proxy resolves the name again.

use std::{
    collections::{hash_map::Entry, HashMap, HashSet},
    hash::Hash,
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{Arc, Mutex, PoisonError},
};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use url::{Host, Url};

use crate::error::MediaConnectorError;

#[derive(Debug)]
pub(crate) struct MediaHostPolicy {
    allowed_domains: Option<HashSet<String>>,
    allow_private_hosts: bool,
}

/// A list left with no names is no allow-list (`None`), as the gateway's settings and its Python
/// parser already read an empty list.
pub fn effective_allowed_domains(allowed_domains: Option<&[String]>) -> Option<Vec<String>> {
    let mut domains: Vec<String> = allowed_domains?
        .iter()
        .map(|domain| domain.trim().to_ascii_lowercase())
        .filter(|domain| !domain.is_empty())
        .collect();
    domains.sort();
    domains.dedup();
    (!domains.is_empty()).then_some(domains)
}

impl MediaHostPolicy {
    pub(crate) fn new(allowed_domains: Option<Vec<String>>, allow_private_hosts: bool) -> Self {
        Self {
            allowed_domains: effective_allowed_domains(allowed_domains.as_deref())
                .map(|domains| domains.into_iter().collect::<HashSet<String>>()),
            allow_private_hosts,
        }
    }

    fn checks_addresses(&self) -> bool {
        !self.allow_private_hosts
    }

    fn check_name(&self, url: &Url) -> Result<String, MediaConnectorError> {
        let host = url
            .host_str()
            .map(str::to_ascii_lowercase)
            .ok_or_else(|| MediaConnectorError::InvalidUrl(url.to_string()))?;
        if let Some(allowed) = &self.allowed_domains {
            if !allowed.contains(&host) {
                return Err(MediaConnectorError::DisallowedDomain(host));
            }
        }
        Ok(host)
    }
}

fn check_address(host: &str, address: IpAddr) -> Result<(), MediaConnectorError> {
    match non_public_address_class(address) {
        Some(class) => Err(MediaConnectorError::DisallowedAddress {
            host: host.to_string(),
            address,
            class,
        }),
        None => Ok(()),
    }
}

pub(crate) fn non_public_address_class(address: IpAddr) -> Option<&'static str> {
    match address {
        IpAddr::V4(address) => ipv4_class(address),
        IpAddr::V6(address) => match embedded_ipv4(address) {
            Some(carried) => ipv4_class(carried),
            None => ipv6_class(address),
        },
    }
}

/// The rest of the local-use prefix yields none: the address alone does not say which layout is in
/// use, so its low 32 bits can spell any public address.
fn embedded_ipv4(address: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(mapped) = address.to_ipv4_mapped() {
        return Some(mapped);
    }
    let low_32 = |high: u16, low: u16| Ipv4Addr::from((u32::from(high) << 16) | u32::from(low));
    match address.segments() {
        [0, 0, 0, 0, 0, 0, 0, 0 | 1] => None,
        [0, 0, 0, 0, 0, 0, high, low] => Some(low_32(high, low)),
        [0x64, 0xff9b, 0, 0, 0, 0, high, low] => Some(low_32(high, low)),
        [0x64, 0xff9b, 1, 0, 0, 0, high, low] => Some(low_32(high, low)),
        [0x2002, high, low, ..] => Some(low_32(high, low)),
        _ => None,
    }
}

fn is_nat64_local_use_with_an_unreadable_layout(address: Ipv6Addr) -> bool {
    matches!(address.segments(), [0x64, 0xff9b, 1, ..]) && embedded_ipv4(address).is_none()
}

fn ipv4_class(address: Ipv4Addr) -> Option<&'static str> {
    let [first, second, third, _] = address.octets();
    if first == 0 {
        Some("unspecified")
    } else if address.is_loopback() {
        Some("loopback")
    } else if address.is_private() {
        Some("private")
    } else if address.is_link_local() {
        Some("link-local")
    } else if first == 100 && (64..128).contains(&second) {
        Some("shared address space")
    } else if first == 192 && second == 0 && third == 0 {
        Some("reserved")
    } else if first == 198 && (second == 18 || second == 19) {
        Some("benchmarking")
    } else if address.is_multicast() {
        Some("multicast")
    } else if address.is_broadcast() {
        Some("broadcast")
    } else if first >= 240 {
        Some("reserved")
    } else {
        None
    }
}

fn ipv6_class(address: Ipv6Addr) -> Option<&'static str> {
    if address.is_unspecified() {
        Some("unspecified")
    } else if address.is_loopback() {
        Some("loopback")
    } else if address.is_unique_local() {
        Some("unique local")
    } else if address.is_unicast_link_local() {
        Some("link-local")
    } else if address.is_multicast() {
        Some("multicast")
    } else if is_nat64_local_use_with_an_unreadable_layout(address) {
        Some("NAT64 local-use with an unreadable layout")
    } else {
        None
    }
}

#[derive(Debug, Default)]
pub(crate) struct MediaHostResolver {
    pins: Mutex<HashMap<String, Pin>>,
    answers: Mutex<HashMap<String, Vec<IpAddr>>>,
}

#[derive(Debug)]
struct Pin {
    addresses: Vec<IpAddr>,
    /// Fetches of the host in flight; the pin goes with the last of them.
    fetches: usize,
}

impl MediaHostResolver {
    /// The returned guard keeps the checked addresses pinned until the hop is over, so the client
    /// connects to what was checked.
    pub(crate) async fn admit(
        self: &Arc<Self>,
        policy: &MediaHostPolicy,
        url: &Url,
    ) -> Result<HostPin, MediaConnectorError> {
        let name = policy.check_name(url)?;
        if !policy.checks_addresses() {
            return Ok(HostPin { pinned: None });
        }
        match url.host() {
            Some(Host::Domain(domain)) => {
                let addresses = self.lookup(domain).await?;
                for &address in &addresses {
                    check_address(domain, address)?;
                }
                Ok(self.pin(domain, addresses))
            }
            Some(Host::Ipv4(address)) => {
                check_address(&name, IpAddr::V4(address))?;
                Ok(HostPin { pinned: None })
            }
            Some(Host::Ipv6(address)) => {
                check_address(&name, IpAddr::V6(address))?;
                Ok(HostPin { pinned: None })
            }
            None => Err(MediaConnectorError::InvalidUrl(url.to_string())),
        }
    }

    async fn lookup(&self, host: &str) -> Result<Vec<IpAddr>, MediaConnectorError> {
        let answered = self
            .answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(host)
            .cloned();
        match answered {
            Some(addresses) => Ok(addresses),
            None => resolve(host).await,
        }
    }

    #[cfg(test)]
    fn answer(&self, host: &str, addresses: Vec<IpAddr>) {
        self.answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(host.to_string(), addresses);
    }

    fn pin(self: &Arc<Self>, host: &str, addresses: Vec<IpAddr>) -> HostPin {
        let mut pins = self.pins.lock().unwrap_or_else(PoisonError::into_inner);
        match pins.entry(host.to_string()) {
            Entry::Occupied(mut entry) => {
                let pin = entry.get_mut();
                pin.addresses = addresses;
                pin.fetches += 1;
            }
            Entry::Vacant(entry) => {
                entry.insert(Pin {
                    addresses,
                    fetches: 1,
                });
            }
        }
        HostPin {
            pinned: Some((Arc::clone(self), host.to_string())),
        }
    }

    fn unpin(&self, host: &str) {
        let mut pins = self.pins.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pin) = pins.get_mut(host) {
            pin.fetches = pin.fetches.saturating_sub(1);
            if pin.fetches == 0 {
                pins.remove(host);
            }
        }
    }

    fn pinned(&self, host: &str) -> Option<Vec<IpAddr>> {
        self.pins
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(host)
            .map(|pin| pin.addresses.clone())
    }
}

impl Resolve for MediaHostResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let pinned = self.pinned(name.as_str());
        Box::pin(async move {
            let addresses: Vec<SocketAddr> = match pinned {
                Some(addresses) => addresses
                    .into_iter()
                    .map(|address| SocketAddr::new(address, 0))
                    .collect(),
                None => tokio::net::lookup_host((name.as_str(), 0)).await?.collect(),
            };
            Ok(Box::new(addresses.into_iter()) as Addrs)
        })
    }
}

#[derive(Debug)]
pub(crate) struct HostPin {
    pinned: Option<(Arc<MediaHostResolver>, String)>,
}

impl Drop for HostPin {
    fn drop(&mut self) {
        if let Some((resolver, host)) = self.pinned.take() {
            resolver.unpin(&host);
        }
    }
}

async fn resolve(host: &str) -> Result<Vec<IpAddr>, MediaConnectorError> {
    let answer = tokio::net::lookup_host((host, 0))
        .await
        .map_err(|source| unresolvable(host, source))?;
    let addresses = each_once(answer.map(|address| address.ip()));
    if addresses.is_empty() {
        return Err(unresolvable(
            host,
            io::Error::new(io::ErrorKind::NotFound, "the name has no address"),
        ));
    }
    Ok(addresses)
}

const SCAN_LIMIT: usize = 32;

fn each_once<T: Copy + Eq + Hash>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut kept: Vec<T> = Vec::new();
    let mut seen: Option<HashSet<T>> = None;
    for item in items {
        let is_new = if kept.len() < SCAN_LIMIT {
            !kept.contains(&item)
        } else {
            seen.get_or_insert_with(|| kept.iter().copied().collect())
                .insert(item)
        };
        if is_new {
            kept.push(item);
        }
    }
    kept
}

fn unresolvable(host: &str, source: io::Error) -> MediaConnectorError {
    MediaConnectorError::UnresolvableHost {
        host: host.to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, hash::Hasher, str::FromStr};

    use super::*;

    fn ip(text: &str) -> IpAddr {
        IpAddr::from_str(text).expect("an address")
    }

    #[test]
    fn non_public_addresses_are_classified_and_public_ones_pass() {
        for (address, class) in [
            ("127.0.0.1", "loopback"),
            ("127.255.255.254", "loopback"),
            ("::1", "loopback"),
            ("10.0.0.5", "private"),
            ("172.16.0.1", "private"),
            ("172.31.255.255", "private"),
            ("192.168.1.1", "private"),
            ("fd12:3456::1", "unique local"),
            ("fc00::1", "unique local"),
            ("169.254.169.254", "link-local"),
            ("fe80::1", "link-local"),
            ("100.64.0.1", "shared address space"),
            ("100.127.255.255", "shared address space"),
            ("0.0.0.0", "unspecified"),
            ("0.1.2.3", "unspecified"),
            ("::", "unspecified"),
            ("224.0.0.1", "multicast"),
            ("ff02::1", "multicast"),
            ("255.255.255.255", "broadcast"),
            ("192.0.0.1", "reserved"),
            ("192.0.0.255", "reserved"),
            ("198.18.0.1", "benchmarking"),
            ("198.19.255.255", "benchmarking"),
            ("240.0.0.1", "reserved"),
            ("255.255.255.254", "reserved"),
            ("::ffff:127.0.0.1", "loopback"),
            ("::ffff:10.1.2.3", "private"),
            ("::10.1.2.3", "private"),
            ("64:ff9b::a9fe:a9fe", "link-local"),
            ("64:ff9b::7f00:1", "loopback"),
            ("64:ff9b:1::a00:5", "private"),
            (
                "64:ff9b:1:1:a:0:100:0",
                "NAT64 local-use with an unreadable layout",
            ),
            (
                "64:ff9b:1:1:7f:0:100:0",
                "NAT64 local-use with an unreadable layout",
            ),
            (
                "64:ff9b:1:a01::5db8:d822",
                "NAT64 local-use with an unreadable layout",
            ),
            (
                "64:ff9b:1:1:5d:b8d8:2200:0",
                "NAT64 local-use with an unreadable layout",
            ),
            (
                "64:ff9b:1:abcd::c0a8:101",
                "NAT64 local-use with an unreadable layout",
            ),
            ("2002:a00:5::", "private"),
            ("2002:7f00:1::1", "loopback"),
            ("2002:a9fe:a9fe::", "link-local"),
        ] {
            assert_eq!(
                non_public_address_class(ip(address)),
                Some(class),
                "{address}"
            );
        }
        for address in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "100.63.255.255",
            "100.128.0.0",
            "172.15.255.255",
            "172.32.0.0",
            "2606:4700::1111",
            "::ffff:8.8.8.8",
            "::5db8:d822",
            "64:ff9b::5db8:d822",
            "64:ff9b:1::5db8:d822",
            "2002:5db8:d822::1",
            "192.0.1.0",
            "198.17.255.255",
            "198.20.0.0",
            "223.255.255.255",
        ] {
            assert_eq!(non_public_address_class(ip(address)), None, "{address}");
        }
    }

    #[tokio::test]
    async fn the_allow_list_and_the_address_policy_each_refuse_their_own() {
        let resolver = Arc::new(MediaHostResolver::default());
        let listed = MediaHostPolicy::new(Some(vec!["Media.Example".to_string()]), true);
        let url = Url::parse("http://media.example/a.png").expect("url");
        // A listed name whose address is public cannot be resolved here, so
        // the name check is observed through an unlisted one.
        let other = Url::parse("http://other.example/a.png").expect("url");
        assert!(matches!(
            resolver.admit(&listed, &other).await,
            Err(MediaConnectorError::DisallowedDomain(host)) if host == "other.example"
        ));
        let literal = Url::parse("http://127.0.0.1:8080/a.png").expect("url");
        assert!(matches!(
            resolver.admit(&listed, &literal).await,
            Err(MediaConnectorError::DisallowedDomain(host)) if host == "127.0.0.1"
        ));
        drop(url);

        let any = MediaHostPolicy::new(None, false);
        let error = resolver
            .admit(&any, &literal)
            .await
            .expect_err("loopback is refused");
        assert!(
            matches!(
                &error,
                MediaConnectorError::DisallowedAddress { host, address, class }
                    if host == "127.0.0.1" && *address == ip("127.0.0.1") && *class == "loopback"
            ),
            "{error}"
        );
        let mapped = Url::parse("http://[::ffff:10.0.0.9]/a.png").expect("url");
        assert!(matches!(
            resolver.admit(&any, &mapped).await,
            Err(MediaConnectorError::DisallowedAddress {
                class: "private",
                ..
            })
        ));
        let allowed = MediaHostPolicy::new(None, true);
        let pin = resolver
            .admit(&allowed, &literal)
            .await
            .expect("private hosts allowed");
        assert!(pin.pinned.is_none(), "a literal needs no pin");
    }

    #[tokio::test]
    async fn a_resolved_name_is_judged_and_pinned_for_the_client() {
        let resolver = Arc::new(MediaHostResolver::default());
        let any = MediaHostPolicy::new(None, false);
        let url = Url::parse("http://localhost:8080/a.png").expect("url");
        let error = resolver
            .admit(&any, &url)
            .await
            .expect_err("localhost resolves to loopback");
        assert!(
            matches!(
                &error,
                MediaConnectorError::DisallowedAddress { host, class: "loopback", .. }
                    if host == "localhost"
            ),
            "{error}"
        );

        let checked = vec![
            ip("93.184.216.34"),
            ip("2606:2800:21f:cb07:6820:80da:af6b:8b2c"),
        ];
        let pin = resolver.pin("media.example", checked.clone());
        let name = Name::from_str("media.example").expect("a name");
        let pinned: Vec<SocketAddr> = resolver.resolve(name).await.expect("pinned").collect();
        assert_eq!(
            pinned.iter().map(SocketAddr::ip).collect::<Vec<_>>(),
            checked
        );
        assert!(pinned.iter().all(|address| address.port() == 0));
        assert_eq!(resolver.pinned("media.example"), Some(checked.clone()));
        drop(pin);
        assert!(
            resolver.pinned("media.example").is_none(),
            "released with the hop"
        );

        let first = resolver.pin("media.example", checked.clone());
        let second = resolver.pin("media.example", checked);
        drop(first);
        assert!(resolver.pinned("media.example").is_some());
        drop(second);
        assert!(resolver.pinned("media.example").is_none());
    }

    #[tokio::test]
    async fn a_name_is_admitted_without_a_lookup_when_private_hosts_are_allowed() {
        let resolver = Arc::new(MediaHostResolver::default());
        // A label over 63 characters: no resolver answers it, wherever the
        // test runs, so a lookup here would fail.
        let host = format!("{}.invalid", "a".repeat(64));
        let url = Url::parse(&format!("http://{host}/a.png")).expect("url");

        let strict = MediaHostPolicy::new(None, false);
        let error = resolver
            .admit(&strict, &url)
            .await
            .expect_err("judged by address: the lookup fails");
        assert!(
            matches!(&error, MediaConnectorError::UnresolvableHost { host: named, .. } if named == &host),
            "{error}"
        );

        let open = MediaHostPolicy::new(None, true);
        let pin = resolver
            .admit(&open, &url)
            .await
            .expect("admitted by name alone");
        assert!(pin.pinned.is_none(), "nothing was resolved, nothing to pin");
        assert!(resolver.pinned(&host).is_none());

        let listed = MediaHostPolicy::new(Some(vec!["media.example".to_string()]), true);
        assert!(matches!(
            resolver.admit(&listed, &url).await,
            Err(MediaConnectorError::DisallowedDomain(named)) if named == host
        ));
    }

    #[tokio::test]
    async fn a_public_name_is_admitted_and_its_checked_addresses_pinned() {
        let resolver = Arc::new(MediaHostResolver::default());
        let strict = MediaHostPolicy::new(None, false);
        let checked = vec![
            ip("93.184.216.34"),
            ip("2606:2800:21f:cb07:6820:80da:af6b:8b2c"),
        ];
        resolver.answer("media.example", checked.clone());
        let url = Url::parse("http://media.example/a.png").expect("url");
        let pin = resolver
            .admit(&strict, &url)
            .await
            .expect("a public name is admitted");
        assert_eq!(resolver.pinned("media.example"), Some(checked.clone()));
        let name = Name::from_str("media.example").expect("a name");
        let pinned: Vec<SocketAddr> = resolver.resolve(name).await.expect("pinned").collect();
        assert_eq!(
            pinned.iter().map(SocketAddr::ip).collect::<Vec<_>>(),
            checked
        );
        drop(pin);
        assert!(
            resolver.pinned("media.example").is_none(),
            "released with the hop"
        );

        resolver.answer("mixed.example", vec![ip("93.184.216.34"), ip("10.0.0.5")]);
        let url = Url::parse("http://mixed.example/a.png").expect("url");
        let error = resolver
            .admit(&strict, &url)
            .await
            .expect_err("judged on every address");
        assert!(
            matches!(
                &error,
                MediaConnectorError::DisallowedAddress { host, class: "private", .. }
                    if host == "mixed.example"
            ),
            "{error}"
        );
        assert!(resolver.pinned("mixed.example").is_none());
    }

    #[test]
    fn the_effective_allow_list_is_the_one_logged_and_enforced() {
        let spelled: Vec<String> = [" Media.Example", "", "cdn.example", "cdn.example ", "  "]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(
            effective_allowed_domains(Some(&spelled)),
            Some(vec!["cdn.example".to_string(), "media.example".to_string()])
        );
        let blank: Vec<String> = vec![" ".to_string(), String::new()];
        assert_eq!(effective_allowed_domains(Some(&blank)), None);
        assert_eq!(effective_allowed_domains(Some(&[])), None);
        assert_eq!(effective_allowed_domains(None), None);
        let policy = MediaHostPolicy::new(Some(spelled), false);
        assert_eq!(
            policy.allowed_domains,
            Some(HashSet::from([
                "cdn.example".to_string(),
                "media.example".to_string()
            ]))
        );
    }

    #[tokio::test]
    async fn allow_list_entries_are_trimmed_and_empty_ones_dropped() {
        let resolver = Arc::new(MediaHostResolver::default());
        let listed = MediaHostPolicy::new(
            Some(vec![
                "media.example".to_string(),
                " cdn.example".to_string(),
                String::new(),
                "  ".to_string(),
            ]),
            true,
        );
        for host in ["media.example", "cdn.example", "CDN.example"] {
            let url = Url::parse(&format!("http://{host}/a.png")).expect("url");
            resolver
                .admit(&listed, &url)
                .await
                .unwrap_or_else(|error| panic!("{host}: {error}"));
        }
        let url = Url::parse("http://other.example/a.png").expect("url");
        assert!(matches!(
            resolver.admit(&listed, &url).await,
            Err(MediaConnectorError::DisallowedDomain(named)) if named == "other.example"
        ));

        for blank in [
            vec![],
            vec![String::new()],
            vec![" ".to_string(), String::new()],
        ] {
            let unlisted = MediaHostPolicy::new(Some(blank.clone()), true);
            assert!(
                unlisted.allowed_domains.is_none(),
                "{blank:?} names no host: no allow-list"
            );
            resolver
                .admit(&unlisted, &url)
                .await
                .unwrap_or_else(|error| panic!("{blank:?}: {error}"));
        }
    }

    #[tokio::test]
    async fn an_unresolvable_name_is_reported_as_such() {
        let host = format!("{}.invalid", "a".repeat(64));
        let error = resolve(&host).await.expect_err("unresolvable");
        assert!(
            matches!(&error, MediaConnectorError::UnresolvableHost { host: named, .. } if named == &host),
            "{error}"
        );
    }

    #[test]
    fn each_address_of_an_answer_is_kept_once_in_the_order_first_seen() {
        let mixed = [
            "2001:db8::1",
            "192.0.2.1",
            "2001:db8::1",
            "192.0.2.7",
            "192.0.2.1",
        ]
        .map(ip);
        assert_eq!(
            each_once(mixed),
            ["2001:db8::1", "192.0.2.1", "192.0.2.7"].map(ip)
        );

        let many: Vec<IpAddr> = (0..=u8::MAX)
            .map(|last| IpAddr::from([192, 0, 2, last]))
            .collect();
        assert!(many.len() > SCAN_LIMIT);
        assert_eq!(each_once(many.iter().chain(&many).copied()), many);
    }

    thread_local! {
        static COMPARES: Cell<u64> = const { Cell::new(0) };
    }

    #[derive(Clone, Copy)]
    struct Counted(u32);

    impl PartialEq for Counted {
        fn eq(&self, other: &Self) -> bool {
            COMPARES.set(COMPARES.get() + 1);
            self.0 == other.0
        }
    }

    impl Eq for Counted {}

    impl Hash for Counted {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.0.hash(state);
        }
    }

    fn counted(keys: impl IntoIterator<Item = u32>) -> (Vec<u32>, u64) {
        COMPARES.set(0);
        let kept = each_once(keys.into_iter().map(Counted));
        let compares = COMPARES.get();
        (kept.into_iter().map(|key| key.0).collect(), compares)
    }

    #[test]
    fn a_short_answer_is_told_by_a_scan_of_the_kept_keys() {
        let (kept, compares) = counted([7, 9, 7, 4, 9]);
        assert_eq!(kept, [7, 9, 4]);
        // None for the first 7, one for 9, one to find 7 again, two for 4, two to find 9 again.
        assert_eq!(compares, 6);
    }

    #[test]
    fn a_long_answer_is_told_in_a_linear_count_of_compares() {
        const KEYS: u32 = 4096;
        let (kept, compares) = counted((0..KEYS).chain(0..KEYS));
        assert_eq!(kept, (0..KEYS).collect::<Vec<_>>());
        let handed_in = 2 * u64::from(KEYS);
        assert!(
            compares <= 4 * handed_in,
            "{compares} compares for {handed_in} keys"
        );
    }
}
