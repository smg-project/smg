//! Ready backends of Kubernetes Services, read from their `EndpointSlice`s.
//!
//! A Service's endpoints are spread over any number of `EndpointSlice`s, each
//! labeled `kubernetes.io/service-name` with the Service it serves. The
//! EndpointSlice controller writes them for a Service with a selector; a
//! controller of its own, or an operator, writes them for a Service without
//! one, and those may carry IPv4, IPv6 or FQDN addresses. This module turns
//! every slice into the endpoints it admits and keeps them per Service:
//!
//! - an endpoint is ready unless its `conditions.ready` is `false` or its
//!   `conditions.terminating` is `true`: Kubernetes reads an absent condition
//!   as ready, and terminating endpoints are skipped even if a controller left
//!   `ready` unset. That includes endpoints reported as both ready and
//!   terminating, which the EndpointSlice controller writes for a Service
//!   with `publishNotReadyAddresses: true`: this store never routes to a
//!   terminating endpoint;
//! - each ready address pairs with each TCP port of its slice that states a
//!   number, one [`ResolvedEndpoint`] a pair; a slice with no port names no
//!   routable endpoint;
//! - an address must be of the slice's `addressType`, and a slice of any
//!   other type is skipped whole;
//! - a slice without a namespace, a name or the Service label is skipped,
//!   and a slice with a `deletionTimestamp` (held by a finalizer while it is
//!   deleted) is dropped as though its delete had already arrived.
//!
//! [`EndpointSliceStore`] keeps the result per `(namespace, service)`. Reads
//! take the current snapshot without a lock; writes, which come from one
//! watch, rebuild only the Services they touch and publish a new snapshot
//! that shares every untouched namespace and Service with the previous one.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use arc_swap::ArcSwap;
use futures::{Stream, StreamExt};
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::{
    api::Api,
    runtime::{
        watcher::{self, watcher, Event},
        WatchStreamExt,
    },
    Client,
};
use tokio::sync::watch;
use tracing::{debug, error, warn};

/// The label that names the Service an `EndpointSlice` serves.
pub const SERVICE_NAME_LABEL: &str = "kubernetes.io/service-name";

/// A Service, by namespace and name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceKey {
    pub namespace: String,
    pub name: String,
}

impl ServiceKey {
    pub fn new(namespace: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            name: name.into(),
        }
    }
}

impl fmt::Display for ServiceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.name)
    }
}

/// Where an endpoint is reached: an address, or a name to resolve.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EndpointAddress {
    Ip(IpAddr),
    /// A DNS name, lowercased and otherwise spelled as the slice spells it.
    /// An absolute name keeps its trailing dot, and `host.` and `host` stay
    /// distinct endpoints: the relative spelling is resolved through the
    /// resolver's search list, so the two may not name the same host.
    Fqdn(String),
}

impl fmt::Display for EndpointAddress {
    /// The host part of an authority: an IPv6 address in brackets.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ip(IpAddr::V6(ip)) => write!(f, "[{ip}]"),
            Self::Ip(IpAddr::V4(ip)) => write!(f, "{ip}"),
            Self::Fqdn(name) => f.write_str(name),
        }
    }
}

/// One ready address on one port of a Service.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResolvedEndpoint {
    pub address: EndpointAddress,
    pub port: u16,
    /// The port's name, which is the name of the Service port it backs.
    /// `None` for an unnamed port.
    pub port_name: Option<String>,
    /// The port's application protocol, as the slice states it.
    pub app_protocol: Option<String>,
    /// The name of the Pod behind the endpoint, when the slice names one.
    pub target_pod: Option<String>,
    /// The UID of the Pod behind the endpoint, when the slice names one. It
    /// tells a Pod recreated at the same address and name apart from the
    /// one it replaced.
    pub target_pod_uid: Option<String>,
}

impl ResolvedEndpoint {
    /// `host:port`, with an IPv6 host in brackets.
    pub fn authority(&self) -> String {
        format!("{}:{}", self.address, self.port)
    }

    /// The endpoint's URL under `scheme`, for example `http` or `grpc`.
    pub fn url(&self, scheme: &str) -> String {
        format!("{scheme}://{}", self.authority())
    }
}

/// The Service a slice serves, from its namespace and Service label.
pub fn service_key_of(slice: &EndpointSlice) -> Option<ServiceKey> {
    let namespace = slice.metadata.namespace.as_deref()?;
    let service = slice.metadata.labels.as_ref()?.get(SERVICE_NAME_LABEL)?;
    (!namespace.is_empty() && !service.is_empty()).then(|| ServiceKey::new(namespace, service))
}

/// The ready endpoints one slice admits, sorted and deduplicated.
pub fn resolve_endpoint_slice(slice: &EndpointSlice) -> Vec<ResolvedEndpoint> {
    let slice_name = slice.metadata.name.as_deref().unwrap_or_default();
    let parse: fn(&str) -> Option<EndpointAddress> = match slice.address_type.as_str() {
        "IPv4" => |raw| {
            raw.parse::<Ipv4Addr>()
                .ok()
                .map(|ip| EndpointAddress::Ip(ip.into()))
        },
        "IPv6" => |raw| {
            raw.parse::<Ipv6Addr>()
                .ok()
                .map(|ip| EndpointAddress::Ip(ip.into()))
        },
        // Keep the slice's spelling, trailing dot included: `host.` is
        // absolute, while `host` goes through the resolver's search list
        // (`ndots`), so the two may name different hosts.
        "FQDN" => |raw| is_fqdn(raw).then(|| EndpointAddress::Fqdn(raw.to_ascii_lowercase())),
        other => {
            debug!("EndpointSlice {slice_name} has address type {other:?}, skipping");
            return Vec::new();
        }
    };
    let ports: Vec<(u16, Option<String>, Option<String>)> = slice
        .ports
        .iter()
        .flatten()
        .filter(|port| port.protocol.as_deref().is_none_or(|p| p == "TCP"))
        .filter_map(|port| {
            let number = port
                .port
                .and_then(|n| u16::try_from(n).ok())
                .filter(|n| *n != 0)?;
            let name = port.name.clone().filter(|name| !name.is_empty());
            Some((number, name, port.app_protocol.clone()))
        })
        .collect();

    let mut resolved = BTreeSet::new();
    for endpoint in &slice.endpoints {
        if endpoint
            .conditions
            .as_ref()
            .is_some_and(|c| c.ready == Some(false) || c.terminating == Some(true))
        {
            continue;
        }
        let pod_ref = endpoint
            .target_ref
            .as_ref()
            .filter(|target| target.kind.as_deref() == Some("Pod"));
        let target_pod = pod_ref
            .and_then(|target| target.name.clone())
            .filter(|name| !name.is_empty());
        let target_pod_uid = pod_ref
            .and_then(|target| target.uid.clone())
            .filter(|uid| !uid.is_empty());
        for raw in &endpoint.addresses {
            let Some(address) = parse(raw) else {
                warn!(
                    "EndpointSlice {slice_name} lists {raw:?}, which is not of its address type {:?}",
                    slice.address_type
                );
                continue;
            };
            for (port, port_name, app_protocol) in &ports {
                resolved.insert(ResolvedEndpoint {
                    address: address.clone(),
                    port: *port,
                    port_name: port_name.clone(),
                    app_protocol: app_protocol.clone(),
                    target_pod: target_pod.clone(),
                    target_pod_uid: target_pod_uid.clone(),
                });
            }
        }
    }
    resolved.into_iter().collect()
}

/// Whether `name` is a DNS name an `FQDN` slice may carry: dot-separated
/// labels of letters, digits and hyphens, an optional trailing dot.
fn is_fqdn(name: &str) -> bool {
    let name = name.strip_suffix('.').unwrap_or(name);
    !name.is_empty()
        && name.len() <= 253
        && name.split('.').all(|label| {
            let bytes = label.as_bytes();
            !bytes.is_empty()
                && bytes.len() <= 63
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
                && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
                && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        })
}

/// Shared empty endpoint slice returned on misses so hot-path lookups allocate
/// nothing.
fn empty_endpoints() -> Arc<[ResolvedEndpoint]> {
    static EMPTY: OnceLock<Arc<[ResolvedEndpoint]>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

/// Ready endpoints of one Service, pre-indexed by port name for zero-allocation
/// request-path reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceEndpoints {
    all: Arc<[ResolvedEndpoint]>,
    unnamed_port: Arc<[ResolvedEndpoint]>,
    by_port: HashMap<String, Arc<[ResolvedEndpoint]>>,
}

impl ServiceEndpoints {
    fn from_merged(merged: BTreeSet<&ResolvedEndpoint>) -> Self {
        if merged.is_empty() {
            let empty = empty_endpoints();
            return Self {
                all: Arc::clone(&empty),
                unnamed_port: empty,
                by_port: HashMap::new(),
            };
        }
        let mut all_vec = Vec::with_capacity(merged.len());
        let mut unnamed_vec = Vec::new();
        let mut by_port_vecs: HashMap<String, Vec<ResolvedEndpoint>> = HashMap::new();
        for endpoint in merged {
            let ep = endpoint.clone();
            match &ep.port_name {
                Some(name) => {
                    by_port_vecs
                        .entry(name.clone())
                        .or_default()
                        .push(ep.clone());
                }
                None => {
                    unnamed_vec.push(ep.clone());
                }
            }
            all_vec.push(ep);
        }
        let unnamed_port = if unnamed_vec.is_empty() {
            empty_endpoints()
        } else {
            Arc::from(unnamed_vec)
        };
        let by_port = by_port_vecs
            .into_iter()
            .map(|(name, eps)| (name, Arc::from(eps)))
            .collect();
        Self {
            all: Arc::from(all_vec),
            unnamed_port,
            by_port,
        }
    }

    /// Whether the Service currently has no ready endpoints.
    pub fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    /// All ready endpoints of the Service across every TCP port, sorted.
    pub fn all(&self) -> &Arc<[ResolvedEndpoint]> {
        &self.all
    }

    /// The ready endpoints backing `port_name` (`None` or `Some("")` for the
    /// Service's unnamed port), without allocating.
    pub fn for_port(&self, port_name: Option<&str>) -> Arc<[ResolvedEndpoint]> {
        match port_name.filter(|name| !name.is_empty()) {
            Some(name) => self
                .by_port
                .get(name)
                .cloned()
                .unwrap_or_else(empty_endpoints),
            None => Arc::clone(&self.unnamed_port),
        }
    }
}

/// Every Service's ready endpoints, nested by `(namespace -> service name)` so
/// reads probe with `&str` without allocating.
///
/// Each namespace map and each Service sits behind an `Arc`, so publishing a
/// write copies only the outer map's `Arc`s and the one namespace it touches;
/// every other namespace and Service is shared with the previous snapshot.
pub type EndpointSnapshot = HashMap<String, Arc<NamespaceEndpoints>>;

/// The ready endpoints of every Service in one namespace, by Service name.
pub type NamespaceEndpoints = HashMap<String, Arc<ServiceEndpoints>>;

/// A slice, by namespace and name.
type SliceId = (String, String);

#[derive(Debug, Default)]
struct Slices {
    /// Each slice's Service and the endpoints it admits.
    slices: HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>,
    /// Secondary index from Service to its active slice IDs for O(service slices)
    /// incremental updates.
    by_service: HashMap<ServiceKey, HashSet<SliceId>>,
    /// Resolved slices staged during a watch's initial list or re-list, between
    /// `Init` and `InitDone`. `None` outside a list.
    listing: Option<HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>>,
}

impl Slices {
    /// Put a resolved slice into `slices` and `by_service`, returning the
    /// Services whose endpoints may have changed: its own, and the one it
    /// served before, if another.
    fn apply_resolved(
        &mut self,
        id: SliceId,
        entry: Option<(ServiceKey, Vec<ResolvedEndpoint>)>,
    ) -> Vec<ServiceKey> {
        let mut touched = Vec::new();
        if let Some((previous, _)) = self.slices.remove(&id) {
            remove_from_index(&mut self.by_service, &previous, &id);
            touched.push(previous);
        }
        if let Some((service, endpoints)) = entry {
            if !touched.contains(&service) {
                touched.push(service.clone());
            }
            self.by_service
                .entry(service.clone())
                .or_default()
                .insert(id.clone());
            self.slices.insert(id, (service, endpoints));
        }
        touched
    }

    /// Remove `id` from `slices` and `by_service`, returning its previous
    /// Service if it was present.
    fn delete_by_id(&mut self, id: &SliceId) -> Option<ServiceKey> {
        let (service, _) = self.slices.remove(id)?;
        remove_from_index(&mut self.by_service, &service, id);
        Some(service)
    }

    /// Replace every slice with a freshly staged map and rebuild `by_service`
    /// in linear time.
    fn replace_staged(&mut self, staged: HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>) {
        self.by_service.clear();
        for (id, (service, _)) in &staged {
            self.by_service
                .entry(service.clone())
                .or_default()
                .insert(id.clone());
        }
        self.slices = staged;
    }
}

fn remove_from_index(
    by_service: &mut HashMap<ServiceKey, HashSet<SliceId>>,
    service: &ServiceKey,
    id: &SliceId,
) {
    if let Some(ids) = by_service.get_mut(service) {
        ids.remove(id);
        if ids.is_empty() {
            by_service.remove(service);
        }
    }
}

/// The ready endpoints of every Service in view, kept from the Service's
/// `EndpointSlice`s.
#[derive(Debug)]
pub struct EndpointSliceStore {
    writer: Mutex<Slices>,
    snapshot: ArcSwap<EndpointSnapshot>,
    synced_tx: watch::Sender<bool>,
}

impl Default for EndpointSliceStore {
    fn default() -> Self {
        Self::new()
    }
}

impl EndpointSliceStore {
    pub fn new() -> Self {
        let (synced_tx, _synced_rx) = watch::channel(false);
        Self {
            writer: Mutex::new(Slices::default()),
            snapshot: ArcSwap::from_pointee(EndpointSnapshot::new()),
            synced_tx,
        }
    }

    /// Whether the store has completed its initial list (`InitDone`) or had a
    /// full snapshot loaded via [`Self::replace_all`].
    pub fn is_synced(&self) -> bool {
        *self.synced_tx.borrow()
    }

    /// Wait until [`Self::is_synced`] becomes `true`.
    pub async fn wait_until_synced(&self) {
        let mut rx = self.synced_tx.subscribe();
        let _ = rx.wait_for(|synced| *synced).await;
    }

    /// Every Service's endpoints as of the last write. Lock-free; the map
    /// does not change under the reader.
    pub fn snapshot(&self) -> Arc<EndpointSnapshot> {
        self.snapshot.load_full()
    }

    /// The ready endpoints of the Service `name` in `namespace`, sorted;
    /// empty when the Service has none or is not in view. Allocates nothing.
    pub fn endpoints(&self, namespace: &str, name: &str) -> Arc<[ResolvedEndpoint]> {
        self.snapshot
            .load()
            .get(namespace)
            .and_then(|ns| ns.get(name))
            .map(|svc| Arc::clone(&svc.all))
            .unwrap_or_else(empty_endpoints)
    }

    /// The ready endpoints of the Service that back its port `port_name`
    /// (`None` for the Service's one unnamed port). Allocates nothing.
    pub fn endpoints_for_port(
        &self,
        namespace: &str,
        name: &str,
        port_name: Option<&str>,
    ) -> Arc<[ResolvedEndpoint]> {
        self.snapshot
            .load()
            .get(namespace)
            .and_then(|ns| ns.get(name))
            .map(|svc| svc.for_port(port_name))
            .unwrap_or_else(empty_endpoints)
    }

    /// Take in a slice that was added or changed.
    pub fn apply(&self, slice: &EndpointSlice) {
        let Some(id) = slice_id_of(slice) else {
            debug!("EndpointSlice without a namespace or a name, skipping");
            return;
        };
        let entry = resolve_entry(&id, slice);
        let mut writer = self.lock();
        let touched = writer.apply_resolved(id, entry);
        self.publish(&writer, touched);
    }

    /// Drop a slice that was deleted.
    pub fn delete(&self, slice: &EndpointSlice) {
        let Some(id) = slice_id_of(slice) else {
            return;
        };
        let mut writer = self.lock();
        let touched = writer.delete_by_id(&id);
        self.publish(&writer, touched);
    }

    /// Replace every slice with `slices`, as a fresh list of the API does, and
    /// mark the store synced.
    pub fn replace_all<'a>(&self, slices: impl IntoIterator<Item = &'a EndpointSlice>) {
        let mut staged = HashMap::new();
        for slice in slices {
            stage_slice(&mut staged, slice);
        }
        let mut writer = self.lock();
        writer.replace_staged(staged);
        self.snapshot.store(Arc::new(build_all(&writer.slices)));
        self.mark_synced();
    }

    /// Take in one event of a watch on `EndpointSlice`s. The slices of an
    /// initial list (or a re-list) are resolved incrementally at `InitApply`
    /// and swapped into the store at `InitDone`, so a slice deleted while the
    /// watch was down is dropped then. An `InitDone` without a preceding `Init`
    /// is ignored as a no-op.
    pub fn apply_event(&self, event: Event<EndpointSlice>) {
        match event {
            Event::Apply(slice) => self.apply(&slice),
            Event::Delete(slice) => self.delete(&slice),
            Event::Init => self.lock().listing = Some(HashMap::new()),
            Event::InitApply(slice) => {
                let Some(id) = slice_id_of(&slice) else {
                    debug!("EndpointSlice without a namespace or a name, skipping");
                    return;
                };
                let entry = resolve_entry(&id, &slice);
                let mut writer = self.lock();
                let staging = writer.listing.get_or_insert_with(HashMap::new);
                match entry {
                    Some(resolved) => {
                        staging.insert(id, resolved);
                    }
                    None => {
                        staging.remove(&id);
                    }
                }
            }
            Event::InitDone => {
                let mut writer = self.lock();
                let Some(staged) = writer.listing.take() else {
                    debug!("Ignoring EndpointSlice InitDone without a preceding Init");
                    return;
                };
                writer.replace_staged(staged);
                self.snapshot.store(Arc::new(build_all(&writer.slices)));
                self.mark_synced();
            }
        }
    }

    fn mark_synced(&self) {
        self.synced_tx.send_if_modified(|synced| {
            if *synced {
                false
            } else {
                *synced = true;
                true
            }
        });
    }

    fn lock(&self) -> MutexGuard<'_, Slices> {
        // A panic under the lock leaves whole entries behind: each write
        // replaces an entry in one step, so the map is still sound.
        self.writer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Publish a snapshot in which the Services of `touched` are rebuilt.
    ///
    /// Copies the outer map (one `Arc` per namespace) and, through
    /// `Arc::make_mut`, only the namespaces of `touched`; every other
    /// namespace map and every untouched Service is shared, not copied.
    fn publish(&self, writer: &Slices, touched: impl IntoIterator<Item = ServiceKey>) {
        let mut touched = touched.into_iter().peekable();
        if touched.peek().is_none() {
            return;
        }
        let mut next: EndpointSnapshot = (**self.snapshot.load()).clone();
        for service in touched {
            let endpoints = build_service(&writer.slices, &writer.by_service, &service);
            if endpoints.is_empty() {
                let namespace_now_empty = match next.get_mut(&service.namespace) {
                    Some(ns) if ns.contains_key(&service.name) => {
                        let ns = Arc::make_mut(ns);
                        ns.remove(&service.name);
                        ns.is_empty()
                    }
                    _ => false,
                };
                if namespace_now_empty {
                    next.remove(&service.namespace);
                }
            } else {
                Arc::make_mut(next.entry(service.namespace).or_default())
                    .insert(service.name, Arc::new(endpoints));
            }
        }
        self.snapshot.store(Arc::new(next));
    }
}

fn slice_id_of(slice: &EndpointSlice) -> Option<SliceId> {
    let namespace = slice
        .metadata
        .namespace
        .as_deref()
        .filter(|s| !s.is_empty())?;
    let name = slice.metadata.name.as_deref().filter(|s| !s.is_empty())?;
    Some((namespace.to_string(), name.to_string()))
}

/// The Service a slice serves and its endpoints, or `None` when the store
/// should not hold the slice: it has no Service label, or it is being
/// deleted (a finalizer holds it with `deletionTimestamp` set).
fn resolve_entry(
    id: &SliceId,
    slice: &EndpointSlice,
) -> Option<(ServiceKey, Vec<ResolvedEndpoint>)> {
    if slice.metadata.deletion_timestamp.is_some() {
        debug!(
            "EndpointSlice {}/{} is being deleted, dropping its endpoints",
            id.0, id.1
        );
        return None;
    }
    match service_key_of(slice) {
        Some(service) => Some((service, resolve_endpoint_slice(slice))),
        None => {
            debug!(
                "EndpointSlice {}/{} has no {SERVICE_NAME_LABEL} label, skipping",
                id.0, id.1
            );
            None
        }
    }
}

fn stage_slice(
    target: &mut HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>,
    slice: &EndpointSlice,
) {
    let Some(id) = slice_id_of(slice) else {
        debug!("EndpointSlice without a namespace or a name, skipping");
        return;
    };
    match resolve_entry(&id, slice) {
        Some(entry) => {
            target.insert(id, entry);
        }
        None => {
            target.remove(&id);
        }
    }
}

/// The merged endpoints of every slice of `service`, sorted and deduplicated:
/// an endpoint moving between slices may sit in both for a moment.
fn build_service(
    slices: &HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>,
    by_service: &HashMap<ServiceKey, HashSet<SliceId>>,
    service: &ServiceKey,
) -> ServiceEndpoints {
    let merged: BTreeSet<&ResolvedEndpoint> = by_service
        .get(service)
        .into_iter()
        .flat_map(|ids| ids.iter())
        .filter_map(|id| slices.get(id))
        .flat_map(|(_, endpoints)| endpoints.iter())
        .collect();
    ServiceEndpoints::from_merged(merged)
}

/// Build the full snapshot in a single linear pass over all resolved slices.
fn build_all(slices: &HashMap<SliceId, (ServiceKey, Vec<ResolvedEndpoint>)>) -> EndpointSnapshot {
    let mut grouped: HashMap<&ServiceKey, BTreeSet<&ResolvedEndpoint>> = HashMap::new();
    for (service, endpoints) in slices.values() {
        if endpoints.is_empty() {
            continue;
        }
        grouped.entry(service).or_default().extend(endpoints.iter());
    }
    let mut namespaces: HashMap<String, NamespaceEndpoints> = HashMap::new();
    for (service, merged) in grouped {
        let resolved = ServiceEndpoints::from_merged(merged);
        if !resolved.is_empty() {
            namespaces
                .entry(service.namespace.clone())
                .or_default()
                .insert(service.name.clone(), Arc::new(resolved));
        }
    }
    namespaces
        .into_iter()
        .map(|(namespace, services)| (namespace, Arc::new(services)))
        .collect()
}

/// Watch the `EndpointSlice`s of `namespace` (every namespace when `None`)
/// that `config` selects, and keep `store` current until the watch ends. The
/// watch backs off and resumes on its own after an error.
pub async fn watch_endpoint_slices(
    client: Client,
    namespace: Option<&str>,
    config: watcher::Config,
    store: Arc<EndpointSliceStore>,
) {
    let api: Api<EndpointSlice> = match namespace {
        Some(namespace) => Api::namespaced(client, namespace),
        None => Api::all(client),
    };
    let stream = watcher(api, config)
        .modify(|slice| slice.metadata.managed_fields = None)
        .default_backoff();
    drive(stream, &store).await;
}

/// Feed every event of `events` to `store`, logging watcher errors and stream
/// termination at `error!`.
async fn drive(
    events: impl Stream<Item = Result<Event<EndpointSlice>, watcher::Error>>,
    store: &EndpointSliceStore,
) {
    let mut events = std::pin::pin!(events);
    while let Some(event) = events.next().await {
        match event {
            Ok(event) => store.apply_event(event),
            Err(error) => {
                error!("EndpointSlice watcher error (auto-retrying with backoff): {error}");
            }
        }
    }
    error!("EndpointSlice watcher stream ended; the store no longer receives updates");
}

#[cfg(test)]
#[path = "../tests/unit/endpoint_slice/tests.rs"]
mod tests;
