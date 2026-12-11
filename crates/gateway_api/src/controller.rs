//! The Kubernetes controller: watches the Gateway API and Inference
//! Extension resources, recompiles the gateway's state on each change, and,
//! on the leader replica, writes the status the compiler computed.
//!
//! Every replica runs the controller and serves from its own compiled
//! state; only status writes wait on [`Leadership`]. The controller needs
//! `get`, `list` and `watch` on `gatewayclasses`, `gateways`, `httproutes`
//! and `inferencepools`, on `referencegrants` when watching every namespace,
//! and on `namespaces` when
//! [`GatewayControllerConfig::watch_namespace_labels`] is set, and `patch`
//! on their `status` subresources.
//!
//! No state is published until every watch has listed once, so a replica
//! never serves a half-read cluster. Until then
//! [`GatewaySnapshotHandle::version`] is 0, so a host can use a non-zero
//! version as its readiness signal. A watch that cannot list (a missing
//! CRD, or RBAC without `list`) keeps the version at 0 and logs a warning
//! naming its resource `kind`.
//!
//! A new state is published before its status is written, and status writes
//! never hold up the control loop: a pass of status patches runs beside the
//! watches, one patch at a time, each bounded by a timeout. At most one pass
//! is in flight; a recompile during a pass is followed by a fresh pass once
//! it ends, and shutdown cancels it. A failed pass is retried with
//! exponential backoff, capped at the resync period.

use std::{
    collections::hash_map::DefaultHasher,
    fmt::Debug,
    future::{self, Future},
    hash::{Hash, Hasher},
    sync::Arc,
    time::Duration,
};

use futures::{
    future::BoxFuture,
    stream::{self, BoxStream, Stream},
    FutureExt, StreamExt,
};
use k8s_openapi::{
    api::core::v1::{ConfigMap, Namespace, Secret},
    apimachinery::pkg::apis::meta::v1::Time,
    jiff::Timestamp,
};
use kube::{
    api::{Api, Patch, PatchParams},
    runtime::{
        reflector::{self, ObjectRef, Store},
        watcher, WatchStreamExt,
    },
    Client, Resource, ResourceExt,
};
use serde::{de::DeserializeOwned, Serialize};
use tokio::time::{sleep_until, Instant, MissedTickBehavior};
use tracing::{debug, info, warn};

use crate::{
    compiler::{
        compile,
        tls::{config_map_ca_bytes, secret_bytes},
        CompiledGatewayState, CompilerConfig, GatewayInputs,
    },
    crds::{BackendTLSPolicy, Gateway, GatewayClass, HTTPRoute, InferencePool, ReferenceGrant},
    snapshot::{snapshot_channel, GatewaySnapshotHandle, GatewaySnapshotPublisher, Leadership},
    status, ObjectKey,
};

/// The settings of the controller.
#[derive(Clone, Debug)]
pub struct GatewayControllerConfig {
    /// The compiler's settings, including the controller name.
    pub compiler: CompilerConfig,
    /// The namespace to watch Gateways, HTTPRoutes and InferencePools in;
    /// every namespace when unset. GatewayClasses are cluster-scoped. When
    /// set, `ReferenceGrant`s are not watched and every cross-namespace
    /// reference is refused (`RefNotPermitted`), since the target of such a
    /// reference lies outside the watched namespace.
    pub namespace: Option<String>,
    /// Optional target Gateway served by this instance (`--gateway-name`).
    /// When set, only that Gateway is compiled into the data plane and only
    /// route/pool parent status entries targeting that Gateway are owned by
    /// this status writer, keeping entries written by other SMG instances
    /// sharing `controller_name` intact.
    pub gateway: Option<ObjectKey>,
    /// Whether to watch Namespaces, for listeners that admit routes by
    /// namespace selector. Without it such listeners admit no route from
    /// another namespace.
    pub watch_namespace_labels: bool,
    /// Whether to watch `BackendTLSPolicy` resources and patch their status
    /// when leading (opt-in so minimal RBAC deployments do not hit 403s).
    pub watch_backend_tls_policies: bool,
    /// Whether to watch `Secret` resources for listener certificates, Gateway
    /// backend client certificates, and `BackendTLSPolicy` CA refs (opt-in for
    /// RBAC safety). Automatically enables `compiler.require_secret_objects`.
    /// Note this reflects every Secret in scope into memory, so prefer a
    /// namespace-scoped controller in clusters with many unrelated Secrets.
    pub watch_tls_secrets: bool,
    /// Whether to watch `ConfigMap` resources for `BackendTLSPolicy` and
    /// `Gateway.spec.tls.frontend` CA refs (opt-in for RBAC safety).
    /// Automatically enables `compiler.config_maps_watched`; without it a
    /// ConfigMap CA ref reports that ConfigMaps are not watched (and its
    /// listener/targets fail closed).
    pub watch_config_maps: bool,
    /// How long to wait after a change for more before recompiling.
    pub debounce: Duration,
    /// How often to recompile and rewrite status regardless of changes, so
    /// a replica that gains leadership writes status within this period.
    /// Also the longest wait between retries of a failing status write.
    pub resync_period: Duration,
}

impl GatewayControllerConfig {
    /// Returns the effective [`CompilerConfig`] after applying the
    /// controller's watch flags.
    pub(crate) fn effective_compiler_config(&self) -> CompilerConfig {
        let mut compiler = self.compiler.clone();
        compiler.require_secret_objects |= self.watch_tls_secrets;
        compiler.config_maps_watched = self.watch_config_maps;
        compiler.backend_tls_policies_watched = self.watch_backend_tls_policies;
        compiler
    }
}

impl Default for GatewayControllerConfig {
    fn default() -> Self {
        Self {
            compiler: CompilerConfig::default(),
            namespace: None,
            gateway: None,
            watch_namespace_labels: false,
            watch_backend_tls_policies: false,
            watch_tls_secrets: false,
            watch_config_maps: false,
            debounce: Duration::from_millis(200),
            resync_period: Duration::from_secs(30),
        }
    }
}

/// What a watch reports to the control loop.
#[derive(Debug)]
enum Change {
    /// The watch at this index finished a full list.
    Listed(usize),
    /// An object was added, changed or deleted.
    Changed,
}

fn watch_stream<K>(
    index: usize,
    api: Api<K>,
    writer: reflector::store::Writer<K>,
) -> BoxStream<'static, Change>
where
    K: Resource + Clone + DeserializeOwned + Debug + Send + Sync + 'static,
    K::DynamicType: Default + Eq + Hash + Clone + Send + Sync,
{
    let kind = K::kind(&Default::default()).into_owned();
    reflector::reflector(writer, watcher(api, watcher::Config::default()))
        .default_backoff()
        .filter_map(move |event| {
            let change = match event {
                Ok(watcher::Event::InitDone) => Some(Change::Listed(index)),
                Ok(watcher::Event::Apply(_) | watcher::Event::Delete(_)) => Some(Change::Changed),
                Ok(watcher::Event::Init | watcher::Event::InitApply(_)) => None,
                Err(e) => {
                    warn!(
                        kind = %kind,
                        error = %e,
                        "gateway API watch failed (retrying with backoff)"
                    );
                    None
                }
            };
            future::ready(change)
        })
        .boxed()
}

/// The reflector stores the controller compiles from.
struct Stores {
    classes: Store<GatewayClass>,
    gateways: Store<Gateway>,
    routes: Store<HTTPRoute>,
    pools: Store<InferencePool>,
    grants: Store<ReferenceGrant>,
    backend_tls_policies: Option<Store<BackendTLSPolicy>>,
    secrets: Option<Store<Secret>>,
    config_maps: Option<Store<ConfigMap>>,
    namespaces: Option<Store<Namespace>>,
}

impl Stores {
    fn inputs(&self, target_gateway: Option<&ObjectKey>) -> GatewayInputs {
        let namespace_labels = self
            .namespaces
            .iter()
            .flat_map(Store::state)
            .map(|ns| (ns.name_any(), ns.labels().clone()))
            .collect();
        let gateways = self
            .gateways
            .state()
            .into_iter()
            .filter(|g| {
                target_gateway.is_none_or(|t| {
                    g.namespace().as_deref() == Some(t.namespace.as_str()) && g.name_any() == t.name
                })
            })
            .collect();
        GatewayInputs {
            gateway_classes: self.classes.state(),
            gateways,
            http_routes: self.routes.state(),
            inference_pools: self.pools.state(),
            reference_grants: self.grants.state(),
            backend_tls_policies: self
                .backend_tls_policies
                .as_ref()
                .map(Store::state)
                .unwrap_or_default(),
            secrets: self.secrets.as_ref().map(Store::state).unwrap_or_default(),
            config_maps: self
                .config_maps
                .as_ref()
                .map(Store::state)
                .unwrap_or_default(),
            namespace_labels,
        }
    }
}

/// A digest of what the compiled state depends on: each custom resource's
/// identity and generation (the API server bumps a custom resource's
/// `generation` on every change outside `metadata`, `ReferenceGrant`
/// included), each `Secret`'s and `ConfigMap`'s identity and TLS content (not
/// its `resourceVersion`, so unrelated writes do not republish), and namespace
/// labels.
/// Status writes change none of these, so they do not republish the state.
pub fn inputs_fingerprint(inputs: &GatewayInputs) -> u64 {
    fn add<K: Resource>(hasher: &mut DefaultHasher, tag: u8, objects: &[Arc<K>]) {
        let mut ids: Vec<_> = objects
            .iter()
            .map(|o| {
                let meta = o.meta();
                (
                    meta.namespace.clone(),
                    meta.name.clone(),
                    meta.uid.clone(),
                    meta.generation,
                )
            })
            .collect();
        ids.sort();
        (tag, ids).hash(hasher);
    }
    let mut hasher = DefaultHasher::new();
    add(&mut hasher, 0, &inputs.gateway_classes);
    add(&mut hasher, 1, &inputs.gateways);
    add(&mut hasher, 2, &inputs.http_routes);
    add(&mut hasher, 3, &inputs.inference_pools);
    add(&mut hasher, 4, &inputs.reference_grants);
    add(&mut hasher, 5, &inputs.backend_tls_policies);
    let mut secret_keys: Vec<_> = inputs
        .secrets
        .iter()
        .map(|s| {
            let meta = s.meta();
            let mut content = blake3::Hasher::new();
            for key in ["tls.crt", "tls.key", "ca.crt"] {
                if let Some(bytes) = secret_bytes(s, key) {
                    content.update(key.as_bytes());
                    content.update(&(bytes.len() as u64).to_le_bytes());
                    content.update(&bytes);
                }
            }
            (
                meta.namespace.clone(),
                meta.name.clone(),
                meta.uid.clone(),
                *content.finalize().as_bytes(),
            )
        })
        .collect();
    secret_keys.sort();
    (6u8, secret_keys).hash(&mut hasher);
    let mut cm_keys: Vec<_> = inputs
        .config_maps
        .iter()
        .map(|cm| {
            let meta = cm.meta();
            let ca_hash = config_map_ca_bytes(cm).map(|b| *blake3::hash(&b).as_bytes());
            (
                meta.namespace.clone(),
                meta.name.clone(),
                meta.uid.clone(),
                ca_hash,
            )
        })
        .collect();
    cm_keys.sort();
    (7u8, cm_keys).hash(&mut hasher);
    inputs.namespace_labels.hash(&mut hasher);
    hasher.finish()
}

/// The first backoff after a failed status pass, doubled on each further
/// failure, so `debounce == 0` cannot spin against the API server.
const MIN_RETRY_DELAY: Duration = Duration::from_secs(1);

/// How long one status patch may take before it counts as failed, so a
/// stalled API server cannot hold a status pass open indefinitely.
const STATUS_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// The control loop's timers.
#[derive(Clone, Copy, Debug)]
struct Timing {
    debounce: Duration,
    resync_period: Duration,
    write_timeout: Duration,
    min_retry_delay: Duration,
}

impl Timing {
    /// The wait before retrying after `failures` consecutive failed status
    /// passes: `min_retry_delay * 2^(failures - 1)`, capped at the resync
    /// period (but never below `min_retry_delay`).
    fn retry_delay(&self, failures: u32) -> Duration {
        let cap = self.resync_period.max(self.min_retry_delay);
        self.min_retry_delay
            .saturating_mul(2u32.saturating_pow(failures.saturating_sub(1)))
            .min(cap)
    }
}

/// The body of a status merge patch.
#[derive(Debug, Serialize)]
struct StatusPatch<S> {
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<PatchMetadata>,
    status: S,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PatchMetadata {
    resource_version: String,
}

/// A merge patch of `object`'s status, conditional on the version read so a
/// concurrent write is retried from fresh state rather than overwritten.
fn status_patch<K: Resource, S>(object: &K, status: S) -> StatusPatch<S> {
    StatusPatch {
        metadata: object
            .resource_version()
            .map(|resource_version| PatchMetadata { resource_version }),
        status,
    }
}

/// One planned status write: the object it is for, and its request, which
/// is sent only when the write's turn in a pass comes.
struct StatusWrite {
    kind: String,
    name: String,
    request: BoxFuture<'static, kube::Result<()>>,
}

impl StatusWrite {
    fn patch<K, S>(api: Api<K>, object: &K, status: S) -> Self
    where
        K: Resource + Clone + DeserializeOwned + Debug + Send + 'static,
        K::DynamicType: Default,
        S: Serialize + Debug + Send + Sync + 'static,
    {
        let name = object.name_any();
        let patch = Patch::Merge(status_patch(object, status));
        let target = name.clone();
        Self {
            kind: K::kind(&Default::default()).into_owned(),
            name,
            request: async move {
                api.patch_status(&target, &PatchParams::default(), &patch)
                    .await
                    .map(|_| ())
            }
            .boxed(),
        }
    }
}

/// Send `writes` one at a time, each bounded by `timeout`, while this
/// replica leads. Returns whether every write succeeded; a pass cut short
/// by lost leadership counts as a success, as nothing is left to retry.
async fn run_status_pass(
    writes: Vec<StatusWrite>,
    leadership: Arc<dyn Leadership>,
    timeout: Duration,
) -> bool {
    let mut ok = true;
    for StatusWrite {
        kind,
        name,
        request,
    } in writes
    {
        if !leadership.is_leader() {
            return true;
        }
        match tokio::time::timeout(timeout, request).await {
            Ok(Ok(())) => debug!(kind = %kind, name = %name, "wrote status"),
            Ok(Err(kube::Error::Api(e))) if e.is_conflict() => {
                ok = false;
                debug!(
                    kind = %kind,
                    name = %name,
                    "status write conflicted with a newer version; retrying from fresh state"
                );
            }
            Ok(Err(e)) => {
                ok = false;
                warn!(kind = %kind, name = %name, error = %e, "failed to write status");
            }
            Err(_) => {
                ok = false;
                warn!(kind = %kind, name = %name, ?timeout, "status write timed out");
            }
        }
    }
    ok
}

/// What one reconcile did.
struct Reconciled {
    /// Whether the inputs changed since the last compile, so a new state
    /// was published.
    changed: bool,
    /// The status writes to start a pass with; empty unless asked to plan.
    writes: Vec<StatusWrite>,
}

/// The outcome of the status pass in flight, or never when there is none.
async fn pass_finished(pass: &mut Option<BoxFuture<'static, bool>>) -> bool {
    match pass {
        Some(pass) => pass.await,
        None => future::pending().await,
    }
}

/// The control loop. It applies watch events, and once each of the
/// `watches` has listed, calls `reconcile` after each debounced change, each
/// resync tick and each status retry. `reconcile(true)` returns the status
/// writes to start a pass with; `reconcile(false)` is called while a pass is
/// in flight or backing off, and must not plan any. Either reports whether
/// the inputs changed. The pass runs beside the watches until it ends or
/// `shutdown` completes, which drops it.
async fn drive<E, R>(
    mut events: E,
    watches: usize,
    timing: Timing,
    leadership: Arc<dyn Leadership>,
    mut reconcile: R,
    shutdown: impl Future<Output = ()>,
) where
    E: Stream<Item = Change> + Unpin,
    R: FnMut(bool) -> Reconciled,
{
    let mut listed = vec![false; watches];
    let period = timing.resync_period.max(Duration::from_millis(1));
    // The first pass follows the initial list after `debounce`, so the first
    // resync is a full period later.
    let mut resync = tokio::time::interval_at(Instant::now() + period, period);
    resync.set_missed_tick_behavior(MissedTickBehavior::Delay);
    // When the debounced recompile after the latest changes is due.
    let mut pending: Option<Instant> = None;
    // The status pass in flight; at most one runs at a time.
    let mut pass: Option<BoxFuture<'static, bool>> = None;
    // Whether the inputs changed on the leader while a pass was in flight or
    // backing off, so a fresh pass is owed once it ends. A status-only event,
    // such as the echo of the pass's own writes, changes no input and owes
    // nothing.
    let mut rewrite = false;
    // Consecutive failed passes, and when the next one may start.
    let mut failures: u32 = 0;
    let mut retry_at: Option<Instant> = None;
    tokio::pin!(shutdown);

    loop {
        let ready = listed.iter().all(|l| *l);
        let debounce_deadline = pending.unwrap_or_else(Instant::now);
        let retry_deadline = retry_at.unwrap_or_else(Instant::now);
        let mut due = false;
        tokio::select! {
            () = &mut shutdown => break,
            event = events.next() => match event {
                Some(change) => {
                    if let Change::Listed(index) = change {
                        if let Some(listed) = listed.get_mut(index) {
                            *listed = true;
                        }
                    }
                    pending.get_or_insert_with(|| Instant::now() + timing.debounce);
                }
                None => {
                    warn!("gateway API watches ended; the compiled state is no longer updated");
                    break;
                }
            },
            ok = pass_finished(&mut pass), if pass.is_some() => {
                pass = None;
                if ok {
                    failures = 0;
                    if rewrite {
                        pending.get_or_insert_with(|| Instant::now() + timing.debounce);
                    }
                } else {
                    failures = failures.saturating_add(1);
                    let delay = timing.retry_delay(failures);
                    retry_at = Some(Instant::now() + delay);
                    debug!(failures, ?delay, "status pass failed; retrying after backoff");
                }
                rewrite = false;
            }
            () = sleep_until(debounce_deadline), if ready && pending.is_some() => due = true,
            () = sleep_until(retry_deadline), if ready && retry_at.is_some() => {
                retry_at = None;
                due = true;
            }
            _ = resync.tick(), if ready => due = true,
        }
        if !due {
            continue;
        }
        // Every reconcile covers the changes seen so far, and pushes the next
        // resync a full period out so it cannot follow straight after with
        // stores that have not yet seen this pass's writes.
        pending = None;
        resync.reset();
        let idle = pass.is_none() && retry_at.is_none();
        let Reconciled { changed, writes } = reconcile(idle);
        if idle {
            // This pass plans from the latest stores, so it covers any change
            // a recompile during the last pass or backoff owed one for.
            rewrite = false;
            if writes.is_empty() {
                failures = 0;
            } else {
                pass =
                    Some(run_status_pass(writes, leadership.clone(), timing.write_timeout).boxed());
            }
        } else if changed && leadership.is_leader() {
            rewrite = true;
        }
    }
    if pass.is_some() {
        debug!("cancelling the status pass in flight");
    }
}

/// The controller. Build it with [`GatewayController::new`] and drive it
/// with [`GatewayController::run`].
pub struct GatewayController {
    client: Client,
    config: GatewayControllerConfig,
    leadership: Arc<dyn Leadership>,
    publisher: GatewaySnapshotPublisher,
}

impl GatewayController {
    /// A controller and the handle its compiled state is read through.
    pub fn new(
        client: Client,
        config: GatewayControllerConfig,
        leadership: Arc<dyn Leadership>,
    ) -> (Self, GatewaySnapshotHandle) {
        if let (Some(watch_ns), Some(target)) = (&config.namespace, &config.gateway) {
            if watch_ns != &target.namespace {
                warn!(
                    watch_namespace = %watch_ns,
                    target_gateway = %target,
                    "controller namespace filter excludes target Gateway; no listeners will be served"
                );
            }
        }
        let (publisher, handle) = snapshot_channel();
        (
            Self {
                client,
                config,
                leadership,
                publisher,
            },
            handle,
        )
    }

    fn scoped<K>(&self) -> Api<K>
    where
        K: Resource<Scope = k8s_openapi::NamespaceResourceScope>,
        K::DynamicType: Default,
    {
        match &self.config.namespace {
            Some(ns) => Api::namespaced(self.client.clone(), ns),
            None => Api::all(self.client.clone()),
        }
    }

    /// Watch, compile and write status until `shutdown` completes.
    pub async fn run(self, shutdown: impl Future<Output = ()>) {
        let (classes, class_writer) = reflector::store();
        let (gateways, gateway_writer) = reflector::store();
        let (routes, route_writer) = reflector::store();
        let (pools, pool_writer) = reflector::store();
        let (grants, grant_writer) = reflector::store();
        let mut watches = vec![
            watch_stream(
                0,
                Api::<GatewayClass>::all(self.client.clone()),
                class_writer,
            ),
            watch_stream(1, self.scoped::<Gateway>(), gateway_writer),
            watch_stream(2, self.scoped::<HTTPRoute>(), route_writer),
            watch_stream(3, self.scoped::<InferencePool>(), pool_writer),
        ];
        // A grant lives in its target's namespace, and when scoped every
        // referrer and target share the one watched namespace, so no grant
        // could ever authorize anything: skip the watch (and its RBAC) and
        // leave the store empty.
        if self.config.namespace.is_none() {
            watches.push(watch_stream(
                watches.len(),
                Api::<ReferenceGrant>::all(self.client.clone()),
                grant_writer,
            ));
        } else {
            drop(grant_writer);
        }
        let backend_tls_policies = self.config.watch_backend_tls_policies.then(|| {
            let (store, writer) = reflector::store();
            watches.push(watch_stream(
                watches.len(),
                self.scoped::<BackendTLSPolicy>(),
                writer,
            ));
            store
        });
        let secrets = self.config.watch_tls_secrets.then(|| {
            let (store, writer) = reflector::store();
            watches.push(watch_stream(watches.len(), self.scoped::<Secret>(), writer));
            store
        });
        let config_maps = self.config.watch_config_maps.then(|| {
            let (store, writer) = reflector::store();
            watches.push(watch_stream(
                watches.len(),
                self.scoped::<ConfigMap>(),
                writer,
            ));
            store
        });
        let namespaces = self.config.watch_namespace_labels.then(|| {
            let (store, writer) = reflector::store();
            watches.push(watch_stream(
                watches.len(),
                Api::<Namespace>::all(self.client.clone()),
                writer,
            ));
            store
        });
        let stores = Stores {
            classes,
            gateways,
            routes,
            pools,
            grants,
            backend_tls_policies,
            secrets,
            config_maps,
            namespaces,
        };
        let watch_count = watches.len();
        let timing = Timing {
            debounce: self.config.debounce,
            resync_period: self.config.resync_period,
            write_timeout: STATUS_WRITE_TIMEOUT,
            min_retry_delay: MIN_RETRY_DELAY,
        };
        let mut fingerprint: Option<u64> = None;
        info!(
            "gateway API controller {} started",
            self.config.compiler.controller_name
        );
        drive(
            stream::select_all(watches),
            watch_count,
            timing,
            self.leadership.clone(),
            |plan| self.reconcile(&stores, &mut fingerprint, plan),
            shutdown,
        )
        .await;
        info!("gateway API controller stopped");
    }

    /// Recompile when the result would be used, publish when the inputs
    /// changed, and, when `plan` and leading, return the status writes the
    /// compiled state calls for, read from the same view of the stores.
    fn reconcile(&self, stores: &Stores, fingerprint: &mut Option<u64>, plan: bool) -> Reconciled {
        let inputs = stores.inputs(self.config.gateway.as_ref());
        let digest = inputs_fingerprint(&inputs);
        let changed = *fingerprint != Some(digest);
        let write = plan && self.leadership.is_leader();
        let writes = if changed || write {
            self.compile_and_plan(stores, &inputs, fingerprint, digest, changed, write)
        } else {
            // A status-only event or a resync with nothing to publish or
            // write, as on every follower: skip the compile.
            Vec::new()
        };
        Reconciled { changed, writes }
    }

    fn compile_and_plan(
        &self,
        stores: &Stores,
        inputs: &GatewayInputs,
        fingerprint: &mut Option<u64>,
        digest: u64,
        changed: bool,
        write: bool,
    ) -> Vec<StatusWrite> {
        let compiler = self.config.effective_compiler_config();
        let state = Arc::new(compile(&compiler, inputs, &Time(Timestamp::now())));
        if changed {
            *fingerprint = Some(digest);
            let version = self.publisher.publish(state.clone());
            if let Some(target) = &self.config.gateway {
                if inputs.gateways.is_empty() {
                    warn!(
                        version,
                        target_gateway = %target,
                        "target Gateway not found in store; serving no listeners"
                    );
                }
            }
            info!(
                version,
                listeners = state.routes.listeners().len(),
                pools = state.inference_pools.len(),
                "gateway API state compiled"
            );
        }
        if !write {
            return Vec::new();
        }
        self.plan_status_writes(stores, &state)
    }

    fn plan_status_writes(
        &self,
        stores: &Stores,
        state: &CompiledGatewayState,
    ) -> Vec<StatusWrite> {
        let controller = self.config.compiler.controller_name.as_str();
        let mut writes = Vec::new();

        for (name, desired) in &state.status.gateway_classes {
            let Some(class) = stores.classes.get(&ObjectRef::new(name)) else {
                continue;
            };
            if let Some(update) = status::gateway_class_status(class.status.as_ref(), desired) {
                writes.push(StatusWrite::patch(
                    Api::<GatewayClass>::all(self.client.clone()),
                    &*class,
                    update,
                ));
            }
        }
        for (key, desired) in &state.status.gateways {
            let Some(gateway) = stores
                .gateways
                .get(&ObjectRef::new(&key.name).within(&key.namespace))
            else {
                continue;
            };
            if let Some(update) = status::gateway_status(gateway.status.as_ref(), desired) {
                writes.push(StatusWrite::patch(
                    Api::<Gateway>::namespaced(self.client.clone(), &key.namespace),
                    &*gateway,
                    update,
                ));
            }
        }
        let target_gateway = self.config.gateway.as_ref();
        for route in stores.routes.state() {
            let key = ObjectKey::new(route.namespace().unwrap_or_default(), route.name_any());
            let desired = state
                .status
                .http_routes
                .get(&key)
                .map_or(&[][..], Vec::as_slice);
            if let Some(update) = status::http_route_status(
                route.status.as_ref(),
                controller,
                &key.namespace,
                target_gateway,
                desired,
            ) {
                writes.push(StatusWrite::patch(
                    Api::<HTTPRoute>::namespaced(self.client.clone(), &key.namespace),
                    &*route,
                    update,
                ));
            }
        }
        for pool in stores.pools.state() {
            let key = ObjectKey::new(pool.namespace().unwrap_or_default(), pool.name_any());
            let desired = state
                .status
                .inference_pools
                .get(&key)
                .map_or(&[][..], Vec::as_slice);
            if let Some(update) = status::inference_pool_status(
                pool.status.as_ref(),
                controller,
                &key.namespace,
                target_gateway,
                desired,
            ) {
                writes.push(StatusWrite::patch(
                    Api::<InferencePool>::namespaced(self.client.clone(), &key.namespace),
                    &*pool,
                    update,
                ));
            }
        }
        let watch_namespace = self.config.namespace.as_deref();
        for policy in stores.backend_tls_policies.iter().flat_map(Store::state) {
            let key = ObjectKey::new(policy.namespace().unwrap_or_default(), policy.name_any());
            let desired = state
                .status
                .backend_tls_policies
                .get(&key)
                .map_or(&[][..], Vec::as_slice);
            let merge = status::backend_tls_policy_status(
                policy.status.as_ref(),
                controller,
                &key.namespace,
                watch_namespace,
                target_gateway,
                desired,
            );
            if !merge.overflowed_ancestors.is_empty() {
                warn!(
                    policy = %key,
                    limit = crate::compiler::MAX_POLICY_STATUS_ANCESTORS,
                    overflowed = merge.overflowed_ancestors.len(),
                    "BackendTLSPolicy reached the ancestor status limit; excess Gateway ancestor statuses could not be written"
                );
            }
            if let Some(update) = merge.status {
                writes.push(StatusWrite::patch(
                    Api::<BackendTLSPolicy>::namespaced(self.client.clone(), &key.namespace),
                    &*policy,
                    update,
                ));
            }
        }
        writes
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicBool, Ordering},
    };

    use kube::core::Status;
    use tokio::{
        sync::{mpsc, oneshot},
        time::timeout,
    };

    use super::*;
    use crate::snapshot::AlwaysLeader;

    fn class(name: &str, generation: i64) -> Arc<GatewayClass> {
        let mut class = GatewayClass::new(name, Default::default());
        class.metadata.generation = Some(generation);
        Arc::new(class)
    }

    #[test]
    fn fingerprint_follows_generation_not_status() {
        let mut inputs = GatewayInputs {
            gateway_classes: vec![class("a", 1)],
            ..Default::default()
        };
        let first = inputs_fingerprint(&inputs);
        let mut with_status = (*inputs.gateway_classes[0]).clone();
        with_status.status = Some(Default::default());
        with_status.metadata.resource_version = Some("42".to_owned());
        inputs.gateway_classes = vec![Arc::new(with_status)];
        assert_eq!(inputs_fingerprint(&inputs), first);
        inputs.gateway_classes = vec![class("a", 2)];
        assert_ne!(inputs_fingerprint(&inputs), first);
        inputs
            .namespace_labels
            .insert("ns".to_owned(), BTreeMap::new());
        assert_ne!(inputs_fingerprint(&inputs), first);
    }

    fn timing(min_retry_delay: Duration, resync_period: Duration) -> Timing {
        Timing {
            debounce: Duration::from_millis(1),
            resync_period,
            write_timeout: Duration::from_secs(3600),
            min_retry_delay,
        }
    }

    #[test]
    fn retry_delay_doubles_up_to_the_resync_period() {
        let t = timing(MIN_RETRY_DELAY, Duration::from_secs(30));
        let delays: Vec<u64> = [0, 1, 2, 3, 5, 6, 100, u32::MAX]
            .into_iter()
            .map(|n| t.retry_delay(n).as_secs())
            .collect();
        assert_eq!(delays, vec![1, 1, 2, 4, 16, 30, 30, 30]);
        // A resync period shorter than the floor does not lower it.
        assert_eq!(
            timing(MIN_RETRY_DELAY, Duration::ZERO).retry_delay(4),
            MIN_RETRY_DELAY
        );
    }

    #[test]
    fn status_patch_is_conditional_on_the_version_read() {
        let mut object = (*class("a", 1)).clone();
        let body = |o: &GatewayClass| {
            serde_json::to_value(status_patch(o, serde_json::json!({ "x": 1 }))).unwrap()
        };
        assert_eq!(body(&object), serde_json::json!({ "status": { "x": 1 } }));
        object.metadata.resource_version = Some("7".to_owned());
        assert_eq!(
            body(&object),
            serde_json::json!({ "metadata": { "resourceVersion": "7" }, "status": { "x": 1 } })
        );
    }

    fn write(request: impl Future<Output = kube::Result<()>> + Send + 'static) -> StatusWrite {
        StatusWrite {
            kind: "HTTPRoute".to_owned(),
            name: "route".to_owned(),
            request: request.boxed(),
        }
    }

    fn conflict() -> kube::Error {
        kube::Error::Api(
            Status::failure("the object has been modified", "Conflict")
                .with_code(409)
                .boxed(),
        )
    }

    #[tokio::test]
    async fn a_status_pass_bounds_each_write_and_stops_without_leadership() {
        let leader: Arc<dyn Leadership> = Arc::new(AlwaysLeader);
        let stalled = write(future::pending());
        assert!(!run_status_pass(vec![stalled], leader.clone(), Duration::from_millis(10)).await);
        let writes = vec![write(async { Ok(()) }), write(async { Err(conflict()) })];
        assert!(!run_status_pass(writes, leader.clone(), Duration::from_secs(5)).await);
        assert!(
            run_status_pass(
                vec![write(async { Ok(()) })],
                leader,
                Duration::from_secs(5)
            )
            .await
        );

        let sent = Arc::new(AtomicBool::new(false));
        let flag = sent.clone();
        let follower: Arc<dyn Leadership> = Arc::new(AtomicBool::new(false));
        let request = write(async move {
            flag.store(true, Ordering::SeqCst);
            Ok(())
        });
        assert!(run_status_pass(vec![request], follower, Duration::from_secs(5)).await);
        assert!(!sent.load(Ordering::SeqCst));
    }

    /// The test's side of a control loop over one watch: it feeds `events`,
    /// hears each reconcile's `plan` argument and time on `reconciles`, and
    /// stops the loop through `shutdown`.
    struct Script {
        events: mpsc::UnboundedSender<Change>,
        reconciles: mpsc::UnboundedReceiver<(bool, Instant)>,
        shutdown: oneshot::Sender<()>,
        /// Whether the next reconcile reports changed inputs.
        changed: Arc<AtomicBool>,
    }

    impl Script {
        fn send(&self, change: Change) {
            self.events.send(change).unwrap();
        }

        /// An event that changes no input, like the echo of a status write:
        /// the reconcile it causes reports nothing changed.
        fn send_echo(&self) {
            self.changed.store(false, Ordering::SeqCst);
            self.send(Change::Changed);
        }

        async fn next_reconcile(&mut self) -> (bool, Instant) {
            timeout(Duration::from_secs(5), self.reconciles.recv())
                .await
                .expect("the loop stopped reconciling")
                .expect("the loop ended")
        }

        fn stop(self) {
            self.shutdown.send(()).unwrap();
        }
    }

    /// Run `drive` alongside `script`, whose passes start with what `writes`
    /// returns, and fail unless both end within a few seconds: the loop ends
    /// only once `script` stops it.
    async fn run_script<F>(
        timing: Timing,
        mut writes: impl FnMut() -> Vec<StatusWrite> + Send,
        script: impl FnOnce(Script) -> F,
    ) where
        F: Future<Output = ()>,
    {
        let (events, mut event_rx) = mpsc::unbounded_channel();
        let (seen, reconciles) = mpsc::unbounded_channel();
        let (shutdown, stop) = oneshot::channel::<()>();
        let changed = Arc::new(AtomicBool::new(true));
        let next_changed = changed.clone();
        let driver = drive(
            stream::poll_fn(move |cx| event_rx.poll_recv(cx)),
            1,
            timing,
            Arc::new(AlwaysLeader),
            move |plan| {
                let _ = seen.send((plan, Instant::now()));
                Reconciled {
                    changed: next_changed.swap(true, Ordering::SeqCst),
                    writes: if plan { writes() } else { Vec::new() },
                }
            },
            async move {
                let _ = stop.await;
            },
        );
        let script = script(Script {
            events,
            reconciles,
            shutdown,
            changed,
        });
        timeout(Duration::from_secs(10), async {
            tokio::join!(driver, script)
        })
        .await
        .expect("the loop did not shut down");
    }

    #[tokio::test]
    async fn a_stalled_status_write_blocks_neither_watch_events_nor_shutdown() {
        let (alive, cancelled) = oneshot::channel::<()>();
        let mut alive = Some(alive);
        let writes = move || {
            let alive = alive.take();
            vec![write(async move {
                let _alive = alive;
                future::pending().await
            })]
        };
        run_script(
            timing(Duration::from_secs(3600), Duration::from_secs(3600)),
            writes,
            |mut script| async move {
                script.send(Change::Listed(0));
                assert!(script.next_reconcile().await.0, "the first pass starts");
                // The pass never ends, yet each change is still recompiled
                // (and published), with no second pass started beside it.
                script.send(Change::Changed);
                assert!(!script.next_reconcile().await.0);
                script.send(Change::Changed);
                assert!(!script.next_reconcile().await.0);
                script.stop();
            },
        )
        .await;
        assert!(cancelled.await.is_err(), "shutdown drops the stalled pass");
    }

    #[tokio::test]
    async fn a_failing_status_pass_backs_off_without_delaying_publication() {
        let min_retry = Duration::from_millis(150);
        let mut calls = 0;
        let writes = move || {
            calls += 1;
            vec![if calls <= 2 {
                write(async { Err(conflict()) })
            } else {
                write(async { Ok(()) })
            }]
        };
        run_script(
            timing(min_retry, Duration::from_secs(3600)),
            writes,
            |mut script| async move {
                script.send(Change::Listed(0));
                let (plan, first) = script.next_reconcile().await;
                assert!(plan);
                // A change during the backoff is recompiled after `debounce`,
                // not held until the retry, and plans no writes.
                script.send(Change::Changed);
                assert!(!script.next_reconcile().await.0);
                let (plan, retried) = script.next_reconcile().await;
                assert!(plan, "the retry starts a pass");
                assert!(retried - first >= min_retry);
                // The second consecutive failure doubles the wait.
                let (plan, retried_again) = script.next_reconcile().await;
                assert!(plan);
                assert!(retried_again - retried >= min_retry * 2);
                // The third pass succeeds, which clears the backoff: the next
                // change starts a pass after `debounce`, not a backoff.
                tokio::time::sleep(Duration::from_millis(20)).await;
                let changed = Instant::now();
                script.send(Change::Changed);
                let started = loop {
                    let (plan, at) = script.next_reconcile().await;
                    if plan {
                        break at;
                    }
                };
                assert!(started - changed < min_retry * 4);
                script.stop();
            },
        )
        .await;
    }

    /// Fail if another reconcile comes within `window`.
    async fn assert_quiet(script: &mut Script, window: Duration, why: &str) {
        assert!(
            timeout(window, script.reconciles.recv()).await.is_err(),
            "{why}"
        );
    }

    #[tokio::test]
    async fn a_retry_pass_covers_a_change_made_during_its_backoff() {
        let mut calls = 0;
        let writes = move || {
            calls += 1;
            vec![if calls == 1 {
                write(async { Err(conflict()) })
            } else {
                write(async { Ok(()) })
            }]
        };
        run_script(
            timing(Duration::from_millis(100), Duration::from_secs(3600)),
            writes,
            |mut script| async move {
                script.send(Change::Listed(0));
                assert!(script.next_reconcile().await.0);
                // Let the first pass fail first, so the change lands in the
                // backoff.
                tokio::time::sleep(Duration::from_millis(20)).await;
                script.send(Change::Changed);
                assert!(!script.next_reconcile().await.0);
                assert!(script.next_reconcile().await.0, "the retry starts a pass");
                // The retry planned from the latest stores, so its success owes
                // no further pass.
                assert_quiet(
                    &mut script,
                    Duration::from_millis(200),
                    "a redundant re-plan followed the retry",
                )
                .await;
                script.stop();
            },
        )
        .await;
    }

    #[tokio::test]
    async fn only_a_changed_input_during_a_pass_owes_a_fresh_pass() {
        let writes = || {
            vec![write(async {
                tokio::time::sleep(Duration::from_millis(60)).await;
                Ok(())
            })]
        };
        run_script(
            timing(Duration::from_secs(3600), Duration::from_secs(3600)),
            writes,
            |mut script| async move {
                script.send(Change::Listed(0));
                assert!(script.next_reconcile().await.0, "the first pass starts");
                // The echo of the pass's own write changes no input, so the
                // pass's end owes nothing.
                script.send_echo();
                assert!(!script.next_reconcile().await.0);
                assert_quiet(
                    &mut script,
                    Duration::from_millis(200),
                    "a status echo owed a re-plan",
                )
                .await;

                // A real change during a pass is planned once it ends.
                script.send(Change::Changed);
                assert!(
                    script.next_reconcile().await.0,
                    "an idle change starts a pass"
                );
                script.send(Change::Changed);
                assert!(!script.next_reconcile().await.0);
                assert!(
                    script.next_reconcile().await.0,
                    "the change made during the pass is planned after it"
                );
                script.stop();
            },
        )
        .await;
    }

    #[test]
    fn target_gateway_filters_inputs_and_avoids_cross_gateway_port_conflicts() {
        use crate::crds::{GatewayClassSpec, GatewaySpec, Listener};

        let (classes, mut class_writer) = reflector::store();
        let (gateways, mut gateway_writer) = reflector::store();
        let (routes, _route_writer) = reflector::store();
        let (pools, _pool_writer) = reflector::store();
        let (grants, _grant_writer) = reflector::store();

        let gc = GatewayClass::new(
            "smg",
            GatewayClassSpec {
                controller_name: CompilerConfig::default().controller_name,
                ..Default::default()
            },
        );
        class_writer.apply_watcher_event(&watcher::Event::Apply(gc));

        for name in ["gw-a", "gw-b"] {
            let mut gw = Gateway::new(
                name,
                GatewaySpec {
                    gateway_class_name: "smg".to_owned(),
                    listeners: vec![Listener {
                        name: "http".to_owned(),
                        port: 80,
                        protocol: "HTTP".to_owned(),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            );
            gw.metadata.namespace = Some("ml".to_owned());
            gw.metadata.generation = Some(1);
            gateway_writer.apply_watcher_event(&watcher::Event::Apply(gw));
        }

        let stores = Stores {
            classes,
            gateways,
            routes,
            pools,
            grants,
            backend_tls_policies: None,
            secrets: None,
            config_maps: None,
            namespaces: None,
        };
        let gw_a = ObjectKey::new("ml", "gw-a");
        let gw_b = ObjectKey::new("ml", "gw-b");

        // Unscoped sees both Gateways.
        assert_eq!(stores.inputs(None).gateways.len(), 2);

        // Both Gateways lack a creation time, so an unscoped compile lets gw-a
        // (first by name) keep port 80 and marks gw-b Conflicted. Scoped to
        // gw-b, its listener programs cleanly and gw-a is absent from desired
        // statuses.
        let scoped = stores.inputs(Some(&gw_b));
        assert_eq!(scoped.gateways.len(), 1);
        assert_eq!(scoped.gateways[0].name_any(), "gw-b");

        let programmed = |state: &CompiledGatewayState, key: &ObjectKey| {
            state.status.gateways[key]
                .conditions
                .as_deref()
                .unwrap_or_default()
                .iter()
                .find(|c| c.type_ == "Programmed")
                .expect("Programmed condition")
                .status
                .clone()
        };
        let now = Time(Timestamp::now());
        let unscoped = compile(&CompilerConfig::default(), &stores.inputs(None), &now);
        assert_eq!(
            programmed(&unscoped, &gw_b),
            "False",
            "gw-b loses port 80 when unscoped"
        );

        let compiled = compile(&CompilerConfig::default(), &scoped, &now);
        assert!(!compiled.status.gateways.contains_key(&gw_a));
        assert_eq!(programmed(&compiled, &gw_b), "True");
    }

    #[test]
    fn fingerprint_tracks_reference_grant_generation_and_deletion() {
        use crate::crds::{ReferenceGrantFrom, ReferenceGrantSpec, ReferenceGrantTo};

        let mut grant = ReferenceGrant::new(
            "allow",
            ReferenceGrantSpec {
                from: vec![ReferenceGrantFrom {
                    group: "gateway.networking.k8s.io".to_owned(),
                    kind: "HTTPRoute".to_owned(),
                    namespace: "ml".to_owned(),
                }],
                to: vec![ReferenceGrantTo {
                    group: String::new(),
                    kind: "Service".to_owned(),
                    name: Some("svc-a".to_owned()),
                }],
            },
        );
        grant.metadata.namespace = Some("shared".to_owned());
        grant.metadata.generation = Some(1);
        let mut inputs = GatewayInputs {
            reference_grants: vec![Arc::new(grant.clone())],
            ..Default::default()
        };
        let first = inputs_fingerprint(&inputs);

        // A spec edit bumps `generation`, which changes the fingerprint.
        grant.spec.to[0].name = Some("svc-b".to_owned());
        grant.metadata.generation = Some(2);
        inputs.reference_grants = vec![Arc::new(grant)];
        let second = inputs_fingerprint(&inputs);
        assert_ne!(second, first);

        // Deleting the grant changes it too.
        inputs.reference_grants.clear();
        assert_ne!(inputs_fingerprint(&inputs), second);
    }

    #[test]
    fn fingerprint_detects_secret_and_config_map_tls_changes() {
        let mut secret = Secret::default();
        secret.metadata.namespace = Some("ml".to_owned());
        secret.metadata.name = Some("tls-cert".to_owned());
        secret.string_data = Some(BTreeMap::from([
            ("tls.crt".to_owned(), "CERT-A".to_owned()),
            ("tls.key".to_owned(), "KEY-A".to_owned()),
        ]));
        let mut cm = ConfigMap::default();
        cm.metadata.namespace = Some("ml".to_owned());
        cm.metadata.name = Some("ca".to_owned());
        cm.data = Some(BTreeMap::from([("ca.crt".to_owned(), "CA-A".to_owned())]));

        let mut inputs = GatewayInputs {
            secrets: vec![Arc::new(secret.clone())],
            config_maps: vec![Arc::new(cm.clone())],
            ..Default::default()
        };
        let first = inputs_fingerprint(&inputs);

        // An unrelated write (only resourceVersion moves) republishes nothing.
        secret.metadata.resource_version = Some("2".to_owned());
        cm.metadata.resource_version = Some("3".to_owned());
        inputs.secrets = vec![Arc::new(secret.clone())];
        inputs.config_maps = vec![Arc::new(cm.clone())];
        assert_eq!(inputs_fingerprint(&inputs), first);

        // Rotating Secret cert changes fingerprint even without resourceVersion bump.
        secret
            .string_data
            .as_mut()
            .unwrap()
            .insert("tls.crt".to_owned(), "CERT-B".to_owned());
        inputs.secrets = vec![Arc::new(secret)];
        let second = inputs_fingerprint(&inputs);
        assert_ne!(second, first);

        // Rotating ConfigMap ca.crt changes fingerprint.
        cm.data
            .as_mut()
            .unwrap()
            .insert("ca.crt".to_owned(), "CA-B".to_owned());
        inputs.config_maps = vec![Arc::new(cm)];
        assert_ne!(inputs_fingerprint(&inputs), second);
    }

    #[test]
    fn controller_config_gates_backend_tls_policy_feature_on_policy_watch() {
        use crate::crds::GatewayClassSpec;

        let gc = GatewayClass::new(
            "smg",
            GatewayClassSpec {
                controller_name: CompilerConfig::default().controller_name,
                ..Default::default()
            },
        );
        let inputs = GatewayInputs {
            gateway_classes: vec![Arc::new(gc)],
            ..Default::default()
        };
        let now = Time(Timestamp::now());

        let cm_only = GatewayControllerConfig {
            watch_config_maps: true,
            watch_backend_tls_policies: false,
            ..Default::default()
        };
        let state = compile(&cm_only.effective_compiler_config(), &inputs, &now);
        let features: Vec<&str> = state.status.gateway_classes["smg"]
            .supported_features
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(
            features,
            vec![
                "Gateway",
                "GatewayFrontendClientCertificateValidation",
                "HTTPRoute",
                "ReferenceGrant",
            ]
        );

        let both = GatewayControllerConfig {
            watch_config_maps: true,
            watch_backend_tls_policies: true,
            ..Default::default()
        };
        let state = compile(&both.effective_compiler_config(), &inputs, &now);
        let features: Vec<&str> = state.status.gateway_classes["smg"]
            .supported_features
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(
            features,
            vec![
                "BackendTLSPolicy",
                "Gateway",
                "GatewayFrontendClientCertificateValidation",
                "HTTPRoute",
                "ReferenceGrant",
            ]
        );

        // Disabled controller watches override pre-set compiler flags so
        // unwatched features are never advertised.
        let unwatched = GatewayControllerConfig {
            compiler: CompilerConfig {
                config_maps_watched: true,
                backend_tls_policies_watched: true,
                ..CompilerConfig::default()
            },
            watch_config_maps: false,
            watch_backend_tls_policies: false,
            ..Default::default()
        };
        let effective = unwatched.effective_compiler_config();
        assert!(!effective.config_maps_watched);
        assert!(!effective.backend_tls_policies_watched);
        let state = compile(&effective, &inputs, &now);
        let features: Vec<&str> = state.status.gateway_classes["smg"]
            .supported_features
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(features, vec!["Gateway", "HTTPRoute", "ReferenceGrant"]);
    }
}
