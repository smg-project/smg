//! Routers and middleware share a [`RateLimitManager`] built at startup.

use std::sync::Arc;

use tracing::info;
use uuid::Uuid;

use super::{
    backend::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement},
    config::RateLimitYaml,
    document::{PolicyChanges, PolicySummary},
    local_backend::{LocalRateLimitBackend, PolicyReplacement},
    policy::CompiledPolicySet,
    reservation::SharedReservationHandle,
};
use crate::{
    admin::document::{etag, AdminDocument, Applied},
    config::types::RouterConfig,
    tenant::is_header_tenant_key,
};

/// Every admitted caller needs the handle immediately, so admission carries it.
pub enum Reservation {
    Admitted(Arc<SharedReservationHandle>),
    Denied { retry_after_secs: u64 },
}

/// `Local` lets managers and handles call synchronous methods without boxing a future.
/// [`RateLimitManager::new`] always uses the trait object.
#[derive(Clone)]
pub(crate) enum Backend {
    Local(Arc<LocalRateLimitBackend>),
    Dyn(Arc<dyn RateLimitBackend>),
}

impl Backend {
    pub(crate) async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        match self {
            Self::Local(backend) => backend.reserve_now(request),
            Self::Dyn(backend) => backend.reserve(request).await,
        }
    }

    pub(crate) async fn settle_success(&self, request_charge_id: Uuid, usage: UsageSettlement) {
        match self {
            Self::Local(backend) => backend.settle_success_now(request_charge_id, usage),
            Self::Dyn(backend) => backend.settle_success(request_charge_id, usage).await,
        }
    }

    pub(crate) async fn close_reserved_only(&self, request_charge_id: Uuid) {
        match self {
            Self::Local(backend) => backend.close_reserved_only_now(request_charge_id),
            Self::Dyn(backend) => backend.close_reserved_only(request_charge_id).await,
        }
    }

    pub(crate) async fn abandon(&self, request_charge_id: Uuid) {
        match self {
            Self::Local(backend) => backend.abandon_now(request_charge_id),
            Self::Dyn(backend) => backend.abandon(request_charge_id).await,
        }
    }
}

impl From<Arc<dyn RateLimitBackend>> for Backend {
    fn from(backend: Arc<dyn RateLimitBackend>) -> Self {
        Self::Dyn(backend)
    }
}

/// Call [`Self::reserve`] once per logical request before any internal retry loop. Resolve the
/// handle exactly once at the end. A second admission for the same charge ID creates a separate
/// handle that could abandon the reservation before the first settles it.
pub struct RateLimitManager {
    backend: Backend,
    document: Option<AdminDocument<RateLimitYaml>>,
    trusts_tenant_header: bool,
}

#[derive(Debug)]
pub struct DocumentOutcome {
    /// The applied revision, or the live revision checked by a dry run.
    pub revision: Arc<Applied<RateLimitYaml>>,
    /// `false` for a dry run.
    pub applied: bool,
    /// Summary of the submitted document, even on a dry run.
    pub summary: PolicySummary,
    /// What it changes against the revision it was checked against.
    pub changes: PolicyChanges,
    /// What the application did to the live buckets; `None` for a dry run.
    pub buckets: Option<PolicyReplacement>,
}

#[derive(Debug)]
pub enum DocumentRefusal {
    NoDocument,
    /// The message identifies which startup check the submitted document failed.
    Invalid(String),
    Stale(Arc<Applied<RateLimitYaml>>),
    /// The backend in use takes no new policy while running.
    BackendFixed(String),
    /// The document has no JSON form to hash; nothing was applied.
    Record(serde_json::Error),
}

impl RateLimitManager {
    /// Use a custom backend without a policy document.
    pub fn new(backend: Arc<dyn RateLimitBackend>) -> Self {
        Self {
            backend: Backend::Dyn(backend),
            document: None,
            trusts_tenant_header: false,
        }
    }

    /// Build the local backend at startup. Disabled rate limiting returns `Ok(None)`.
    /// Fail startup on any `Err`, including invalid YAML or no Tokio runtime for the sweep.
    pub fn from_config(rc: &RouterConfig) -> Result<Option<Arc<Self>>, String> {
        if !rc.tenant_rate_limit_enabled {
            return Ok(None);
        }
        let manager = Self::try_build(rc)?;
        info!("tenant rate limiter enabled");
        Ok(Some(Arc::new(manager)))
    }

    fn try_build(rc: &RouterConfig) -> Result<Self, String> {
        let yaml = load_yaml(rc.tenant_rate_limit_config.as_deref())?;
        let trusts_tenant_header = rc.tenant_resolution.trust_tenant_header;
        header_keys_reachable(&yaml, trusts_tenant_header)?;
        let compiled = CompiledPolicySet::compile(&yaml).map_err(|e| e.to_string())?;
        let backend = LocalRateLimitBackend::start(compiled)?;
        let document = AdminDocument::from_startup(yaml)
            .map_err(|e| format!("recording the tenant rate-limit document: {e}"))?;
        Ok(Self {
            backend: Backend::Local(backend),
            document: Some(document),
            trusts_tenant_header,
        })
    }

    /// Live document with its revision and ETag, or `None` for [`Self::new`].
    /// The startup file supplies the document until the first applied replacement.
    pub fn document(&self) -> Option<Arc<Applied<RateLimitYaml>>> {
        self.document.as_ref().map(AdminDocument::load)
    }

    /// Pass the ETag of the revision you read. Replacements must pass the same checks as at
    /// startup. After compilation, one writer holds the lock from the ETag check through the swap.
    /// A mismatch returns the live revision in [`DocumentRefusal::Stale`]. Dry runs leave policy
    /// and revision unchanged. A successful write updates buckets per
    /// `LocalRateLimitBackend::replace_policy` and records the next revision under `principal`.
    pub fn replace_document(
        &self,
        expected_etag: &str,
        document: RateLimitYaml,
        principal: &str,
        dry_run: bool,
    ) -> Result<DocumentOutcome, DocumentRefusal> {
        let Some(holder) = &self.document else {
            return Err(DocumentRefusal::NoDocument);
        };
        header_keys_reachable(&document, self.trusts_tenant_header)
            .map_err(DocumentRefusal::Invalid)?;
        let compiled = CompiledPolicySet::compile(&document)
            .map_err(|error| DocumentRefusal::Invalid(error.to_string()))?;
        let etag = etag(&document).map_err(DocumentRefusal::Record)?;
        let writer = holder.write();
        let live = writer.live();
        if live.etag != expected_etag {
            return Err(DocumentRefusal::Stale(live));
        }
        let summary = PolicySummary::of(&document);
        let changes = PolicyChanges::between(&live.document, &document);
        if dry_run {
            return Ok(DocumentOutcome {
                revision: live,
                applied: false,
                summary,
                changes,
                buckets: None,
            });
        }
        let buckets = self
            .replace_policy(compiled)
            .map_err(DocumentRefusal::BackendFixed)?;
        Ok(DocumentOutcome {
            revision: writer.apply(document, etag, principal),
            applied: true,
            summary,
            changes,
            buckets: Some(buckets),
        })
    }

    /// Only [`Self::replace_document`] may call this or the revision and ETag could lag the policy.
    /// Run startup checks on the document first. Compilation skips `header_keys_reachable`.
    /// Trait-object backends reject live policy changes.
    fn replace_policy(&self, policy: CompiledPolicySet) -> Result<PolicyReplacement, String> {
        match &self.backend {
            Backend::Local(backend) => Ok(backend.replace_policy(policy)),
            Backend::Dyn(_) => {
                Err("the rate-limit backend in use takes no new policy while running".to_string())
            }
        }
    }

    pub async fn reserve(&self, request: ReserveRequest<'_>) -> Reservation {
        let request_charge_id = request.request_charge_id;
        match self.backend.reserve(request).await {
            ReserveOutcome::Admitted => Reservation::Admitted(Arc::new(
                SharedReservationHandle::new(self.backend.clone(), request_charge_id),
            )),
            ReserveOutcome::Denied { retry_after_secs } => Reservation::Denied { retry_after_secs },
        }
    }
}

/// Serving requests produce `header:` keys only with a trusted header.
/// Startup and document replacement must enforce the same rule.
fn header_keys_reachable(yaml: &RateLimitYaml, trusts_tenant_header: bool) -> Result<(), String> {
    if trusts_tenant_header {
        return Ok(());
    }
    match yaml.tenants.iter().find_map(|t| {
        t.tenant_key
            .as_deref()
            .filter(|key| is_header_tenant_key(key))
    }) {
        Some(tenant_key) => Err(format!(
            "tenant_rate_limit_config has tenant_key '{tenant_key}' but tenant_resolution.trust_tenant_header is not set -- this override can never match a real request"
        )),
        None => Ok(()),
    }
}

fn load_yaml(path: Option<&str>) -> Result<RateLimitYaml, String> {
    let path = path.ok_or_else(|| {
        "tenant_rate_limit_enabled is set but tenant_rate_limit_config is not".to_string()
    })?;
    let contents = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    serde_yaml::from_str(&contents).map_err(|e| format!("parsing {path}: {e}"))
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/manager/tests.rs"]
mod tests;
