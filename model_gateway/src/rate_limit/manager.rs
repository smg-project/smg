use std::sync::Arc;

use tracing::info;

use super::{
    backend::{RateLimitBackend, ReserveOutcome, ReserveRequest},
    backend_in_use::Backend,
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

/// The answer to a reservation: admitted with the handle that settles it, or denied with the
/// seconds to wait before a retry.
pub enum Reservation {
    Admitted(Arc<SharedReservationHandle>),
    Denied { retry_after_secs: u64 },
}

/// Call [`Self::reserve`] once per logical request before any retry loop and resolve the handle
/// once; a second admission for the same charge ID could abandon the reservation before the
/// first settles.
pub struct RateLimitManager {
    backend: Backend,
    document: Option<AdminDocument<RateLimitYaml>>,
    trusts_tenant_header: bool,
}

#[derive(Debug)]
pub struct DocumentOutcome {
    pub revision: Arc<Applied<RateLimitYaml>>,
    /// `false` for a dry run.
    pub applied: bool,
    pub summary: PolicySummary,
    pub changes: PolicyChanges,
    /// What the application did to the live buckets; `None` for a dry run.
    pub buckets: Option<PolicyReplacement>,
}

#[derive(Debug)]
pub enum DocumentRefusal {
    NoDocument,
    Invalid(String),
    Stale(Arc<Applied<RateLimitYaml>>),
    BackendFixed(String),
    Record(serde_json::Error),
}

impl RateLimitManager {
    /// A manager over a custom `backend`, with no policy document.
    pub fn new(backend: Arc<dyn RateLimitBackend>) -> Self {
        Self {
            backend: Backend::Dyn(backend),
            document: None,
            trusts_tenant_header: false,
        }
    }

    /// `None` when tenant rate limiting is off, else a manager over the local backend; an error
    /// when the document fails to load or compile.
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
    pub fn document(&self) -> Option<Arc<Applied<RateLimitYaml>>> {
        self.document.as_ref().map(AdminDocument::load)
    }

    /// Replaces the live document, or on a dry run only reports the changes; refused as stale
    /// unless `expected_etag` is the live revision's ETag.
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
    /// Compilation skips `header_keys_reachable`.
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
