//! `--admission held|unheld|enforced|enforced-unheld`: the cell's binding
//! names an admission that is on, under `log-only` but for the two words
//! of `enforced`. It keeps one
//! pressure line a side of the binding's plan: the side's sends, against a
//! capacity no run reaches, so its gate stands open. Under `held` the
//! admission holds the band every
//! request of the bench states, band 0: each request is judged against
//! the lines and counted, and placed at once. Under `unheld` it holds the
//! bands under zero, as an admission that writes no range does: a request
//! pays its lists' words and one compare of its band. Under either, each
//! request takes its whole decision and its send is counted in the lines.
//! Under `enforced` the admission holds band 0 under `enforce`, and the
//! run's host says that it holds requests: each request books its part on
//! the lines ahead of its decision, and its send ends the booking. Under
//! `enforced-unheld` the admission holds the bands under zero under
//! `enforce`: a request pays what it pays under `unheld`, and the count
//! beside that word's is what the hold costs a band it does not hold.
//! The count beside the same run without the switch is what a log-only
//! admission costs the requests of its binding. A cell whose host adds no
//! stage takes the switch. An encode request's cell and a cell of three
//! sides do not: this build runs no admission under the plan `epd`.
//!
//! `--limit admission|tenant|no-tenant`: the cell's admission states one
//! limit, of requests and of tokens, in amounts no run reaches. Each
//! request takes its whole decision and is charged at it: in the
//! admission's one counter, in its tenant's among the 1,024 the requests
//! of the placing call take turns among, or in none where the limit
//! counts by tenant and the requests state none. No request states a size
//! of its body, so each is charged one request and no token. With no
//! `--admission` the admission states the limit and no line, and holds no
//! request. The count beside the same run without the switch is what a
//! log-only limit costs the requests of its binding.

use smg_grand_central::{
    document::{AppliedSpec, BindingAdmission, PolicySpec},
    stages::StageRegistry,
};

use super::Run;

/// The limit a run's admission states: whose budget it is, and whether
/// the run's requests state a tenant.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Limit {
    /// One budget for every request of the binding.
    Admission,
    /// One budget a tenant, over requests that each state one.
    Tenant,
    /// One budget a tenant, over requests that state none.
    NoTenant,
}

impl Limit {
    /// The limit `value` names.
    pub(super) fn named(value: &str) -> Self {
        match value {
            "admission" => Self::Admission,
            "tenant" => Self::Tenant,
            "no-tenant" => Self::NoTenant,
            other => panic!("no limit {other}"),
        }
    }

    /// The limit's key, as a document writes it.
    const fn by(self) -> &'static str {
        match self {
            Self::Admission => "admission",
            Self::Tenant | Self::NoTenant => "tenant",
        }
    }
}

/// Whether the run's requests each state a tenant: under `--limit tenant`.
pub(super) fn states_tenants(run: &Run) -> bool {
    run.limit == Some(Limit::Tenant)
}

/// Writes the run's admission into `document` and names it at the cell's
/// binding, the first: nothing where the run asks for none.
pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    if run.admission.is_none() && run.limit.is_none() {
        return;
    }
    let binding = &mut document.bindings[0];
    let mut written = vec![r#""enabled":true"#.to_owned()];
    if let Some(held) = run.admission {
        // One line a side of the plan: a single request's one pool, or a
        // pair's two.
        let pools: &[&str] = if binding.profiles.is_empty() {
            &[""]
        } else {
            &[r#""pool":"prefill","#, r#""pool":"decode","#]
        };
        let line =
            |pool: &&str| format!(r#"{{{pool}"used":{{"sent.requests":1}},"capacity":1e9}}"#);
        let lines: Vec<_> = pools.iter().map(line).collect();
        if run.enforced {
            written.push(r#""mode":"enforce""#.to_owned());
        }
        if held {
            written.push(r#""priority":{"max":0}"#.to_owned());
        }
        written.push(format!(
            r#""lines":[{}],"queue_timeout_ms":1000,"queue_size":8,"retry_after_s":{{"min":1,"max":2}}"#,
            lines.join(",")
        ));
    }
    if let Some(limit) = run.limit {
        let by = limit.by();
        written.push(format!(
            r#""limits":[{{"by":"{by}","requests_per_minute":4000000000,"tokens_per_minute":4000000000}}]"#
        ));
    }
    let written = format!("{{{}}}", written.join(","));
    let admission = serde_json::from_str(&written).expect("an admission");
    binding.admission = Some(BindingAdmission::Named("batch".to_owned()));
    document.admissions.insert("batch".to_owned(), admission);
}

/// `document` as the run's host applies it: by the cell's own validator,
/// and under a run that names an admission by the stock catalog of a host
/// that states each request's priority band, as an admission's lines ask,
/// and each request's tenant, as a limit by tenant asks.
pub(super) fn applied(
    run: &Run,
    validated: fn(&PolicySpec) -> AppliedSpec,
    document: &PolicySpec,
) -> AppliedSpec {
    if run.admission.is_none() && run.limit.is_none() {
        return validated(document);
    }
    let catalog = StageRegistry::builtin().holding_labels();
    let catalog = catalog.following_first_decisions().stating_priorities();
    let catalog = if run.enforced {
        catalog.holding_requests()
    } else {
        catalog
    };
    let catalog = catalog.stating_tenants();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("stock stages over one pool or a pair's two: no other cell takes an admission")
}

/// The words a run that names an admission adds to its result line.
pub(super) fn word(run: &Run) -> String {
    let admission = match run.admission {
        Some(true) if run.enforced => " admission=enforced",
        Some(true) => " admission=held",
        Some(false) if run.enforced => " admission=enforced-unheld",
        Some(false) => " admission=unheld",
        None => "",
    };
    let limit = match run.limit {
        Some(Limit::Admission) => " limit=admission",
        Some(Limit::Tenant) => " limit=tenant",
        Some(Limit::NoTenant) => " limit=no-tenant",
        None => "",
    };
    format!("{admission}{limit}")
}
