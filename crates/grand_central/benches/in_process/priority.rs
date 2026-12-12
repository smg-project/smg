//! Single requests placed under the document's priority table.

use std::sync::OnceLock;

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec, TenantSpec},
    engine::{fingerprint, Demands, HeaderRead, PlaceRequest, WorkerLists},
    policies::consistent_hashing::LentRing,
    stages::StageRegistry,
};

use super::{place, Host, Run, MODEL};

/// The run's word for its priority header and the bytes its requests carry.
#[derive(Clone, Copy)]
pub(super) struct Header {
    word: &'static str,
    value: Option<&'static [u8]>,
}

impl Header {
    const NONE: Self = Self {
        word: "none",
        value: None,
    };

    /// The header that `--priority-header` names.
    pub(super) fn named(value: &str) -> Self {
        let (word, value): (&str, &[u8]) = match value {
            "none" => return Self::NONE,
            "listed" => ("listed", b"interactive"),
            "unlisted" => ("unlisted", b"gold"),
            other => panic!("no priority header {other}"),
        };
        Self {
            word,
            value: Some(value),
        }
    }
}

impl HeaderRead for Header {
    /// Reads the priority header a request carries.
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == "x-smg-priority" {
            self.value
        } else {
            None
        }
    }
}

/// What each caller lends its requests under `--priority-tenants`.
pub(super) struct Table {
    tenants: Box<[u64]>,
    header: Header,
}

/// The table that the run's callers share.
pub(super) static TABLE: OnceLock<Table> = OnceLock::new();

/// Writes the run's tenants into `document` and keeps the named tenants'
/// fingerprints in tenant number order.
pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    let Some(count) = run.priority_tenants else {
        return;
    };
    let mut entry = TenantSpec::default();
    entry.max_priority = Some(100);
    document.tenants.insert("*".to_owned(), entry);
    let mut tenants = Vec::with_capacity(count);
    for at in 1..=count {
        let id = format!("bench-tenant-{at}");
        tenants.push(fingerprint(id.as_bytes()));
        document.tenants.insert(id, entry);
    }
    let table = Table {
        tenants: tenants.into_boxed_slice(),
        header: run.priority_header.unwrap_or(Header::NONE),
    };
    assert!(TABLE.set(table).is_ok(), "one priority table a run");
}

/// Applies the document over its cell's catalog. A host whose table names
/// tenants states each request's tenant.
pub(super) fn applied(document: &PolicySpec, catalog: StageRegistry) -> AppliedSpec {
    let catalog = if document.tenants.keys().any(|id| id != "*") {
        catalog.stating_tenants()
    } else {
        catalog
    };
    AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid document")
}

impl Table {
    /// One request by the one call under the table: the plain request of
    /// [`place::one`], with the demand its cell states and the ring its
    /// host lends, the run's header, and the tenant that `seed` names
    /// among the table's. A run under `--priority-tenants` asks it in
    /// [`place::one`]'s place, so no other run's turn holds a test of a
    /// table.
    pub(super) fn one(
        &self,
        host: &Host,
        seed: u64,
        demands: Demands,
        ring: Option<&'static dyn LentRing>,
    ) -> Option<u32> {
        let tenants = &self.tenants;
        // Zero states no tenant: a table that names none is asked so.
        let tenant = match tenants.len() as u64 {
            0 => 0,
            count => tenants[(seed % count) as usize],
        };
        let request = {
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
            request.prompt.tokens = Some(&place::PROMPT);
            request.prompt.entry = Some(&place::Whole);
            request.demands = demands;
            request.ring = ring;
            request.headers = &self.header;
            request.tenant_hash = tenant;
            request
        };
        let mut answer = host.engine.place(&request);
        let placement = answer.as_mut().ok()?;
        if placement.owes_events() {
            place::said(placement);
        }
        Some(0)
    }
}

/// The words a run under a priority table adds to its result line.
pub(super) fn word() -> String {
    let Some(table) = TABLE.get() else {
        return String::new();
    };
    let count = table.tenants.len();
    let header = table.header.word;
    format!(" priority_tenants={count} priority_header={header}")
}
