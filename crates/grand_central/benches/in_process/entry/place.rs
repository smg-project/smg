//! `--entry place` measures the host call `InProcess::place`, and plain requests and pairs supply a
//! token-tree entry even when the spec never reads it.

use std::{
    borrow::Cow,
    cell::Cell,
    hint::black_box,
    sync::atomic::{AtomicBool, Ordering},
};

use smg_grand_central::{
    document::MANUAL_SESSION_HEADER,
    engine::{
        Demands, Identity, PlaceRequest, PromptEntry, RequestMaker, ShedReason, TokenKey, Unplaced,
        WorkerLists, WorkerRule,
    },
    policies::consistent_hashing::LentRing,
    tracking::{Outcome, Placement, Side, TransportClass},
};

use super::{
    admitted, by_answer, conversations, end_tokens, handed, pair, ruled, waited, worded, Host, Run,
    CALLER_WARM, MODEL, RING,
};

pub(super) static PROMPT: [u32; 1_024] = [0; 1_024];

pub(super) struct Whole;

impl PromptEntry for Whole {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(&PROMPT), 0))
    }
}

pub(super) const KEYED: &str = "place_keyed";

pub(super) const KEYED_RULED: &str = "place_keyed_ruled";

pub(super) fn named(value: &str) -> String {
    let known = matches!(
        value,
        "decide_at"
            | "place"
            | worded::ENTRY
            | pair::NAMED
            | handed::ENTRY
            | KEYED
            | KEYED_RULED
            | by_answer::ENTRY
    ) || ruled::names(value);
    assert!(known, "no entry {value}");
    value.to_owned()
}

static ASKED: AtomicBool = AtomicBool::new(false);

static KEYED_ASKED: AtomicBool = AtomicBool::new(false);

static KEYED_RULED_ASKED: AtomicBool = AtomicBool::new(false);

pub(super) fn asked(run: &Run, host: &Host) -> bool {
    let states_key = matches!(run.entry.as_str(), KEYED | KEYED_RULED);
    let asks = matches!(
        &*run.entry,
        "place" | worded::ENTRY | handed::ENTRY | by_answer::ENTRY
    ) || states_key;
    if !(asks || ruled::names(&run.entry)) {
        return false;
    }
    let keyed = (host.request)(0).facts.session_key != Identity::NONE;
    let held = held(host).is_some();
    assert!(
        !held || (run.entry == "place" && !ruled::stated(run)),
        "a cell whose request states a hard demand takes the entry `place`, with no rule"
    );
    let other_turn = run.ticketed.by_many()
        || admitted::turn_of(run).is_some()
        || admitted::refuses(run)
        || admitted::states_tenants(run)
        || waited::stated(run).is_some();
    assert!(
        !(held && other_turn),
        "a cell whose request states a hard demand takes no ticket, wait, tenant or refusing limit"
    );
    assert!(
        (host.plain.is_some() || held) && keyed == states_key,
        "the place entry takes a plain cell whose request carries no key, and place_keyed one that carries one"
    );
    assert!(
        !states_key || super::keeps_sessions(),
        "place_keyed takes a cell under a sessions rule: its sessions name the keys"
    );
    ASKED.store(true, Ordering::Relaxed);
    KEYED_ASKED.store(run.entry == KEYED, Ordering::Relaxed);
    KEYED_RULED_ASKED.store(run.entry == KEYED_RULED, Ordering::Relaxed);
    true
}

pub(super) fn lent(host: &Host) -> Option<&'static dyn LentRing> {
    let reads = host.engine.spec().needs().ring;
    let ring = RING.get().filter(|_| reads)?;
    Some(ring)
}

pub(super) fn one<const HANDED: bool, const BY: bool>(
    host: &Host,
    rule: bool,
    ring: Option<&'static dyn LentRing>,
) -> Option<u32> {
    let admits = ruled::admits(rule);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.admits = admits;
        request.ring = ring;
        request
    };
    let mut answer = if BY {
        by_answer::placed(host.engine, &request)
    } else {
        host.engine.place(&request)
    };
    if HANDED {
        let placement = answer.ok()?;
        if placement.owes_events() {
            return handed::over(placement);
        }
        return Some(0);
    }
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

pub(super) fn held(host: &Host) -> Option<Demands> {
    let mut stated = (host.request)(0);
    let demands = stated.constraints.demands;
    stated.constraints.demands = Demands::default();
    (!demands.is_none() && stated.plain().is_some()).then_some(demands)
}

pub(super) fn one_held(
    host: &Host,
    demands: Demands,
    ring: Option<&'static dyn LentRing>,
) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.demands = demands;
        request.ring = ring;
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

pub(super) fn keyed(host: &Host, key: &str) -> Option<u32> {
    keyed_of::<false, false>(host, key)
}

pub(super) fn keyed_sized(host: &Host, key: &str) -> Option<u32> {
    keyed_of::<true, false>(host, key)
}

pub(super) fn keyed_ruled(host: &Host, key: &str) -> Option<u32> {
    keyed_of::<false, true>(host, key)
}

#[inline(always)]
fn keyed_of<const SIZED: bool, const RULED: bool>(host: &Host, key: &str) -> Option<u32> {
    let headers = [(MANUAL_SESSION_HEADER, key)];
    let every: WorkerRule<'static> = &|_| true;
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.headers = &headers;
        if RULED {
            request.admits = Some(every);
        }
        if SIZED {
            request.body_tokens = PROMPT.len() as u32;
        }
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

pub(super) fn asks() -> Option<bool> {
    let asked = ASKED.load(Ordering::Relaxed);
    asked.then(|| ruled::word().is_some())
}

pub(super) fn turn(host: &Host, prompt: &conversations::Turn<'_>, rule: bool) -> Option<u32> {
    turn_of::<false>(host, prompt, rule)
}

pub(super) fn turn_sized(host: &Host, prompt: &conversations::Turn<'_>, rule: bool) -> Option<u32> {
    turn_of::<true>(host, prompt, rule)
}

#[inline(always)]
fn turn_of<const SIZED: bool>(
    host: &Host,
    prompt: &conversations::Turn<'_>,
    rule: bool,
) -> Option<u32> {
    let admits = ruled::admits(rule);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(prompt.tokens);
        request.prompt.entry = Some(prompt);
        request.admits = admits;
        if SIZED {
            request.body_tokens = prompt.tokens.len() as u32;
        }
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    let worker = placement.id().0 as u32;
    if placement.owes_events() {
        said(placement);
    }
    Some(worker)
}

pub(super) const TENANTS: u64 = 1_024;

#[inline]
pub(super) fn of_tenants(host: &Host, seed: u64, tenants: u64) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        // Mix all bits like a host fingerprint and skip zero, which means no tenant.
        request.tenant_hash = (seed % tenants + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

/// The fingerprints of the ids that `--listed-tenants` lists in the spec ([`listed_id`]).
pub(super) fn listed(tenants: u64) -> Vec<u64> {
    let hash = |tenant| Identity::plain(&listed_id(tenant)).hash;
    (0..tenants).map(hash).collect()
}

pub(super) fn listed_id(tenant: u64) -> String {
    format!("t{tenant}")
}

/// [`of_tenants`] for the tenants that the spec lists: a request states one of `listed`.
#[inline]
pub(super) fn of_listed(host: &Host, seed: u64, listed: &[u64]) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.tenant_hash = listed[(seed % listed.len() as u64) as usize];
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

pub(super) fn warm_tenants(run: &Run, warm: u64, decide: &impl Fn(u64) -> Option<u32>) {
    const COUNTERS_PER_LIMIT: u64 = 65_536;
    // A listed tenant's seed is its place in the list: one turn each fills every counter.
    for tenant in 0..run.listed_tenants {
        assert!(decide(tenant).is_some(), "a worker takes it");
    }
    if run.tenants == 0 {
        return;
    }
    if run.tenants > COUNTERS_PER_LIMIT {
        // Caller zero repeats the list's warm-up seeds, so they count only once.
        let turns = run.decisions.saturating_add(CALLER_WARM);
        assert!(
            turns >= warm && turns.saturating_mul(run.callers as u64) <= COUNTERS_PER_LIMIT,
            "--tenants above {COUNTERS_PER_LIMIT} requires at least {warm} turns per caller \
             and at most {COUNTERS_PER_LIMIT} in total, including caller warm-up"
        );
        return;
    }
    for tenant in 0..run.tenants {
        assert!(decide(tenant).is_some(), "a worker takes it");
    }
}

pub(super) const FLOW_LIMIT: u32 = u32::MAX;

pub(super) fn limited(host: &Host, seed: u64, tenant: bool) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        if tenant {
            request.tenant_hash = (seed % TENANTS + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        request
    };
    match host.engine.place(&request) {
        Ok(mut placement) => {
            if placement.owes_events() {
                said(&mut placement);
            }
            Some(0)
        }
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        }) => Some(FLOW_LIMIT),
        Err(_) => None,
    }
}

pub(super) fn limited_lending(host: &Host, seed: u64, tenant: bool) -> Option<u32> {
    let lent = Cell::new(None);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        if tenant {
            request.tenant_hash = (seed % TENANTS + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        request.refusal_block_kept = Some(&lent);
        request
    };
    match host.engine.place(&request) {
        Ok(mut placement) => {
            if placement.owes_events() {
                said(&mut placement);
            }
            Some(0)
        }
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        }) => {
            let block = request.refusal_block();
            black_box(block.expect("a limit's refusal reads the limit's block"));
            Some(FLOW_LIMIT)
        }
        Err(_) => None,
    }
}

#[inline(never)]
pub(super) fn said(placement: &mut Placement<'_>) {
    placement.sent(Side::Single);
    let mut end =
        Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, placement.id());
    end.tokens_in = end_tokens();
    placement.ended(Side::Single, end);
}

pub(super) fn word() -> &'static str {
    if KEYED_RULED_ASKED.load(Ordering::Relaxed) {
        return " entry=place_keyed_ruled";
    }
    if KEYED_ASKED.load(Ordering::Relaxed) {
        return " entry=place_keyed";
    }
    if ASKED.load(Ordering::Relaxed) {
        ruled::word()
            .or_else(worded::word)
            .or_else(handed::word)
            .or_else(by_answer::word)
            .or_else(pair::word)
            .unwrap_or(" entry=place")
    } else {
        pair::word().unwrap_or(" entry=decide_at")
    }
}

pub(super) fn asked_with_lists(run: &Run, names: bool) -> bool {
    let named = run.entry == pair::NAMED;
    assert!(names || !named, "such a cell names no worker");
    let handed = run.entry == handed::ENTRY;
    assert!(names || !handed, "such a cell hands no side on");
    let asked = ruled::names(&run.entry) || named || handed || run.entry == "place";
    ASKED.store(asked, Ordering::Relaxed);
    asked
}

pub(super) mod priority {
    use std::sync::OnceLock;

    use smg_grand_central::{
        document::{PolicySpec, TenantSpec},
        engine::{fingerprint, Demands, HeaderRead, PlaceRequest, WorkerLists},
        policies::consistent_hashing::LentRing,
    };

    use super::super::{Host, Run, MODEL};

    #[derive(Clone, Copy)]
    pub(crate) struct Header {
        word: &'static str,
        value: Option<&'static [u8]>,
    }

    impl Header {
        const NONE: Self = Self {
            word: "none",
            value: None,
        };

        pub(crate) fn named(value: &str) -> Self {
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
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == "x-smg-priority" {
                self.value
            } else {
                None
            }
        }
    }

    pub(crate) struct Table {
        tenants: Box<[u64]>,
        header: Header,
    }

    pub(crate) static TABLE: OnceLock<Table> = OnceLock::new();

    pub(crate) fn named(run: &Run, document: &mut PolicySpec) {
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

    impl Table {
        pub(crate) fn one(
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
                request.prompt.tokens = Some(&super::PROMPT);
                request.prompt.entry = Some(&super::Whole);
                request.demands = demands;
                request.ring = ring;
                request.headers = &self.header;
                request.tenant_hash = tenant;
                request
            };
            let mut answer = host.engine.place(&request);
            let placement = answer.as_mut().ok()?;
            if placement.owes_events() {
                super::said(placement);
            }
            Some(0)
        }
    }

    pub(crate) fn word() -> String {
        let Some(table) = TABLE.get() else {
            return String::new();
        };
        let count = table.tenants.len();
        let header = table.header.word;
        format!(" priority_tenants={count} priority_header={header}")
    }
}
