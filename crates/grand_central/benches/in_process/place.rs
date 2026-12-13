//! `--entry place`: a cell's requests asked through the one call a host
//! makes for a request ([`InProcess::place`]), instead of the engine's
//! entry.
//!
//! It is asked for a cell whose request is plain and carries no key, and
//! for a cell that hands lists of its own ([`asked_with_lists`]): a
//! pair's, or an encode request's whose request states no hard demand.
//! It is asked for a cell whose single request states a hard demand too,
//! where the request is plain but for the demand: the caller states the
//! demand as the cell's request does ([`held`], [`one_held`]).
//! For a plain cell the caller states the model, its list and a prompt of
//! the size the plain request states, and says the dispatch and the end
//! of the placement it is answered. It lends no load snapshot: the engine
//! reads its own. The result line names the entry asked (`entry=`).
//!
//! `--entry place_keyed` asks the one call for a plain cell whose request
//! carries a key ([`keyed`]): the request states the key under the header
//! a sessions rule reads, and the engine derives it, as it does for a
//! gateway's request.
//!
//! Every request of a plain cell states its prompt's entry in a token tree
//! ([`Prompt::entry`]), as a host that lends one states it for each
//! request, and so does a pair's. A cell whose document reads no tree
//! never has it asked: its count is what the stated field costs unread. A
//! cell whose callers hold conversations states each turn's own
//! ([`turn`]).
//!
//! [`InProcess::place`]: smg_grand_central::engine::InProcess::place
//! [`Prompt::entry`]: smg_grand_central::engine::Prompt::entry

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
        WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    tracking::{Outcome, Placement, Side, TransportClass},
};

use super::{
    admitted, by_answer, conversations, end_tokens, handed, pair, ruled, waited, worded, Host, Run,
    MODEL, RING,
};

/// The prompt a request by the one call states: 1,024 token ids, the size
/// the plain request states.
pub(super) static PROMPT: [u32; 1_024] = [0; 1_024];

/// The plain prompt's entry in a token tree: its token ids, under no cache
/// partition. A pair's request by the one call states it too.
pub(super) struct Whole;

impl PromptEntry for Whole {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(&PROMPT), 0))
    }
}

/// The entry of a keyed cell through the one call ([`keyed`]).
pub(super) const KEYED: &str = "place_keyed";

/// The entry `value` names: `decide_at`, the engine's entry, `place`,
/// `place` with a rule ([`ruled::names`]), `place` with a prompt of text
/// ([`worded::ENTRY`]), `place` by a host that lets a request's sides go
/// on another thread ([`handed::ENTRY`]), `place` with a routing key
/// ([`KEYED`]), or `place` by the answer its host holds, with none held
/// ([`by_answer::ENTRY`]).
pub(super) fn named(value: &str) -> String {
    let known = matches!(
        value,
        "decide_at"
            | "place"
            | worded::ENTRY
            | pair::NAMED
            | handed::ENTRY
            | KEYED
            | by_answer::ENTRY
    ) || ruled::names(value);
    assert!(known, "no entry {value}");
    value.to_owned()
}

/// Whether this run's requests go through the one call: what the result
/// line's word says. A run another file measures asks the engine's entry.
static ASKED: AtomicBool = AtomicBool::new(false);

/// Whether this run's requests state a routing key through the one call
/// ([`KEYED`]): what the result line's word says.
static KEYED_ASKED: AtomicBool = AtomicBool::new(false);

/// Whether `run` asks the one call of `host`'s cell. The call here states a
/// model, a list and a prompt's size, and under [`KEYED`] a routing key: a
/// cell whose request carries a key is asked through that entry and no
/// other, and the run stops on a cell of the other kind. So it does under
/// [`KEYED`] on a cell that made no sessions: the keys are theirs.
pub(super) fn asked(run: &Run, host: &Host) -> bool {
    let states_key = run.entry == KEYED;
    let asks = matches!(
        &*run.entry,
        "place" | worded::ENTRY | handed::ENTRY | by_answer::ENTRY
    ) || states_key;
    if !(asks || ruled::names(&run.entry)) {
        return false;
    }
    let keyed = (host.request)(0).facts.session_key != Identity::NONE;
    // A cell whose request is plain but for a hard demand is asked by the
    // entry `place` alone, with no rule: its turn states the demand
    // ([`one_held`]), and no other turn does.
    let held = held(host).is_some();
    assert!(
        !held || (run.entry == "place" && !ruled::stated(run)),
        "a cell whose request states a hard demand takes the entry `place`, with no rule"
    );
    // Nor does its turn take a ticket, a wait or a tenant, and no limit
    // refuses it: a run that asks for one of those turns is refused here,
    // so no result line names a turn that was not run.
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
    // The keys such a run states are its cell's sessions' own: a keyed
    // cell under no sessions rule made none, and is refused by name here.
    assert!(
        !states_key || super::keeps_sessions(),
        "place_keyed takes a cell under a sessions rule: its sessions name the keys"
    );
    ASKED.store(true, Ordering::Relaxed);
    KEYED_ASKED.store(states_key, Ordering::Relaxed);
    true
}

/// The ring `host` lends with each request by the one call: the run's
/// ring under a cell whose document reads one, as a host that keeps rings
/// lends its own with such a request, and none under any other document.
pub(super) fn lent(host: &Host) -> Option<&'static dyn LentRing> {
    let reads = host.engine.spec().needs().ring;
    let ring = RING.get().filter(|_| reads)?;
    Some(ring)
}

/// One request by the one call: the model, the list and a prompt of the
/// plain request's size, and the dispatch and the end said of a placement
/// that owes them. The answer stays where the call wrote it: a placement
/// is not moved. The call answers a worker and no place of the list, so
/// the place this says is the first. With `rule` the request states a
/// route's rule ([`ruled::admits`]), and it lends `ring` ([`lent`]).
///
/// Under `HANDED` the placement that owes them is moved instead, as a host
/// that keeps a side with its send moves it, and let go on another thread
/// ([`handed::over`]). Under `BY` the request is placed by the call of a
/// host that may hold a controller's answer for it, with none held
/// ([`by_answer::placed`]). Every other run's turn is compiled without
/// either.
pub(super) fn one<const HANDED: bool, const BY: bool>(
    host: &Host,
    rule: bool,
    ring: Option<&'static dyn LentRing>,
) -> Option<u32> {
    // The route's rule is read before the request starts. The request then
    // starts in a block of its own, with nothing between its start and its
    // assignments, so that it can be written once.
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

/// The hard demand `host`'s cell states, where its request is plain but
/// for that demand: the one call states the demand for such a cell
/// ([`one_held`]). `None` for a plain cell, and for a cell whose request
/// is not plain for another reason.
pub(super) fn held(host: &Host) -> Option<Demands> {
    let mut stated = (host.request)(0);
    let demands = stated.constraints.demands;
    stated.constraints.demands = Demands::default();
    (!demands.is_none() && stated.plain().is_some()).then_some(demands)
}

/// One request by the one call that states the hard demand of its cell
/// ([`held`]): the model, the list, a prompt of the plain request's size
/// and the demand, as a host states what its request is held to. It lends
/// `ring` ([`lent`]). The dispatch and the end are said of a placement
/// that owes them, as [`one`] says them. A turn of its own: no other
/// cell's turn states a demand.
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

/// One keyed request by the one call: the model, the list, a prompt of
/// the plain request's size and `key` under the header the stock sessions
/// rule reads its routing key from ([`MANUAL_SESSION_HEADER`]), with
/// the dispatch and the end said of a placement that owes them. The engine
/// reads the header and derives the key itself: nothing of the cell's own
/// request is handed on. The call answers a worker and no place of the
/// list, so the place this says is the first.
pub(super) fn keyed(host: &Host, key: &str) -> Option<u32> {
    keyed_of::<false>(host, key)
}

/// [`keyed`] by a host that states the size of each request's body, as a
/// gateway does under a limit of tokens (`--key-body 1`): the count of the
/// prompt's token ids. A limit that states a part of the input charges it by
/// the estimate of its cached part, which reads the naming that a key's pin
/// spares a request of no stated size. A switch of its own asks it, so no
/// other run's keyed request holds a test of a body.
pub(super) fn keyed_sized(host: &Host, key: &str) -> Option<u32> {
    keyed_of::<true>(host, key)
}

/// The one body of a keyed request by the one call ([`keyed`],
/// [`keyed_sized`]): under `SIZED` the request states the size of its
/// body. In line at both, each compiled with its own word.
#[inline(always)]
fn keyed_of<const SIZED: bool>(host: &Host, key: &str) -> Option<u32> {
    let headers = [(MANUAL_SESSION_HEADER, key)];
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.headers = &headers;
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

/// Whether this run's requests go through the one call, for a cell whose
/// callers make their own turns, and whether they state a route's rule
/// then ([`ruled::ENTRY`]).
pub(super) fn asks() -> Option<bool> {
    let asked = ASKED.load(Ordering::Relaxed);
    asked.then(|| ruled::word().is_some())
}

/// One turn of a conversation by the one call: the model, the list, the
/// turn's token ids and its entry in the tree the cell's host lends. The
/// engine hashes the prompt itself here, where the engine's entry is handed
/// the hashes. Says the worker the turn was placed on, by its id's low
/// half: the call answers a worker and no place of the list. With `rule`
/// the turn states a route's rule ([`ruled::admits`]), which a decision
/// made inside the tree asks ahead of the tree's write.
pub(super) fn turn(host: &Host, prompt: &conversations::Turn<'_>, rule: bool) -> Option<u32> {
    turn_of::<false>(host, prompt, rule)
}

/// [`turn`] by a host that states the size of each request's body, as a
/// gateway does under a limit of tokens: the count of the turn's token
/// ids. A limit of tokens charges it, and a limit that states an input
/// kind charges it by the estimate of its cached part. A cell of its own
/// asks it (`cache_aware_body`), so no other cell's turn holds a test of a
/// body.
pub(super) fn turn_sized(host: &Host, prompt: &conversations::Turn<'_>, rule: bool) -> Option<u32> {
    turn_of::<true>(host, prompt, rule)
}

/// The one body of a conversation's turn by the one call ([`turn`],
/// [`turn_sized`]): under `SIZED` the request states the size of its body.
/// In line at both, each compiled with its own word.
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

/// The tenants the requests of a run under `--limit tenant` take turns
/// among: a limit by tenant then holds as many counters.
const TENANTS: u64 = 1_024;

/// One request by the one call that states a tenant: the model, the list,
/// a prompt of the plain request's size, and the fingerprint of the tenant
/// `seed` names among [`TENANTS`]. A run under `--limit tenant` asks it in
/// [`one`]'s place, so no other run's turn holds a test of a tenant.
pub(super) fn of_tenant(host: &Host, seed: u64) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        // Never zero, which states none, and mixed over every bit, as a
        // host's fingerprint is.
        request.tenant_hash = (seed % TENANTS + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

/// [`of_tenant`] among as many tenants as `--tenants` states: under one
/// tenant every request charges one counter. A run under that switch asks
/// it in [`of_tenant`]'s place, so the turn of every other run divides by
/// no stated number.
pub(super) fn of_tenants(host: &Host, seed: u64, tenants: u64) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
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

/// One request by the one call under a limit that refuses it
/// (`--limit-mode refused`): the model, the list, a prompt of the plain
/// request's size, and the tenant's fingerprint that [`of_tenant`] states
/// where `tenant` says so. A budget's first request is placed. Every
/// other is shed under the limits' reason, and a turn answered so counts:
/// no other refusal does.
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
        }) => Some(0),
        Err(_) => None,
    }
}

/// [`limited`] by a host that answers by a refusal's block
/// (`--refusal-block`): the request lends the cell that the engine writes
/// the block in, and a turn that the limit sheds reads the block there. A
/// turn of its own, so no other run's turn lends a cell.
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
            Some(0)
        }
        Err(_) => None,
    }
}

/// The dispatch and the end a host says of a placement, in a function of
/// its own as the engine's entry has one for its guard.
#[inline(never)]
pub(super) fn said(placement: &mut Placement<'_>) {
    placement.sent(Side::Single);
    let mut end =
        Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, placement.id());
    end.tokens_in = end_tokens();
    placement.ended(Side::Single, end);
}

/// The word this file adds at the end of a run's result line: the entry
/// the run's requests went through.
pub(super) fn word() -> &'static str {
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
        " entry=decide_at"
    }
}

/// Whether `run` asks the one call of a cell that hands lists of its own,
/// which its own file runs: a pair's, or an encode request's whose request
/// states no hard demand (its file stops the run on one that states one).
/// Either takes a route's rule, which its file then states
/// ([`ruled::stated`]). A pair's cell names a worker too (`names`), and
/// hands its sides to another thread ([`handed::ENTRY`]): an encode
/// request's does neither, and the run stops on either entry. The result
/// line's word says the entry asked.
pub(super) fn asked_with_lists(run: &Run, names: bool) -> bool {
    let named = run.entry == pair::NAMED;
    assert!(names || !named, "such a cell names no worker");
    let handed = run.entry == handed::ENTRY;
    assert!(names || !handed, "such a cell hands no side on");
    let asked = ruled::names(&run.entry) || named || handed || run.entry == "place";
    ASKED.store(asked, Ordering::Relaxed);
    asked
}

/// Single requests placed under the document's priority table.
pub(super) mod priority {
    use std::sync::OnceLock;

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec, TenantSpec},
        engine::{fingerprint, Demands, HeaderRead, PlaceRequest, WorkerLists},
        policies::consistent_hashing::LentRing,
        stages::StageRegistry,
    };

    use super::super::{Host, Run, MODEL};

    /// The run's word for its priority header and the bytes its requests carry.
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

        /// The header that `--priority-header` names.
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
    pub(crate) struct Table {
        tenants: Box<[u64]>,
        header: Header,
    }

    /// The table that the run's callers share.
    pub(crate) static TABLE: OnceLock<Table> = OnceLock::new();

    /// Writes the run's tenants into `document` and keeps the named tenants'
    /// fingerprints in tenant number order.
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

    /// Applies the document over its cell's catalog. A host whose table names
    /// tenants states each request's tenant.
    pub(crate) fn applied(document: &PolicySpec, catalog: StageRegistry) -> AppliedSpec {
        let catalog = if document.tenants.keys().any(|id| id != "*") {
            catalog.stating_tenants()
        } else {
            catalog
        };
        AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid document")
    }

    impl Table {
        /// One request by the one call under the table: the plain request of
        /// [`super::one`], with the demand its cell states and the ring its
        /// host lends, the run's header, and the tenant that `seed` names
        /// among the table's. A run under `--priority-tenants` asks it in
        /// [`super::one`]'s place, so no other run's turn holds a test of a
        /// table.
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

    /// The words a run under a priority table adds to its result line.
    pub(crate) fn word() -> String {
        let Some(table) = TABLE.get() else {
            return String::new();
        };
        let count = table.tenants.len();
        let header = table.header.word;
        format!(" priority_tenants={count} priority_header={header}")
    }
}
