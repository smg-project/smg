//! `--entry place`: a cell's requests asked through the one call a host
//! makes for a request ([`InProcess::place`]), instead of the engine's
//! entry.
//!
//! It is asked for a cell whose request is plain and carries no key, and
//! for a cell that hands lists of its own ([`asked_with_lists`]): a
//! pair's, or an encode request's whose request states no hard demand.
//! For a plain cell the caller states the model, its list and a prompt of
//! the size the plain request states, and says the dispatch and the end
//! of the placement it is answered. It lends no load snapshot: the engine
//! reads its own. The result line names the entry asked (`entry=`).
//!
//! `--entry place_keyed` asks the one call for a plain cell whose request
//! carries a key ([`keyed`]): the request states the key under the header
//! a sessions rule reads, and the engine derives it, as it does for a
//! gateway's request. A cell under a sessions rule states its sessions'
//! keys. A keyed cell that made no sessions states one of 1,024 keys of the
//! run's own, in the header map a gateway hands the engine, and lends its
//! ring where its document reads one ([`keyed_by_map`]).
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
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        OnceLock,
    },
};

use http::{HeaderMap, HeaderValue};
use smg_grand_central::{
    document::MANUAL_SESSION_HEADER,
    engine::{Identity, PlaceRequest, PromptEntry, TokenKey, WorkerId, WorkerLists},
    policies::consistent_hashing::{Head, LentRing},
    tracking::{Outcome, Placement, Side, TransportClass},
};

use super::{
    by_answer, conversations, handed, pair, ruled, worded, Host, ListOrder, Run, KEYS, MODEL, RING,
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
/// other, and the run stops on a cell of the other kind. Under [`KEYED`] a
/// cell that made no sessions is given the run's own keys ([`maps`]).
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
    assert!(
        host.plain.is_some() && keyed == states_key,
        "the place entry takes a plain cell whose request carries no key, and place_keyed one that carries one"
    );
    // The keys such a run states are its cell's sessions' own. A keyed
    // cell under no sessions rule made none: it states the run's own keys,
    // each in a header map made here, ahead of the first request.
    if states_key && !super::keeps_sessions() {
        MAPS.get_or_init(maps);
    }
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

/// One keyed request by the one call: the model, the list, a prompt of
/// the plain request's size and `key` under the header the stock sessions
/// rule reads its routing key from ([`MANUAL_SESSION_HEADER`]), with
/// the dispatch and the end said of a placement that owes them. The engine
/// reads the header and derives the key itself: nothing of the cell's own
/// request is handed on. The call answers a worker and no place of the
/// list, so the place this says is the first.
pub(super) fn keyed(host: &Host, key: &str) -> Option<u32> {
    let headers = [(MANUAL_SESSION_HEADER, key)];
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.headers = &headers;
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        said(placement);
    }
    Some(0)
}

/// The headers of a keyed cell that made no sessions, one map a routing
/// key ([`keyed_by_map`]).
static MAPS: OnceLock<Vec<HeaderMap>> = OnceLock::new();

/// The run's header maps: one for each of the run's keys ([`KEYS`]), with
/// the key under the header the stock sessions rule reads
/// ([`MANUAL_SESSION_HEADER`]) and nothing else. A key reads
/// `session-NNNNNN`, the form and the length a gateway's bench states: a
/// hash of the key reads each of its letters.
fn maps() -> Vec<HeaderMap> {
    let one = |key: u64| {
        let mut headers = HeaderMap::new();
        let value = HeaderValue::from_str(&format!("session-{key:06}"));
        headers.insert(MANUAL_SESSION_HEADER, value.expect("a header's value"));
        headers
    };
    (0..KEYS).map(one).collect()
}

/// The number `text` ends in, the digits at its end, and none where it
/// ends in no digit. A run's keys end in their own numbers
/// (`session-000123`).
fn numbered(text: &str) -> Option<u64> {
    let digits = text.bytes().rev().take_while(u8::is_ascii_digit).count();
    text[text.len() - digits..].parse().ok()
}

/// The run's ring as a keyed cell that made no sessions lends it
/// ([`lent_by_number`]): the stand-in's list and its walks ([`ListOrder`]),
/// with a key standing at its own number. The engine asks the ring where a
/// key stands, by the one call, and the stand-in answers the first entry
/// for every key: here the keys of a run spread over the list, and nothing
/// is hashed for one. A head of text that ends in digits stands at their
/// number too: under a document whose head is the key's text, the heads
/// spread as the keys do. Every other head stands at its size, as on the
/// stand-in. The cells that stood before this ring are lent the stand-in
/// itself, and count as they did.
#[derive(Debug)]
struct ByNumber(&'static ListOrder);

impl LentRing for ByNumber {
    fn position(&self, key: &str) -> u64 {
        numbered(key).unwrap_or(0)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        match head {
            Head::Text(text) => Some(numbered(text).unwrap_or(text.len() as u64)),
            Head::Tokens(_) => self.0.head_position(head),
        }
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.0.walk(position, take);
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.0.walk_ids(position, take);
    }
}

/// The ring `host` lends with each keyed request of a cell that made no
/// sessions ([`keyed_by_map`]): the run's ring with its keys by number
/// ([`ByNumber`]) under a cell whose document reads one, and none under
/// any other document.
pub(super) fn lent_by_number(host: &Host) -> Option<&'static dyn LentRing> {
    static NUMBERED: OnceLock<ByNumber> = OnceLock::new();
    let reads = host.engine.spec().needs().ring;
    let ring = RING.get().filter(|_| reads)?;
    Some(NUMBERED.get_or_init(|| ByNumber(ring)))
}

/// How many requests [`keyed_by_map`] made so far: the next one's number.
static TURNS: AtomicU64 = AtomicU64::new(0);

/// One keyed request by the one call of a cell that made no sessions: the
/// model, the list, a prompt of the plain request's size and the header
/// map of the turn's key ([`maps`]), with the dispatch and the end said of
/// a placement that owes them. A gateway hands the engine its request's
/// header map so, and the engine reads the key's header there and derives
/// the key itself. It lends `ring` ([`lent_by_number`]): a document that
/// places a key by a ring asks it where the key stands. The call answers a
/// worker and no place of the list, so the place this says is the first.
///
/// The keys come in turn, by the request's own number and not by a turn's
/// seed: the run's first requests then meet every key, each once, as a
/// gateway's bench gives its keys. A seed's mix leaves a few keys unmet
/// past a short run's first requests, and under a rule that pins a key
/// each one met late is a whole decision among the counted ones.
pub(super) fn keyed_by_map(host: &Host, ring: Option<&'static dyn LentRing>) -> Option<u32> {
    let maps = MAPS.get().expect("the run's header maps");
    let turn = TURNS.fetch_add(1, Ordering::Relaxed);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&PROMPT);
        request.prompt.entry = Some(&Whole);
        request.headers = &maps[(turn % KEYS) as usize];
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
    let admits = ruled::admits(rule);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(prompt.tokens);
        request.prompt.entry = Some(prompt);
        request.admits = admits;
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

/// The dispatch and the end a host says of a placement, in a function of
/// its own as the engine's entry has one for its guard.
#[inline(never)]
pub(super) fn said(placement: &mut Placement<'_>) {
    placement.sent(Side::Single);
    let mut end =
        Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, placement.id());
    end.tokens_in = 1_024;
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
