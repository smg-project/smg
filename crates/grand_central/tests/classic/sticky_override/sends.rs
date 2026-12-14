use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

use kv_index::TokenTree;
use smg_grand_central::{
    document::{AppliedSpec, Assignment},
    engine::{
        CacheIndex, CacheIndexes, DecisionEngine, HashSeeds, Identity, InProcess, LendsLists,
        LentList, ListCell, Phase, PlacedBy, PromptHashes, Request, RequestFacts, RequestMaker,
        SessionVerdict, TokenKey, WorkerLists,
    },
    store::GatewayId,
    tracking::{self, DecisionGuard, TransportClass},
};
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load, LoadSnapshot},
    test_support::ready_worker,
    worker::WorkerStatus,
};

use super::{Outcome, Row};

const MODEL: &str = "m";

/// The same policy runs with and without the sticky override.
fn engine(policy: &str, overridden: bool) -> InProcess {
    let row = Row {
        name: policy.into(),
        policy: policy.into(),
        assignment: Assignment::Delegate,
        workers: Vec::new(),
        steps: Vec::new(),
        outcome: Outcome::Sequence(Vec::new()),
    };
    let document = if overridden { row.spec() } else { row.alone() };
    let document = document.expect("the settings' document");
    assert!(
        document
            .admissions
            .values()
            .all(|a| a.load_limits.is_empty()),
        "a load limit would override the worker flag"
    );
    InProcess::new(AppliedSpec::validate(&document).expect("the document validates"))
}

/// A gateway's token tree of the prompts it sent its workers, lent to
/// its engine. The host keeps no index of cache events.
struct Lends(Arc<TokenTree>);

impl CacheIndexes for Lends {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
        Some(Arc::clone(&self.0))
    }
}

/// [`engine`] under a host that lends it a token tree of its own, a
/// page of sixteen tokens: the block of the settings' document.
fn lending(policy: &str, overridden: bool) -> InProcess {
    let engine = engine(policy, overridden);
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    engine.affinity().set_indexes(Arc::new(Lends(tree)));
    engine
}

/// A request stated ahead, with the list its host lends, the reports
/// it hands, and the token ids its host names as the prompt's entry in
/// the token tree it lends, where the request has one.
struct Asks<'a> {
    request: Request<'a>,
    members: LentList<'a>,
    loads: &'a Arc<LoadSnapshot>,
    entry: Option<&'a [u32]>,
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        MODEL
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        Some(self.loads)
    }

    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.entry?), 0))
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members)
    }
}

/// A decision its host holds: its guard, the place of its first target
/// and who placed it.
type Decided<'e> = (DecisionGuard<&'e InProcess>, usize, PlacedBy);

/// A request in flight: the guards of the engines that decided it, the
/// place it went to and its key.
type Sent<'e> = (Vec<DecisionGuard<&'e InProcess>>, usize, &'static str);

/// `list` lent with `cell`, the cell its host keeps beside it: the host
/// states nothing of its workers.
fn lent<'a>(list: &'a Arc<[Arc<dyn Worker>]>, cell: &'a ListCell) -> LentList<'a> {
    LentList::of(list, cell)
}

/// A gateway's side of its engines: one list of worker objects, the
/// reports a decision reads of them, and the requests in flight.
struct Host<'e> {
    list: Arc<[Arc<dyn Worker>]>,
    loads: Arc<LoadSnapshot>,
    /// The instant every report was sampled at. The request `nth` is
    /// decided and sent `nth + 1` milliseconds behind it, so no report
    /// reflects a send.
    start: Instant,
    held: VecDeque<Sent<'e>>,
}

impl<'e> Host<'e> {
    /// A list whose worker `at` reports `queued[at]` tokens waiting and
    /// one request running, which the gateway holds on it.
    fn new(queued: &[i32]) -> Self {
        let list: Arc<[Arc<dyn Worker>]> = (0..queued.len())
            .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
            .collect();
        for worker in list.iter() {
            worker.increment_load();
        }
        let start = Instant::now();
        Self {
            list,
            loads: Self::reports(start, queued),
            start,
            held: VecDeque::new(),
        }
    }

    /// The reports of [`Self::new`], sampled at `start`.
    fn reports(start: Instant, queued: &[i32]) -> Arc<LoadSnapshot> {
        let reports = queued.iter().enumerate().map(|(at, &queued)| {
            let mut report = one_rank_load(queued, 0.1, 1_000.0);
            report.sampled_at = Some(start);
            (format!("http://worker-{at}:8000"), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    }

    fn at(&self, nth: u32) -> Instant {
        self.start + Duration::from_millis(1) * (nth + 1)
    }

    /// The request `nth` of `tokens` prompt tokens under `key`, with no
    /// key where it is empty, decided by `engine` and not sent yet. It
    /// states no prompt.
    fn decide(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
    ) -> Decided<'e> {
        self.decide_prompt(engine, members, asked, None)
    }

    /// [`Self::decide`] for a request that states its prompt: `prompt`
    /// is the hashes of the prompt's blocks, as `engine`'s document
    /// reads a prompt. A header handed its key.
    fn decide_prompt(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
        prompt: Option<&PromptHashes>,
    ) -> Decided<'e> {
        self.decide_keyed(engine, members, asked, prompt, false)
    }

    /// [`Self::decide_prompt`] for a request whose key a header handed,
    /// or its own id where `by_id` says so: the word the one call
    /// states where it derives the key.
    fn decide_keyed(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
        prompt: Option<&PromptHashes>,
        by_id: bool,
    ) -> Decided<'e> {
        self.decide_stated(engine, members, asked, (prompt, None), by_id)
    }

    /// [`Self::decide`] for a request whose host names its prompt's
    /// entry in the token tree it lends `engine`: the prompt's token
    /// ids, `entry`. A header handed its key.
    fn decide_entry(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
        entry: &[u32],
    ) -> Decided<'e> {
        self.decide_stated(engine, members, asked, (None, Some(entry)), false)
    }

    /// A request that states its prompt by its blocks' hashes, by its
    /// entry in a lent token tree, or not at all.
    fn decide_stated(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        (key, tokens, nth): (&'static str, u32, u32),
        (prompt, entry): (Option<&PromptHashes>, Option<&[u32]>),
        by_id: bool,
    ) -> Decided<'e> {
        let session_key = match key {
            "" => Identity::NONE,
            key => Identity::plain(key),
        };
        let mut facts = RequestFacts::default();
        facts.model = MODEL;
        facts.seed = u64::from(nth);
        facts.prompt_tokens = tokens;
        facts.session_key = session_key;
        facts.session_key_from_rid = by_id;
        facts.session_counted = true;
        if let Some(prompt) = prompt {
            prompt.write_to(&mut facts);
        }
        let asks = Asks {
            request: Request::of(b"request", facts),
            members,
            loads: &self.loads,
            entry,
        };
        let decided = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, self.at(nth));
        let guard = decided.expect("a decision");
        // The host takes no other target: its dispatch names the first.
        // A decision no stage and no rule hears of comes with no lease.
        let pick = guard.decision().pick().expect("a pick");
        let first = pick.targets.first().expect("the first target");
        let (place, by) = (first.position as usize, pick.placed_by());
        (guard, place, by)
    }

    /// The request `nth` goes to `place` under `key`: its dispatch is
    /// said to each engine that decided it, by `guards`, and the
    /// gateway counts it once: the worker object's requests, and its
    /// requests of the key. The request stays in flight.
    fn sent(
        &mut self,
        mut guards: Vec<DecisionGuard<&'e InProcess>>,
        (key, nth): (&'static str, u32),
        place: usize,
    ) {
        for guard in &mut guards {
            guard.dispatched(self.at(nth));
        }
        self.list[place].increment_load();
        if !key.is_empty() {
            self.list[place].increment_routing_key_load(key);
        }
        self.held.push_back((guards, place, key));
    }

    /// One request decided by `engine` and sent: the place it went to
    /// and who placed it.
    fn send(
        &mut self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
    ) -> (usize, PlacedBy) {
        let (guard, place, by) = self.decide(engine, members, asked);
        self.sent(vec![guard], (asked.0, asked.2), place);
        (place, by)
    }

    /// A request in flight ends at the instant of the request `nth`:
    /// each engine that decided it hears its completion, and the
    /// gateway takes it off the worker object's counts.
    fn ended(&mut self, (mut guards, place, key): Sent<'e>, nth: u32) {
        let worker = &self.list[place];
        for guard in &mut guards {
            let pick = guard.decision().pick().expect("a pick");
            let served = pick.targets.first().expect("a target").id;
            let outcome = tracking::Outcome::reported(200, TransportClass::Ok)
                .with_served(tracking::Side::Single, served);
            guard.completed(&outcome, self.at(nth));
        }
        worker.decrement_load();
        if !key.is_empty() {
            worker.decrement_routing_key_load(key);
        }
    }
}

/// A pinned request is none of the requests its policy sent. Two
/// workers each report one request running, and the second reports
/// 5,000 tokens waiting. A key's first request of 1,000 tokens goes to
/// the first worker, placed by the policy, and its next request of
/// 10,000 tokens follows the pin. The policy then prices the first
/// worker at the 1,000 tokens it placed there and at one request more
/// that the gateway holds there, at the mean prompt of 1,024 tokens:
/// 3,048 with the running request, under the second worker's 6,024. So
/// a request with no key goes to the first worker. Counted as a send
/// of the policy's, the pinned request would price that worker at
/// 12,024.
///
/// The pinned request still weighs what a request in flight weighs:
/// with 1,500 tokens waiting on the second worker, 2,524 in all, the
/// request with no key goes there. Once the pinned request ends it
/// weighs nothing: the first worker stands at 2,024, and the request
/// with no key goes back to it.
///
/// The gateway's policy hears of no request its sticky map placed
/// (`model_gateway/src/policies/registry.rs:736-739`), and prices a
/// request the gateway holds that it did not place at the mean prompt
/// (`model_gateway/src/policies/least_load.rs:802`). Its `power_of_two`
/// scores with the same credit
/// (`model_gateway/src/policies/power_of_two.rs:28`). No sheet records
/// either under the override with a pinned request of a stated size,
/// so this case states the rule.
#[test]
fn a_pinned_request_is_none_of_the_requests_its_policy_sent() {
    for policy in ["least_load", "power_of_two"] {
        let engine = engine(policy, true);
        let mut host = Host::new(&[0, 5_000]);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        let first = host.send(&engine, members, ("k1", 1_000, 0));
        assert_eq!(first, (0, PlacedBy::Stages), "{policy}: a new key");
        let pinned = host.send(&engine, members, ("k1", 10_000, 1));
        assert_eq!(pinned, (0, PlacedBy::Rule), "{policy}: its pin");
        let (_, place, _) = host.decide(&engine, members, ("", 1_000, 2));
        assert_eq!(
            place, 0,
            "{policy}: the pinned request is no send of the policy's"
        );
        host.loads = Host::reports(host.start, &[0, 1_500]);
        let (_, place, _) = host.decide(&engine, members, ("", 1_000, 3));
        assert_eq!(
            place, 1,
            "{policy}: the pinned request weighs as one in flight"
        );
        let pinned = host.held.pop_back().expect("the pinned request");
        host.ended(pinned, 4);
        let (_, place, _) = host.decide(&engine, members, ("", 1_000, 4));
        assert_eq!(place, 0, "{policy}: an ended pinned request weighs nothing");
    }
}

/// Each key's leading pin, kept by the host's own book as the gateway's
/// rule moves it under `delegate`
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`). The
/// book reads the gateway's counts and the place a request went to,
/// and no word of the engine it is held against. No worker a key is
/// pinned on stops taking requests in these cases, so a key's leading
/// pin is the one pin its rule reads.
#[derive(Default)]
struct Pins(HashMap<&'static str, usize>);

impl Pins {
    /// Whether the worker at `at` carries two of `key`'s requests, the
    /// cap of the override's rule.
    fn at_cap(host: &Host<'_>, key: &str, at: usize) -> bool {
        host.list[at].routing_key_inflight(key) >= 2
    }

    /// The place of `key`'s leading pin, and whether that worker stands
    /// at the cap.
    fn of(&self, host: &Host<'_>, key: &str) -> (Option<usize>, bool) {
        let pin = self.0.get(key).copied();
        (pin, pin.is_some_and(|at| Self::at_cap(host, key, at)))
    }

    /// The gateway's rule for a request of `key`, held against the
    /// place it went to and who placed it. A request the rule placed
    /// followed the key's leading pin, under its cap
    /// (`model_gateway/src/policies/registry.rs:736-739`). A keyed
    /// request the policy placed had no pin, or its pin at the cap
    /// (`:740-748`, `:769-780`). Whether the pin stood at its cap.
    fn rule(&self, host: &Host<'_>, key: &str, (place, by): (usize, PlacedBy)) -> bool {
        let (pin, at_cap) = self.of(host, key);
        if by == PlacedBy::Rule {
            assert_eq!(
                Some(place),
                pin,
                "{key:?}: the rule follows the leading pin"
            );
            assert!(!at_cap, "{key:?}: a pin at its cap is no pin to follow");
        } else {
            assert!(
                key.is_empty() || pin.is_none() || at_cap,
                "{key:?}: the policy is asked of a pin under its cap"
            );
        }
        at_cap
    }

    /// The request of `key` goes to `place`: the gateway's write of the
    /// key's pin, read ahead of the request's own count. A key with no
    /// pin pins the worker its policy picked (`:774-779`). A pin moves
    /// to another worker that stands under the cap, and to none at it
    /// (`:758-760`). The decision's `verdict` is held to that write: it
    /// states a pin where the key's leading pin is `place` behind the
    /// write, and none where the pin stayed on another worker.
    fn sent(&mut self, host: &Host<'_>, key: &'static str, place: usize, verdict: SessionVerdict) {
        if key.is_empty() {
            return;
        }
        let pin = self.0.get(key).copied();
        if pin.is_none_or(|pin| pin != place && !Self::at_cap(host, key, place)) {
            self.0.insert(key, place);
        }
        assert_eq!(
            verdict != SessionVerdict::None,
            self.0.get(key) == Some(&place),
            "{key:?}: {verdict:?} at {place} with the pin {pin:?}"
        );
    }
}

/// The verdict a held decision states of its key.
fn verdict(guard: &DecisionGuard<&InProcess>) -> SessionVerdict {
    guard.decision().pick().expect("a pick").session_verdict
}

/// A prompt as a request states it: the number of the key's first
/// prompt where it grows that one, and its own number.
type Stated = (Option<u32>, u32);

/// `least_load` under the override, which no sheet of the gateway
/// records, held to the gateway's rule
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`) by a twin
/// engine that runs the policy alone over the same worker objects. The
/// twin is asked, and told a dispatch, wherever the gateway asks its
/// policy: at a key's first request, at a key's request with two of its
/// requests on its pin's worker, and at a request with no key. It is
/// not asked at a pinned request and hears of none. So the two engines
/// hold one count of sends, and each request the policy places goes to
/// one worker under both, behind pinned requests of 500 to 20,000
/// tokens. From the ninth request on the oldest request in flight ends
/// ahead of every second decision, a pinned one or one the policy
/// placed, so the two engines agree behind ends too, and a key still
/// meets its cap. Each request is held to the gateway's rule by the
/// key's leading pin ([`Pins::rule`]), and each decision's verdict to
/// the gateway's write of that pin ([`Pins::sent`]). Over three workers
/// and over sixteen.
#[test]
fn least_load_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16] {
        let (keyed, alone) = (engine("least_load", true), engine("least_load", false));
        let queued: Vec<i32> = (0..workers).map(|at| at * 700).collect();
        let mut host = Host::new(&queued);
        // One list with its cell, lent to both engines: each reads its
        // own value of it.
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        let mut pins = Pins::default();
        let (mut pinned, mut behind, mut ended, mut capped) = (0, 0, 0, 0);
        for nth in 0..48_u32 {
            if nth >= 8 && nth % 2 == 0 {
                let oldest = host.held.pop_front().expect("a request in flight");
                ended += u32::from(oldest.0.len() == 1);
                host.ended(oldest, nth);
            }
            let key = ["k0", "k1", "k2", "k3", "k4", ""][nth as usize % 6];
            let tokens = [1_000, 12_000, 3_000, 20_000, 500][nth as usize % 5];
            let (guard, place, by) = host.decide(&keyed, members, (key, tokens, nth));
            let at_cap = pins.rule(&host, key, (place, by));
            pins.sent(&host, key, place, verdict(&guard));
            let mut guards = vec![guard];
            if by == PlacedBy::Rule {
                pinned += 1;
            } else {
                let (asked, twin_place, _) = host.decide(&alone, members, ("", tokens, nth));
                assert_eq!(
                    place, twin_place,
                    "{workers} workers: request {nth}, {key:?}"
                );
                guards.push(asked);
                behind += u32::from(pinned > 0);
                capped += u32::from(at_cap);
            }
            host.sent(guards, (key, nth), place);
        }
        assert!(
            pinned >= 8 && behind >= 8 && ended >= 8 && capped >= 8,
            "{workers} workers: {pinned} pinned requests, {behind} placed behind one, \
             {ended} pinned requests ended, {capped} keyed requests at their pin's cap"
        );
    }
}

/// The gateway's rotation under `round_robin`, kept by the host's own
/// book as its policy turns it
/// (`model_gateway/src/policies/round_robin.rs:142-168`). A request
/// takes the list's next row. Where that worker takes no request, it
/// takes the next of the rotation of the workers that do, and the
/// list's rotation has moved on all the same. A rotation starts where
/// its policy object first sights it, which no engine repeats, so the
/// book keeps every pair of starts the placements so far allow: the
/// list's rotation's, and the other's.
struct Turns(Vec<(usize, usize)>);

impl Turns {
    /// Every pair of starts over a list of `workers` rows.
    fn over(workers: usize) -> Self {
        let starts = (0..workers).flat_map(|row| (0..workers).map(move |turn| (row, turn)));
        Self(starts.collect())
    }

    /// A request the policy placed went to `place`, in a list whose
    /// workers `ready` take requests: the starts that put it there
    /// stay, each a turn on. Whether any stays.
    fn placed(&mut self, ready: &[bool], place: usize) -> bool {
        let kept: Vec<usize> = (0..ready.len()).filter(|&at| ready[at]).collect();
        self.0.retain_mut(|(row, turn)| {
            let at = *row % ready.len();
            *row += 1;
            if ready[at] {
                return at == place;
            }
            *turn += 1;
            kept[(*turn - 1) % kept.len()] == place
        });
        !self.0.is_empty()
    }
}

/// `round_robin` under the override, which no sheet of the gateway
/// records, held to the gateway's rule
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`) by a twin
/// engine that runs the policy alone over the same worker objects, as
/// `least_load` is above. The gateway asks one policy object for a
/// request with no key, for a key's first request and for a key at its
/// pin's cap (`:664`, `:774`, `:745`), and not for a request that
/// follows its pin (`:736-739`). So the three kinds take the turns of
/// one rotation, and the twin, asked wherever the gateway asks its
/// policy, turns its own in step: each request the policy places goes
/// to one worker under both.
///
/// Each of those requests is held to the gateway's rotation too
/// ([`Turns`]). Behind the first request, the worker two rows on takes
/// no request for a third of the run: the list's rotation lands on its
/// row at once, and no key is pinned on it. Over three workers, under
/// the size a rotation drew its turn from before, over sixteen, at it,
/// and over sixty-four. Each request is held to the gateway's rule by
/// the key's leading pin ([`Pins::rule`]), and each decision's verdict
/// to the gateway's write of that pin ([`Pins::sent`]).
#[test]
fn round_robin_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16, 64] {
        let (keyed, alone) = (engine("round_robin", true), engine("round_robin", false));
        let mut host = Host::new(&vec![0; workers]);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        let (mut pins, mut turns) = (Pins::default(), Turns::over(workers));
        // The workers that take requests, and the one that takes none
        // for a while.
        let (mut ready, mut refused) = (vec![true; workers], None);
        let (mut pinned, mut capped, mut ended) = (0, 0, 0);
        // The requests the policy placed while a worker took none.
        let mut passed = 0;
        for nth in 0..96_u32 {
            if nth == 32 {
                let at: usize = refused.take().expect("a refused worker");
                host.list[at].set_status(WorkerStatus::Ready);
                ready[at] = true;
            }
            if nth >= 8 && nth % 2 == 0 {
                let oldest = host.held.pop_front().expect("a request in flight");
                ended += u32::from(oldest.0.len() == 1);
                host.ended(oldest, nth);
            }
            let key = ["k0", "k1", "k2", "k3", "k4", ""][nth as usize % 6];
            let (guard, place, by) = host.decide(&keyed, members, (key, 1_000, nth));
            let at_cap = pins.rule(&host, key, (place, by));
            pins.sent(&host, key, place, verdict(&guard));
            let mut guards = vec![guard];
            if by == PlacedBy::Rule {
                pinned += 1;
            } else {
                let (twin, twin_place, _) = host.decide(&alone, members, ("", 1_000, nth));
                assert_eq!(
                    place, twin_place,
                    "{workers} workers: request {nth}, {key:?}"
                );
                guards.push(twin);
                assert!(
                    turns.placed(&ready, place),
                    "{workers} workers: request {nth}, {key:?}, on {place}: no start of the \
                     gateway's two rotations puts it there"
                );
                capped += u32::from(at_cap);
                passed += u32::from(refused.is_some());
            }
            host.sent(guards, (key, nth), place);
            if nth == 0 {
                let at = (place + 2) % workers;
                host.list[at].set_status(WorkerStatus::NotReady);
                (ready[at], refused) = (false, Some(at));
            }
        }
        assert!(
            pinned >= 8 && capped >= 8 && ended >= 8 && passed >= 8,
            "{workers} workers: {pinned} pinned requests, {capped} keyed requests at their \
             pin's cap, {ended} pinned requests ended, {passed} requests placed while a \
             worker took none"
        );
    }
}

/// Two requests of a key that meet its pin at the cap, the second
/// decided ahead of the first's dispatch, go to one worker. The
/// gateway's sticky map moves a pin where it selects the worker, ahead
/// of the request's dispatch (`select_sticky` in
/// `model_gateway/src/policies/registry.rs`: `pin_front` behind the
/// policy's pick for a pin over its cap). So the key's next request
/// follows the moved pin under its cap, and the policy is not asked
/// again. Under `round_robin` a second ask takes the rotation's next
/// turn: the key's requests would spread over a third worker, and the
/// key would lead with that one from then on.
#[test]
fn a_capped_keys_requests_follow_the_move_decided_ahead_of_its_dispatch() {
    let engine = engine("round_robin", true);
    let mut host = Host::new(&[0; 4]);
    let (list, cell) = (Arc::clone(&host.list), ListCell::default());
    let members = lent(&list, &cell);
    let mut pins = Pins::default();
    // Two requests of the key fill its pin's worker to the cap.
    for nth in 0..2 {
        let (guard, place, by) = host.decide(&engine, members, ("k1", 1_000, nth));
        pins.rule(&host, "k1", (place, by));
        pins.sent(&host, "k1", place, verdict(&guard));
        host.sent(vec![guard], ("k1", nth), place);
    }
    let (first, _) = pins.of(&host, "k1");
    // The third meets the cap: the policy places it on another worker,
    // and the gateway's map moves the pin there as it selects.
    let (third, moved, by) = host.decide(&engine, members, ("k1", 1_000, 2));
    assert!(
        pins.rule(&host, "k1", (moved, by)),
        "the pin stands at its cap"
    );
    assert_ne!(Some(moved), first, "the rotation's next turn");
    pins.sent(&host, "k1", moved, verdict(&third));
    // The fourth is decided ahead of the third's dispatch.
    let (fourth, place, by) = host.decide(&engine, members, ("k1", 1_000, 3));
    assert_eq!(
        (place, by),
        (moved, PlacedBy::Rule),
        "the fourth follows the pin the third's decision moved"
    );
    pins.rule(&host, "k1", (place, by));
    pins.sent(&host, "k1", place, verdict(&fourth));
    host.sent(vec![third], ("k1", 2), moved);
    host.sent(vec![fourth], ("k1", 3), place);
    // Behind both dispatches, and one end on that worker, the key leads
    // with the worker it moved to.
    let last = host.held.pop_back().expect("the fourth request");
    host.ended(last, 4);
    let (fifth, place, by) = host.decide(&engine, members, ("k1", 1_000, 4));
    assert_eq!(
        (place, by),
        (moved, PlacedBy::Rule),
        "the key leads with the worker it moved to"
    );
    pins.rule(&host, "k1", (place, by));
    pins.sent(&host, "k1", place, verdict(&fifth));
}

/// `cache_aware` under the override, which no sheet of the gateway
/// records, held to the gateway's rule
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`) by a twin
/// engine that runs the policy alone over the same worker objects, as
/// `least_load` is above. The gateway's policy writes a prompt for the
/// worker it placed the request on, and it is not asked at a pinned
/// request (`:736-739`). So the twin is asked, and writes a prompt,
/// wherever the engine under the override does: no pinned request's
/// prompt is in either tree, and each request the policy places goes
/// to one worker under both.
///
/// Each engine's host lends it a token tree of its own, as a gateway
/// lends its policy's ([`lending`]), and names each prompt's token ids
/// as its entry there. Under a tree index a decision of this policy
/// reads no record of its own: under a host that lends no tree it is
/// named no holder.
///
/// Under its cap, and at it on even rounds, a key's request states a
/// prompt of its own. At the cap on odd rounds it grows the key's first
/// prompt, as a session grows one prefix: that prompt whole, then a
/// tail of its own. A request with no key repeats an earlier prompt, a
/// pinned request's on even rounds and one the policy placed on odd
/// rounds:
///
/// - A pinned request's prompt is in no tree, so the policy places
///   its repeat as a prompt nobody was sent, and on another worker than
///   the pin's more often than not. An engine that stored the pinned
///   request would send the repeat to the pin's worker, and its twin
///   would not.
/// - A prompt the policy placed goes back to its worker.
/// - A prompt that grows the key's first one goes, at the cap, where
///   the policy finds that prefix: on the pinned worker again more
///   often than a prompt of its own does. There the request goes over
///   the cap, and the pin stays (`:740-761`).
///
/// Each request is held to the gateway's rule by the key's leading pin
/// ([`Pins::rule`]), and each decision's verdict to the gateway's write
/// of that pin ([`Pins::sent`]). Over three workers and over sixteen.
#[test]
fn cache_aware_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16] {
        let (keyed, alone) = (lending("cache_aware", true), lending("cache_aware", false));
        let queued: Vec<i32> = (0..workers).map(|at| at * 700).collect();
        let mut host = Host::new(&queued);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        // A prompt of its own: 1,024 tokens no other prompt holds. A
        // prompt that grows a key's first one: that prompt whole, then
        // 256 tokens of its own. Its token ids are its entry in each
        // engine's lent tree.
        let prompt = |(first, of): Stated| -> Vec<u32> {
            let own = if first.is_some() { 256 } else { 1_024 };
            let head = first.map_or(0..0, |first| first * 100_000..first * 100_000 + 1_024);
            head.chain(of * 100_000..of * 100_000 + own).collect()
        };
        let mut pins = Pins::default();
        // Each key's first request, by its number.
        let mut firsts: HashMap<&str, u32> = HashMap::new();
        // The prompts of the pinned requests and of the requests the
        // policy placed, each with the place it went to.
        let (mut kept, mut told) = (VecDeque::new(), VecDeque::new());
        let (mut pinned, mut capped, mut ended) = (0, 0, 0);
        // Each reading beside the count of requests it is read of: the
        // repeats of a pinned request's prompt placed off the pin's
        // worker, the repeats of a placed prompt sent back to its
        // worker, and the prompts placed at the cap on the pinned
        // worker again, the grown ones and those of their own.
        let (mut elsewhere, mut back) = ((0, 0), (0, 0));
        let (mut grown, mut own) = ((0, 0), (0, 0));
        for nth in 0..96_u32 {
            if nth >= 8 && nth % 2 == 0 {
                let oldest = host.held.pop_front().expect("a request in flight");
                ended += u32::from(oldest.0.len() == 1);
                host.ended(oldest, nth);
            }
            let key = ["k0", "k1", "k2", "k3", "k4", ""][nth as usize % 6];
            let odd = nth / 6 % 2 == 1;
            // A request with no key repeats a prompt: a pinned
            // request's on even rounds, one the policy placed on odd
            // rounds.
            let repeated = match (key, odd) {
                ("", false) => kept.pop_front(),
                ("", true) => told.pop_front(),
                _ => None,
            };
            // A key's request at its pin's cap grows the key's first
            // prompt on odd rounds. Every other states one of its own.
            let (pin, at_cap) = pins.of(&host, key);
            let first = *firsts.entry(key).or_insert(nth);
            let grows = at_cap && odd;
            let stated: Stated = match repeated {
                Some((stated, _)) => stated,
                None => (grows.then_some(first), nth),
            };
            let tokens = if stated.0.is_some() { 1_280 } else { 1_024 };
            let entry = prompt(stated);
            let asked = (key, tokens, nth);
            let (guard, place, by) = host.decide_entry(&keyed, members, asked, &entry);
            pins.rule(&host, key, (place, by));
            pins.sent(&host, key, place, verdict(&guard));
            let mut guards = vec![guard];
            if by == PlacedBy::Rule {
                pinned += 1;
                kept.push_back((stated, place));
            } else {
                let asked = ("", tokens, nth);
                let (twin, twin_place, _) = host.decide_entry(&alone, members, asked, &entry);
                assert_eq!(
                    place, twin_place,
                    "{workers} workers: request {nth}, {key:?}"
                );
                guards.push(twin);
                capped += u32::from(at_cap);
                let read = |(hits, of): (u32, u32), hit: bool| (hits + u32::from(hit), of + 1);
                if grows {
                    grown = read(grown, Some(place) == pin);
                } else if at_cap {
                    own = read(own, Some(place) == pin);
                }
                match repeated {
                    Some((_, at)) if odd => back = read(back, place == at),
                    Some((_, at)) => elsewhere = read(elsewhere, place != at),
                    None => told.push_back((stated, place)),
                }
            }
            host.sent(guards, (key, nth), place);
        }
        let floors = pinned >= 8 && capped >= 8 && ended >= 8;
        let readings = elsewhere.0 >= 4 && back.0 >= 4 && grown.0 >= 4;
        // A grown prompt takes the pinned worker again more often than
        // a prompt of its own: the prefix places it, not the load.
        let by_prefix = grown.0 * own.1 > own.0 * grown.1;
        assert!(
            floors && readings && by_prefix,
            "{workers} workers: {pinned} pinned requests, {capped} keyed requests at their \
             pin's cap, {ended} pinned requests ended, {elsewhere:?} repeats of a pinned \
             request's prompt placed off its pin's worker, {back:?} repeats of a placed \
             prompt sent back to its worker, {grown:?} grown prompts and {own:?} prompts of \
             their own placed at the cap on the pinned worker again"
        );
    }
}

/// `prefix_hash` under the override, which no sheet of the gateway
/// records, held to the gateway's rule
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`) by a twin
/// engine that runs the policy alone over the same worker objects. The
/// gateway asks its policy at a key's first request and at a key's
/// request with two of its requests on its pin's worker (`:832`,
/// `:803`). The policy hashes the key a header handed and places every
/// other request by its prompt
/// (`model_gateway/src/policies/prefix_hash.rs:384`, `:387-412`): it
/// never reads the key the request's own id hands. So the twin is asked
/// with the key where a header handed it and with no key where the
/// request's own id did, each time with the request's prompt, and each
/// request the policy places goes to one worker under both engines.
///
/// Two keys of each source take turns with a request that carries
/// none, and each request states a prompt of its own. The first worker
/// holds twenty requests more than the others, so the ring's load bound
/// passes it over under both engines. From the ninth request on the
/// oldest request in flight ends ahead of every second decision, and a
/// key still meets its cap. Each request is held to the gateway's rule
/// by the key's leading pin ([`Pins::rule`]), and each decision's
/// verdict to the gateway's write of that pin ([`Pins::sent`]). Over
/// three workers and over sixteen.
#[test]
fn prefix_hash_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16] {
        let (keyed, alone) = (engine("prefix_hash", true), engine("prefix_hash", false));
        let mut host = Host::new(&vec![0; workers]);
        for _ in 0..20 {
            host.list[0].increment_load();
        }
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        // A prompt of its own: 1,024 tokens no other prompt holds,
        // hashed as each engine's document reads a prompt.
        let prompt = |engine: &InProcess, of: u32| {
            let tokens: Vec<u32> = (of * 100_000..of * 100_000 + 1_024).collect();
            engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN)
        };
        let mut pins = Pins::default();
        let (mut pinned, mut capped) = (0, 0);
        // The requests the policy placed, by who handed their key: a
        // header, the request's own id, nobody.
        let mut placed = [0_u32; 3];
        for nth in 0..96_u32 {
            if nth >= 8 && nth % 2 == 0 {
                let oldest = host.held.pop_front().expect("a request in flight");
                host.ended(oldest, nth);
            }
            let turns = [
                ("h0", false),
                ("i0", true),
                ("h1", false),
                ("i1", true),
                ("", false),
            ];
            let (key, by_id) = turns[nth as usize % turns.len()];
            let hashes = prompt(&keyed, nth);
            let asked = (key, 1_024, nth);
            let (guard, place, by) =
                host.decide_keyed(&keyed, members, asked, Some(&hashes), by_id);
            let at_cap = pins.rule(&host, key, (place, by));
            pins.sent(&host, key, place, verdict(&guard));
            let mut guards = vec![guard];
            if by == PlacedBy::Rule {
                pinned += 1;
            } else {
                // The policy alone is handed a header's key, and never
                // the id's.
                let twin_key = if by_id { "" } else { key };
                let hashes = prompt(&alone, nth);
                let asked = (twin_key, 1_024, nth);
                let (twin, twin_place, _) =
                    host.decide_prompt(&alone, members, asked, Some(&hashes));
                assert_eq!(
                    place, twin_place,
                    "{workers} workers: request {nth}, {key:?}"
                );
                guards.push(twin);
                capped += u32::from(at_cap);
                placed[if key.is_empty() {
                    2
                } else {
                    usize::from(by_id)
                }] += 1;
            }
            host.sent(guards, (key, nth), place);
        }
        let floors = pinned >= 8 && capped >= 8 && placed.iter().all(|&count| count >= 8);
        assert!(
            floors,
            "{workers} workers: {pinned} pinned requests, {capped} keyed requests at their \
             pin's cap, {placed:?} requests the policy placed by a header's key, by an id's \
             and with none"
        );
    }
}

/// The ring's load bound moves a pin at its cap. A header's key is
/// pinned on its ring owner, which holds some requests more than each
/// other worker. With two requests of the key on its worker the gateway
/// asks the policy again
/// (`model_gateway/src/policies/registry.rs:802-803`), and the policy
/// counts those two with the worker's others. Where they put the owner
/// past the bound the lookup walks on, and the gateway moves the key's
/// pin to that worker, which stands under the cap (`:816-818`). Where
/// they do not, the policy answers the owner again and the pin stays.
///
/// The owner's lead runs from none to thirty requests. Under each, four
/// requests of the key stay in flight, and each is held to the gateway's
/// rule ([`Pins::rule`], [`Pins::sent`]) and, where the policy places
/// it, to the policy alone. Both rows occur: a pin that stays at its
/// cap, and a pin the bound moves off the key's owner, which the key's
/// next request follows.
#[test]
fn the_rings_load_bound_moves_a_pin_at_its_cap() {
    const KEY: &str = "h0";
    let prompt = |engine: &InProcess, of: u32| {
        let tokens: Vec<u32> = (of * 100_000..of * 100_000 + 1_024).collect();
        engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN)
    };
    // The key's owner: where the policy alone sends it over workers of
    // one load.
    let owner = {
        let alone = engine("prefix_hash", false);
        let host = Host::new(&[0; 4]);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let hashes = prompt(&alone, 0);
        let asked = (KEY, 1_024, 0);
        let (_, place, _) = host.decide_prompt(&alone, lent(&list, &cell), asked, Some(&hashes));
        place
    };
    let (mut stayed, mut moved) = (0, 0);
    for lead in 0..=30 {
        // Engines of their own under each lead: no pin of another lead
        // stands in the rule's table.
        let (keyed, alone) = (engine("prefix_hash", true), engine("prefix_hash", false));
        let mut host = Host::new(&[0; 4]);
        for _ in 0..lead {
            host.list[owner].increment_load();
        }
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        let mut pins = Pins::default();
        let mut places = Vec::new();
        for nth in 0..4_u32 {
            let hashes = prompt(&keyed, nth);
            let asked = (KEY, 1_024, nth);
            let (guard, place, by) =
                host.decide_keyed(&keyed, members, asked, Some(&hashes), false);
            let at_cap = pins.rule(&host, KEY, (place, by));
            pins.sent(&host, KEY, place, verdict(&guard));
            let mut guards = vec![guard];
            if by != PlacedBy::Rule {
                let hashes = prompt(&alone, nth);
                let (twin, twin_place, _) =
                    host.decide_prompt(&alone, members, asked, Some(&hashes));
                assert_eq!(place, twin_place, "a lead of {lead}: request {nth}");
                guards.push(twin);
            }
            host.sent(guards, (KEY, nth), place);
            places.push((place, by, at_cap));
        }
        // The key's second request follows its pin, and its third meets
        // the cap there: the policy is asked.
        let pin = places[0].0;
        assert_eq!(places[1], (pin, PlacedBy::Rule, false), "a lead of {lead}");
        let (third, by, at_cap) = places[2];
        assert!(
            at_cap && by == PlacedBy::Stages,
            "a lead of {lead}: {places:?}"
        );
        if third == pin {
            stayed += 1;
        } else if pin == owner {
            // The owner took the key's first request and not its third:
            // the key's own two requests put it past the bound.
            moved += 1;
            assert_eq!(
                places[3],
                (third, PlacedBy::Rule, false),
                "a lead of {lead}"
            );
        }
    }
    assert!(
        stayed >= 1 && moved >= 1,
        "{stayed} leads keep the pin at its cap, {moved} move it off the key's owner"
    );
}

/// A pinned worker over its thresholds passes its key on under the
/// prefix ring. The gateway lifts the overload veto for a request its
/// policy places by session key, and the plain ring's is the one policy
/// that says so (`model_gateway/src/routers/common/placement.rs:1406`,
/// `model_gateway/src/policies/consistent_hashing.rs:262`). Under
/// `prefix_hash` its sticky map reads a pin on such a worker as no pin
/// to follow, asks the policy, and moves the key's pin to its pick
/// (`model_gateway/src/policies/registry.rs:791-793`, `:827-837`). The
/// engine does the same: the ring's prefix form keeps no key over that
/// veto.
///
/// A key's requests end one by one, so its cap is never met, and each
/// states the key's one prompt. The first is the policy's and the
/// second follows its pin. With the pinned worker over its thresholds
/// the third goes where the policy alone sends it past that worker,
/// asked with a header's key, or with no key where the id handed it.
/// The fourth follows the new pin, though the first worker is under its
/// thresholds again.
#[test]
fn a_pinned_worker_over_its_thresholds_passes_its_key_on_under_the_prefix_ring() {
    let (keyed, alone) = (engine("prefix_hash", true), engine("prefix_hash", false));
    let mut host = Host::new(&[0; 8]);
    let (list, cell) = (Arc::clone(&host.list), ListCell::default());
    let members = lent(&list, &cell);
    let tokens: Vec<u32> = (7_000_000..7_001_024).collect();
    let prompt =
        |engine: &InProcess| engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let mut nth = 0_u32;
    for (key, by_id) in [("h0", false), ("i0", true)] {
        let mut places = Vec::new();
        for step in 0..4 {
            if step >= 2 {
                let first: usize = places[0];
                host.list[first].set_overloaded(step == 2);
            }
            let hashes = prompt(&keyed);
            let asked = (key, 1_024, nth);
            let (guard, place, by) =
                host.decide_keyed(&keyed, members, asked, Some(&hashes), by_id);
            let pinned = verdict(&guard) != SessionVerdict::None;
            assert!(pinned, "{key:?}: request {step} states no pin");
            // The policy places the first request and the third, and
            // the rule the two behind them.
            let by_policy = step % 2 == 0;
            let expected = if by_policy {
                PlacedBy::Stages
            } else {
                PlacedBy::Rule
            };
            assert_eq!(by, expected, "{key:?}: request {step}");
            let mut guards = vec![guard];
            if by_policy {
                // The policy alone is handed a header's key, and never
                // the id's.
                let twin_key = if by_id { "" } else { key };
                let hashes = prompt(&alone);
                let asked = (twin_key, 1_024, nth);
                let (twin, twin_place, _) =
                    host.decide_prompt(&alone, members, asked, Some(&hashes));
                assert_eq!(place, twin_place, "{key:?}: request {step}");
                guards.push(twin);
            }
            host.sent(guards, (key, nth), place);
            let sent = host.held.pop_front().expect("the request in flight");
            host.ended(sent, nth + 1);
            places.push(place);
            nth += 2;
        }
        let (first, moved) = (places[0], places[2]);
        assert_ne!(
            moved, first,
            "{key:?}: a worker over its thresholds takes no request of its key"
        );
        assert_eq!(places, [first, first, moved, moved], "{key:?}");
    }
}
