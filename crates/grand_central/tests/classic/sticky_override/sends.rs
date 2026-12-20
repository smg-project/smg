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

/// An engine for `policy` under the sticky override (`delegate`) when `overridden`, else alone.
/// The twin without the override gets no decision or dispatch for a pin hit.
/// Both engines must agree on policy picks over shared workers, even after requests end.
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

/// The host lends a tree of sent prompts without a cache-event index.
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

/// Give each engine its own tree with 16-token pages to match the spec's block size.
/// Here `cache_aware` reads no private record of holders and finds none without a lent tree.
fn lending(policy: &str, overridden: bool) -> InProcess {
    let engine = engine(policy, overridden);
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    engine.affinity().set_indexes(Arc::new(Lends(tree)));
    engine
}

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

/// The index is the first target's position. The host hasn't dispatched the request.
type Decided<'e> = (DecisionGuard<&'e InProcess>, usize, PlacedBy);

/// All guards for one in-flight request, its worker position and its key.
type Sent<'e> = (Vec<DecisionGuard<&'e InProcess>>, usize, &'static str);

/// Lend each list with its own cell and no extra worker facts. Engines read one value per spec.
fn lent<'a>(list: &'a Arc<[Arc<dyn Worker>]>, cell: &'a ListCell) -> LentList<'a> {
    LentList::of(list, cell)
}

struct Host<'e> {
    list: Arc<[Arc<dyn Worker>]>,
    loads: Arc<LoadSnapshot>,
    /// All reports share this sample time. Decision and send `nth` follow by `nth + 1`
    /// milliseconds, so no report reflects a test send.
    start: Instant,
    held: VecDeque<Sent<'e>>,
}

impl<'e> Host<'e> {
    /// Worker `at` reports `queued[at]` waiting tokens and one running request held by the host.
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

    /// `asked` is (key, prompt token count, request number). See [`Self::decide_stated`].
    fn decide(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
    ) -> Decided<'e> {
        self.decide_prompt(engine, members, asked, None)
    }

    fn decide_prompt(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
        prompt: Option<&PromptHashes>,
    ) -> Decided<'e> {
        self.decide_keyed(engine, members, asked, prompt, false)
    }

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

    fn decide_entry(
        &self,
        engine: &'e InProcess,
        members: LentList<'_>,
        asked: (&'static str, u32, u32),
        entry: &[u32],
    ) -> Decided<'e> {
        self.decide_stated(engine, members, asked, (None, Some(entry)), false)
    }

    /// An empty key means no key. Keys come from headers or, with `by_id`, the request ID.
    /// Supply block hashes for this spec, token IDs for the lent tree, or just a token count.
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
        // This host takes only the first target. If neither a stage nor a rule needs
        // notification, the decision carries no lease.
        let pick = guard.decision().pick().expect("a pick");
        let first = pick.targets.first().expect("the first target");
        let (place, by) = (first.position as usize, pick.placed_by());
        (guard, place, by)
    }

    /// Notify each deciding engine, but count the request only once on the shared worker
    /// and once for its key, if any. It stays in flight until completion.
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

/// Both policies charge a pin hit the mean prompt (1,024 tokens) only while in flight.
/// Charging its full size would raise worker 0 from 3,048 to 12,024 tokens, above worker 1's 6,024.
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

/// Independent check of the gateway's `select_sticky` under `delegate`, using host counts
/// and placements. One leading pin per key suffices here because pinned workers stay routable.
#[derive(Default)]
struct Pins(HashMap<&'static str, usize>);

impl Pins {
    fn at_cap(host: &Host<'_>, key: &str, at: usize) -> bool {
        host.list[at].routing_key_inflight(key) >= 2
    }

    fn of(&self, host: &Host<'_>, key: &str) -> (Option<usize>, bool) {
        let pin = self.0.get(key).copied();
        (pin, pin.is_some_and(|at| Self::at_cap(host, key, at)))
    }

    /// Under `delegate` the policy handles keyless requests, unpinned keys and capped pins.
    /// Following a pin bypasses the policy. Return whether the leading pin was at the cap.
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

    /// Apply the gateway's pin update at selection, before counting the request.
    /// An unpinned key takes the policy's pick. See `sticky_override` for the capped case.
    /// For keyed requests the verdict differs from `None` exactly when `place` leads afterward.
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

fn verdict(guard: &DecisionGuard<&InProcess>) -> SessionVerdict {
    guard.decision().pick().expect("a pick").session_verdict
}

/// The key's first prompt number if extended, then the current prompt number.
type Stated = (Option<u32>, u32);

#[test]
fn least_load_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16] {
        let (keyed, alone) = (engine("least_load", true), engine("least_load", false));
        let queued: Vec<i32> = (0..workers).map(|at| at * 700).collect();
        let mut host = Host::new(&queued);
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

/// Each policy pick advances the full list's rotation. Landing on an unavailable worker
/// also takes a turn in the ready set's rotation. The policy sets each start on first use,
/// so retain every pair of starts consistent with the picks so far.
struct Turns(Vec<(usize, usize)>);

impl Turns {
    fn over(workers: usize) -> Self {
        let starts = (0..workers).flat_map(|row| (0..workers).map(move |turn| (row, turn)));
        Self(starts.collect())
    }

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

/// New keys, keys at the cap and keyless requests share a rotation. Following a pin takes no turn.
#[test]
fn round_robin_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16, 64] {
        let (keyed, alone) = (engine("round_robin", true), engine("round_robin", false));
        let mut host = Host::new(&vec![0; workers]);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        let (mut pins, mut turns) = (Pins::default(), Turns::over(workers));
        // Taking an unpinned worker down two rows ahead forces an early fallback.
        let (mut ready, mut refused) = (vec![true; workers], None);
        let (mut pinned, mut capped, mut ended) = (0, 0, 0);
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

/// Delaying the pin move until dispatch would give the fourth request a third worker here.
#[test]
fn a_capped_keys_requests_follow_the_move_decided_ahead_of_its_dispatch() {
    let engine = engine("round_robin", true);
    let mut host = Host::new(&[0; 4]);
    let (list, cell) = (Arc::clone(&host.list), ListCell::default());
    let members = lent(&list, &cell);
    let mut pins = Pins::default();
    for nth in 0..2 {
        let (guard, place, by) = host.decide(&engine, members, ("k1", 1_000, nth));
        pins.rule(&host, "k1", (place, by));
        pins.sent(&host, "k1", place, verdict(&guard));
        host.sent(vec![guard], ("k1", nth), place);
    }
    let (first, _) = pins.of(&host, "k1");
    let (third, moved, by) = host.decide(&engine, members, ("k1", 1_000, 2));
    assert!(
        pins.rule(&host, "k1", (moved, by)),
        "the pin stands at its cap"
    );
    assert_ne!(Some(moved), first, "the rotation's next turn");
    pins.sent(&host, "k1", moved, verdict(&third));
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

/// Only policy picks enter the trees. A pin hit's prompt should look new on its first repeat.
#[test]
fn cache_aware_places_under_the_override_as_the_policy_alone_places() {
    for workers in [3, 16] {
        let (keyed, alone) = (lending("cache_aware", true), lending("cache_aware", false));
        let queued: Vec<i32> = (0..workers).map(|at| at * 700).collect();
        let mut host = Host::new(&queued);
        let (list, cell) = (Arc::clone(&host.list), ListCell::default());
        let members = lent(&list, &cell);
        // Disjoint token ranges let us extend a key's first prompt without matching unrelated ones.
        let prompt = |(first, of): Stated| -> Vec<u32> {
            let own = if first.is_some() { 256 } else { 1_024 };
            let head = first.map_or(0..0, |first| first * 100_000..first * 100_000 + 1_024);
            head.chain(of * 100_000..of * 100_000 + own).collect()
        };
        let mut pins = Pins::default();
        let mut firsts: HashMap<&str, u32> = HashMap::new();
        // `kept` holds pin hits and `told` holds original policy picks, each with its worker.
        let (mut kept, mut told) = (VecDeque::new(), VecDeque::new());
        let (mut pinned, mut capped, mut ended) = (0, 0, 0);
        // Keyless repeats tend to move after a pin hit and should return after a policy pick.
        // At the cap, compare return rates for extensions and fresh prompts to isolate affinity.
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
            let repeated = match (key, odd) {
                ("", false) => kept.pop_front(),
                ("", true) => told.pop_front(),
                _ => None,
            };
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
        // A prefix match can put the key over its cap on the pinned worker without moving the pin.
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

/// Here `prefix_hash` hashes a header key and uses the prompt for an ID-derived or absent key.
/// The 20 extra requests put worker 0 beyond the ring's load bound.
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
        // Each request has a disjoint token range. Hash it under each engine's own spec.
        let prompt = |engine: &InProcess, of: u32| {
            let tokens: Vec<u32> = (of * 100_000..of * 100_000 + 1_024).collect();
            engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN)
        };
        let mut pins = Pins::default();
        let (mut pinned, mut capped) = (0, 0);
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

/// A header key's two requests can push its pinned ring owner past the load bound.
/// If the owner stays within the bound, the policy picks it again and the pin stays.
#[test]
fn the_rings_load_bound_moves_a_pin_at_its_cap() {
    const KEY: &str = "h0";
    let prompt = |engine: &InProcess, of: u32| {
        let tokens: Vec<u32> = (of * 100_000..of * 100_000 + 1_024).collect();
        engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN)
    };
    // Equal loads reveal the header key's ring owner.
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
        // A pin from another load level could decide the first pick.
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

/// Only the plain ring can lift the overload veto by routing on a session key. Here
/// `prefix_hash` must skip the overloaded pin below the cap and keep the new pin after recovery.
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
            // Ending each request keeps the key below its cap, isolating the overload veto.
            let by_policy = step % 2 == 0;
            let expected = if by_policy {
                PlacedBy::Stages
            } else {
                PlacedBy::Rule
            };
            assert_eq!(by, expected, "{key:?}: request {step}");
            let mut guards = vec![guard];
            if by_policy {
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
