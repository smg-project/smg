//! Each side uses its own list's column. With cache-aware routing on both sides and no
//! session pin or event index here, a sent prompt stays with its pair across draws, even
//! on lists of different lengths. Fresh prompts can land on different pairs.
//! A held prefill has already run. Asking again for the decode neither reads the prefill
//! column nor records a send to the held prefill.
//! The gateway's sticky map keys pins by role and selects each role once per pair. A valid
//! pin below the cap bypasses that role's policy, so its separate record misses the prompt.
//! For a new pin, the map keeps the role's selection whether the map or the policy chose it.

use super::*;
use crate::engine::{decision::Overlap, view::Header};

/// Only the first pick can state prefill overlap. When the prefill profile reads holders
/// here, even a miss reports the prompt's block count.
#[test]
fn a_pairs_first_pick_states_what_its_prefill_holds() {
    let under = |prefill: &str, decode: &str| {
        let document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        Host::under((spec, Arc::default()), 2, 2)
    };
    let stated = |decision: &Decision| decision.pick().expect("a pick").overlap();

    let host = under("cache_aware", "cache_aware");
    let first = host.decide(&OPEN, 3, None);
    let miss = stated(&first);
    assert_ne!(miss.of, 0, "a miss is stated of the request's blocks");
    let nothing_held = Overlap {
        of: miss.of,
        ..Overlap::NONE
    };
    assert_eq!(miss, nothing_held);
    let held = first_target(&first);
    let again = host.decide(&OPEN, 4, Some(held.id));
    assert_eq!(stated(&again), Overlap::NONE, "the decode asked again");

    let decode_alone = under("round_robin", "cache_aware");
    let first = decode_alone.decide(&OPEN, 3, None);
    assert_eq!(
        stated(&first),
        Overlap::NONE,
        "a prefill side that reads none"
    );
}

/// The model can have holders even when a particular request reads none.
#[test]
fn the_documents_word_of_its_prefills_holders_is_the_lookups() {
    let words = |document: &PolicySpec, model: &str| {
        let spec = AppliedSpec::validate(document).expect("a valid document");
        let rules = spec.engine();
        let looked = rules.profile_reads_affinity(model, Phase::Prefill);
        assert_eq!(rules.states_prefill(model), looked, "{model}");
        assert_eq!(rules.reads_holders_at_prefill(model), looked, "{model}");
        (
            rules.prefills_read_holders(),
            rules.every_prefill_reads_holders(),
            looked,
        )
    };
    let presets =
        |prefill: &str| PolicySpec::pair_presets(prefill, "round_robin").expect("the pair presets");
    let reads = presets("cache_aware");
    assert_eq!(
        words(&reads, "any"),
        (true, true, true),
        "every binding reads"
    );
    let drawn = presets("round_robin");
    assert_eq!(words(&drawn, "any"), (false, false, false), "none reads");
    let mixed = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "reading": { "score": [ { "prefix-affinity": {} } ], "pick": "best" },
            "drawn": { "pick": "random" }
          },
          "bindings": [
            { "match": { "model": "plain-*" }, "plan": "pd-pair",
              "profile": { "prefill": "drawn", "decode": "drawn" } },
            { "plan": "pd-pair",
              "profile": { "prefill": "reading", "decode": "drawn" } }
          ]
        }"#;
    let mixed: PolicySpec = serde_json::from_str(mixed).expect("a document of this build");
    assert_eq!(
        words(&mixed, "plain-1"),
        (false, false, false),
        "its own is drawn"
    );
    assert_eq!(words(&mixed, "any"), (false, false, true), "its own reads");
    // With a single reading binding and no catch-all, an unbound model gets no pick.
    // `states_prefill` can therefore say yes, but the list lookup must still say no.
    let only = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "reading": { "score": [ { "prefix-affinity": {} } ], "pick": "best" },
            "drawn": { "pick": "random" }
          },
          "bindings": [
            { "match": { "model": "plain-*" }, "plan": "pd-pair",
              "profile": { "prefill": "reading", "decode": "drawn" } }
          ]
        }"#;
    let only: PolicySpec = serde_json::from_str(only).expect("a document of this build");
    assert_eq!(
        words(&only, "plain-1"),
        (true, false, true),
        "its own reads"
    );
    let spec = AppliedSpec::validate(&only).expect("a valid document");
    let rules = spec.engine();
    let unnamed = "other";
    assert!(!rules.profile_reads_affinity(unnamed, Phase::Prefill));
    assert!(rules.states_prefill(unnamed), "the passes' word");
    assert!(!rules.reads_holders_at_prefill(unnamed), "the lists' word");
    let asking = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "headers": ["x-tier"] },
          "profiles": {
            "reading": { "score": [ { "prefix-affinity": {} } ], "pick": "best" },
            "drawn": { "pick": "random" }
          },
          "bindings": [
            { "match": { "model": "*", "header": { "name": "x-tier", "values": ["gold"] } },
              "plan": "pd-pair",
              "profile": { "prefill": "reading", "decode": "drawn" } },
            { "plan": "pd-pair",
              "profile": { "prefill": "drawn", "decode": "drawn" } }
          ]
        }"#;
    let asking: PolicySpec = serde_json::from_str(asking).expect("a document of this build");
    assert_eq!(words(&asking, MODEL), (true, true, true));
    let host = host_of(asking, 2, 2);
    let plain = host.decide(&OPEN, 1, None);
    assert_eq!(plain.pick().expect("a pair").overlap(), Overlap::NONE);
    assert_eq!(column_lengths(), [0, 0], "the request has no x-tier header");
}

#[test]
fn a_prompt_sent_to_a_pair_goes_to_that_pair_again() {
    let host = host_under("cache_aware", "cache_aware");
    let sent = prompt(&host, 1_000);
    let first = host.picked(&decide_prompt(&host, &sent, 1, None));
    for seed in 2..34 {
        let again = host.picked(&decide_prompt(&host, &sent, seed, None));
        assert_eq!(again, first, "seed {seed}");
    }
    let fresh: BTreeSet<(usize, usize)> = (0..32_u32)
        .map(|at| {
            let unsent = prompt(&host, 100_000 + 1_000 * at);
            host.picked(&decide_prompt(&host, &unsent, u64::from(at), None))
        })
        .collect();
    assert!(fresh.len() > 1, "{fresh:?}");
}

#[test]
fn the_decode_asked_again_goes_to_the_decode_its_prompt_was_sent_to() {
    let host = host_under("cache_aware", "cache_aware");
    let sent = prompt(&host, 1_000);
    let (prefill, decode) = host.picked(&decide_prompt(&host, &sent, 1, None));
    let held = prefill_alone(worker_id(host.prefills[prefill].as_ref()));
    for seed in 2..34 {
        let again = decide_prompt(&host, &sent, seed, Some(&held));
        assert_eq!(host.picked(&again), (prefill, decode), "seed {seed}");
    }
}

#[test]
fn the_decode_asked_again_writes_no_prefill() {
    let host = host_under("cache_aware", "cache_aware");
    let sent = prompt(&host, 1_000);
    let first = host.picked(&decide_prompt(&host, &sent, 1, None));
    let other = (first.0 + 1) % host.prefills.len();
    let held = prefill_alone(worker_id(host.prefills[other].as_ref()));
    for seed in 2..10 {
        let again = decide_prompt(&host, &sent, seed, Some(&held));
        assert_eq!(host.picked(&again), (other, first.1), "seed {seed}");
    }
    for seed in 10..42 {
        let next = host.picked(&decide_prompt(&host, &sent, seed, None));
        assert_eq!(next, first, "seed {seed}");
    }
}

/// The shared index's block size must match `prompt` (16 tokens).
struct Indexes(Arc<ChainIndex>);

impl overlap::CacheIndexes for Indexes {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn overlap::CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }
}

/// The host's index of cache events holds a block of another prompt for every decode.
pub(super) fn index_decodes(host: &Host) {
    let index = Arc::new(ChainIndex::new());
    for (at, decode) in host.decodes.iter().enumerate() {
        let number = index.intern_worker(decode.url()).expect("a number");
        let content_hash = ContentHash(at as u64 + 1);
        let blocks: Vec<StoredBlock> = request_prefix_hashes(&[content_hash])
            .into_iter()
            .map(|seq_hash| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let stored = index.apply_stored(number, &blocks, None, &mut ChainBlockMap::new());
        stored.expect("the block is stored");
    }
    host.engine.affinity().set_indexes(Arc::new(Indexes(index)));
}

/// A list caches its record policy per spec. Fixed time rules out the one-second refresh.
/// With every decode indexed here, switching to the predictor alone enables recording.
#[test]
fn a_document_that_turns_a_sides_word_is_read_by_the_next_decision() {
    use crate::document::spec::{AffinitySource, ScoreSpec, ScoreStage};

    let host = host_under("round_robin", "cache_aware");
    index_decodes(&host);
    let sent = prompt(&host, 1_000);
    let now = Instant::now();
    let decode = |seed| {
        host.picked(&decide_prompt_at(&host, &sent, seed, None, now))
            .1
    };
    let mut before = BTreeSet::new();
    for seed in 1..33 {
        before.insert(decode(seed));
    }
    assert!(before.len() > 1, "{before:?}");

    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut next = pair.expect("the pair presets");
    let profile = next.profiles.get_mut("decode").expect("the decode profile");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    next.generation = 4;
    let next = AppliedSpec::validate(&next).expect("a valid document");
    let applied = host.engine.apply(next);
    applied.expect("a number above the standing one");
    let first = decode(33);
    for seed in 34..66 {
        assert_eq!(decode(seed), first, "seed {seed}");
    }
}

#[test]
fn a_prompt_stays_with_its_pair_over_lists_of_two_sizes() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let host = host_of(pair.expect("the pair presets"), 2, 4);
    let sent = prompt(&host, 1_000);
    let first = host.picked(&decide_prompt(&host, &sent, 1, None));
    for seed in 2..34 {
        let again = host.picked(&decide_prompt(&host, &sent, seed, None));
        assert_eq!(again, first, "seed {seed}");
    }
}

/// Hosts that count held decisions use a separate session number per side.
struct ByNumber<'a>(Asks<'a>);

impl RequestMaker for ByNumber<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::SessionNumber
    }
}

impl LendsLists for ByNumber<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

const TALK: &str = "talk-1";

fn ruled_host(cap: u16, prefills: usize, decodes: usize) -> Host {
    use crate::document::spec::Assignment;

    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned();
    let ruled = rule.as_mut().expect("the stock rule");
    (ruled.inflight_cap, ruled.assignment) = (cap, Assignment::MinLoad);
    document.set_rule(0, rule);
    host_of(document, prefills, decodes)
}

fn capped_host(prefills: usize, decodes: usize) -> Host {
    ruled_host(2, prefills, decodes)
}

/// Count names for `TALK` in prefill, decode order.
fn numbers() -> [String; 2] {
    let facts = RequestFacts {
        session_key: Identity::plain(TALK),
        ..facts()
    };
    let mut digits = [0; Session::TEXT_LEN];
    [facts.session(), decode_session(&facts)].map(|side| side.text(&mut digits).to_owned())
}

/// `count` requests in flight on `worker`, each counted under `name`.
fn counted_on(worker: &Arc<dyn Worker>, name: &str, count: usize) {
    for _ in 0..count {
        worker.increment_load();
        worker.increment_routing_key_load(name);
    }
}

/// At the cap, only the maker's name for this side's key counts on the pinned worker.
/// By default the host's guard counts both sides under the key text.
#[test]
fn a_pairs_sides_read_their_keys_count_under_the_name_the_maker_states() {
    fn next(
        host: &Host,
        maker: &impl LendsLists,
        names: [&str; 2],
    ) -> (SessionVerdict, DecodeVerdict) {
        let now = Instant::now();
        let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, maker, now)
            .expect("a decision");
        let (prefill, decode) = host.picked(guard.decision());
        guard.dispatched(now);
        guard.dispatched_decode(now);
        counted_on(&host.prefills[prefill], names[0], 2);
        counted_on(&host.decodes[decode], names[1], 2);
        let decided = host.engine.decide_under(GatewayId::LOCAL, maker, now);
        let (decided, _) = decided.expect("an answer").whole().expect("a whole one");
        let pick = *decided.decision.pick().expect("a pick");
        let pair = pick.targets.first().and_then(|target| target.pair);
        (pick.session_verdict, pair.expect("a pair").decode_verdict)
    }

    let numbers = numbers();
    let numbers = [numbers[0].as_str(), numbers[1].as_str()];
    assert_ne!(numbers[0], numbers[1], "each side keeps its own session");
    let classes = every(2, 2);
    let decided = |by_number: bool, names: [&str; 2]| {
        let host = capped_host(2, 2);
        let mut asks = host.asks(&classes, false);
        asks.0.facts.session_key = Identity::plain(TALK);
        if by_number {
            next(&host, &ByNumber(asks), names)
        } else {
            next(&host, &asks, names)
        }
    };
    let (handed_on, kept) = (
        (SessionVerdict::Respill, DecodeVerdict::RESPILL),
        (SessionVerdict::Pinned, DecodeVerdict::PINNED),
    );
    assert_eq!(decided(false, [TALK; 2]), handed_on, "a guard's count");
    assert_eq!(decided(false, numbers), kept, "no count of a guard's");
    assert_eq!(decided(true, numbers), handed_on, "the held decisions'");
    assert_eq!(decided(true, [TALK; 2]), kept, "no held decision's count");
    let crossed = [numbers[1], numbers[0]];
    assert_eq!(decided(true, crossed), kept, "the other side's number");
}

/// On retry, `counted_on_decode` discounts this request from the same key's count on the
/// original decode. Without that flag the count includes it when counted under that name.
#[test]
fn a_decode_asked_again_reads_its_keys_other_requests_on_its_first_decode() {
    /// The guard counts this request under the key text. Only the others use `name`.
    fn again(by_number: bool, counted: bool, name: &str, others: usize) -> (bool, DecodeVerdict) {
        let (host, classes) = (capped_host(1, 3), every(1, 3));
        let mut asks = host.asks(&classes, true);
        asks.0.facts.session_key = Identity::plain(TALK);
        asks.0.constraints.counted_on_decode = counted;
        let maker = ByNumber(asks);
        let now = Instant::now();
        let decided = if by_number {
            DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &maker, now)
        } else {
            DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &maker.0, now)
        };
        let mut guard = decided.expect("a decision");
        let chosen = host.picked(guard.decision()).1;
        guard.dispatched(now);
        counted_on(&host.decodes[chosen], TALK, 1);
        counted_on(&host.decodes[chosen], name, others);
        let call = now + Duration::from_millis(1);
        let asked = if by_number {
            guard.decide_decode_under(&maker, call)
        } else {
            guard.decide_decode_under(&maker.0, call)
        };
        let asked = *asked.expect("a decision");
        let pair = target_at(&asked, 0).pair.expect("a pair");
        (host.picked(&asked).1 == chosen, pair.decode_verdict)
    }

    let (stays, handed_on) = (
        (true, DecodeVerdict::PINNED),
        (false, DecodeVerdict::RESPILL),
    );
    assert_eq!(again(false, true, TALK, 1), stays, "one other request");
    assert_eq!(again(false, true, TALK, 2), handed_on, "two others");
    assert_eq!(again(false, false, TALK, 1), handed_on, "read as it counts");
    let [_, decode_number] = numbers();
    assert_eq!(
        again(true, false, &decode_number, 2),
        handed_on,
        "by number"
    );
    assert_eq!(
        again(true, false, TALK, 2),
        stays,
        "no held decision's count"
    );
}

/// A decode call can move the pin from its own pair's first claim only. After idle expiry,
/// dispatch must preserve another request's new claim on the same worker.
#[test]
fn a_decode_asked_again_leaves_the_claim_of_a_later_request_of_its_key() {
    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned();
    let ruled = rule.as_mut().expect("the stock rule");
    // A key idles out inside the life of a pair's lease.
    (ruled.ttl_s, ruled.sweep_s) = (1, 1);
    ruled.assignment = Assignment::MinLoad;
    document.set_rule(0, rule);
    let (host, classes) = (host_of(document, 1, 2), every(1, 2));
    let asks = host.asks(&classes, true);
    let decided = |at: Instant| {
        DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, at).expect("a decision")
    };
    let verdict = |decision: &Decision| {
        let pair = target_at(decision, 0).pair.expect("a pair");
        (host.picked(decision), pair.decode_verdict)
    };
    let claimed = |decode: usize| ((0, decode), DecodeVerdict::CLAIMED);
    let now = Instant::now();
    let later = now + Duration::from_secs(3);
    host.decodes[1].set_status(WorkerStatus::NotReady);
    let mut first = decided(now);
    assert_eq!(verdict(first.decision()), claimed(0), "the first claim");
    first.dispatched(now);
    let second = decided(later);
    assert_eq!(verdict(second.decision()), claimed(0), "the second claim");
    host.decodes[0].set_status(WorkerStatus::NotReady);
    host.decodes[1].set_status(WorkerStatus::Ready);
    let again = *first.decide_decode_under(&asks, later).expect("a decision");
    assert_eq!(verdict(&again), claimed(1), "the call's claim");
    first.dispatched_decode(later);
    // Load alone would favor the decode chosen by the call.
    host.decodes[0].set_status(WorkerStatus::Ready);
    for _ in 0..8 {
        host.decodes[0].increment_load();
    }
    let next = decided(later);
    assert_eq!(
        host.picked(next.decision()),
        (0, 0),
        "the second request's decode"
    );
}

/// When the spec reads session counts, a pair asks the maker once per decision for both sides.
#[test]
fn a_pairs_decision_asks_where_a_key_is_counted_under_a_capped_rule_alone() {
    use std::cell::Cell;

    struct Asked<'a>(Asks<'a>, Cell<u32>);

    impl RequestMaker for Asked<'_> {
        fn model(&self) -> &str {
            self.0.model()
        }

        fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
            self.0.make(spec)
        }

        fn session_counted_under(&self) -> SessionCountedUnder {
            self.1.set(self.1.get() + 1);
            SessionCountedUnder::KeyText
        }
    }

    impl LendsLists for Asked<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            self.0.workers()
        }
    }

    let classes = every(1, 1);
    let asked = |host: &Host| {
        let mut asks = host.asks(&classes, false);
        asks.0.facts.session_key = Identity::plain(TALK);
        let maker = Asked(asks, Cell::new(0));
        let decided = host
            .engine
            .decide_under(GatewayId::LOCAL, &maker, Instant::now());
        assert!(decided.is_ok(), "a decision");
        maker.1.get()
    };
    assert_eq!(asked(&capped_host(1, 1)), 1, "a capped rule");
    assert_eq!(asked(&ruled_host(u16::MAX, 1, 1)), 0, "a rule with no cap");
    assert_eq!(asked(&Host::of(1, 1)), 0, "no rule");
}

/// For either side, the full column identifies repeat holders past the eight kept rows.
/// With the record held until thread exit, a pending write would count as left out.
#[test]
fn a_pick_of_a_ninth_decode_holder_leaves_nothing_out() {
    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let host = host_of(pair.expect("the pair presets"), 2, 10);
    // One instant for every decision: the list's table is read once.
    let now = Instant::now();
    let decide_among = |sent: &PromptHashes, decode: u32| {
        let (prefills, class) = (host.prefills.len(), [decode]);
        let classes = PartnerClasses::number(host.decodes.len(), (0..prefills).map(|_| &class[..]));
        let Asks(mut request, lists, _) = host.asks(&classes, false);
        request.facts = facts();
        sent.write_to(&mut request.facts);
        let decision = lists.decide(&host.engine, None, now, &mut request, None);
        assert_eq!(host.picked(&decision).1, decode as usize);
    };
    let sent = prompt(&host, 1_000);
    (0..10).for_each(|decode| decide_among(&sent, decode));
    let affinity = host.engine.affinity();
    let left_out_behind = |sent: &PromptHashes, decodes: &[u32]| {
        affinity.while_held(|| {
            thread::scope(|scope| {
                let picks = scope.spawn(|| {
                    for &decode in decodes {
                        decide_among(sent, decode);
                    }
                });
                picks.join().expect("the picks");
            });
        });
        affinity.left_out()
    };
    assert_eq!(left_out_behind(&sent, &[8, 9]), 0);
    // A cold prompt must leave a write pending under the same lock.
    assert_eq!(left_out_behind(&prompt(&host, 2_000), &[9]), 1);
}

#[test]
fn a_pick_of_a_ninth_prefill_holder_leaves_nothing_out() {
    let pair = PolicySpec::pair_presets("cache_aware", "round_robin");
    let host = host_of(pair.expect("the pair presets"), 10, 2);
    let now = Instant::now();
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let decide_at = |sent: &PromptHashes, prefill: u32| {
        let place = [prefill];
        let Asks(mut request, mut lists, _) = host.asks(&classes, false);
        lists.prefill_places = Some(&place);
        request.facts = facts();
        sent.write_to(&mut request.facts);
        let decision = lists.decide(&host.engine, None, now, &mut request, None);
        assert_eq!(host.picked(&decision).0, prefill as usize);
    };
    let sent = prompt(&host, 1_000);
    (0..10).for_each(|prefill| decide_at(&sent, prefill));
    let affinity = host.engine.affinity();
    let left_out_behind = |sent: &PromptHashes, prefills: &[u32]| {
        affinity.while_held(|| {
            thread::scope(|scope| {
                let picks = scope.spawn(|| {
                    for &prefill in prefills {
                        decide_at(sent, prefill);
                    }
                });
                picks.join().expect("the picks");
            });
        });
        affinity.left_out()
    };
    assert_eq!(left_out_behind(&sent, &[8, 9]), 0);
    assert_eq!(left_out_behind(&prompt(&host, 2_000), &[9]), 1);
}

/// Who placed a side, and whether its rule keeps it from the profile.
type SideWord = (PlacedBy, bool);

fn side_words(decision: &Decision) -> [SideWord; 2] {
    let pick = decision.pick().expect("a pick");
    let decode = first_target(decision).pair.expect("a pair").decode_placing;
    assert_eq!(pick.decode_untold(), decode.untold());
    [
        (pick.placed_by(), pick.untold()),
        (decode.placed_by(), decode.untold()),
    ]
}

/// How a pair's host sends its decode.
#[derive(Clone, Copy, Debug)]
enum Sent {
    /// With its prefill.
    Together,
    /// Behind its prefill, decided again there.
    Again,
    /// Behind its prefill, with no call.
    Later,
}

type SideWords = Vec<(&'static str, Side)>;

/// Returns the selected pair, each side's placement after any decode call, and stage events.
fn served(host: &Host, key: u64, sent: Sent) -> ((usize, usize), [SideWord; 2], SideWords) {
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let mut asks = host.asks(&classes, !matches!(sent, Sent::Together));
    asks.0.facts.session_key = Identity::hashed(key);
    let now = Instant::now();
    let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
    let mut guard = guard.expect("a decision");
    guard.dispatched(now);
    if matches!(sent, Sent::Again) {
        guard.decide_decode_under(&asks, now).expect("a decision");
    }
    guard.dispatched_decode(now);
    let (places, words) = (host.picked(guard.decision()), side_words(guard.decision()));
    let first = first_target(guard.decision());
    let decode = first.pair.expect("a pair").decode_id;
    guard.completed(&outcome(Side::Prefill, first.id), now);
    guard.completed(&outcome(Side::Decode, decode), now);
    let heard = host.words().into_iter().map(|word| (word.0, word.1));
    (places, words, heard.collect())
}

/// If the call follows the pair's own claim for a decode placed by the stages, it makes
/// no new placement. The guard keeps the original placement of both sides.
#[test]
fn a_guard_tells_each_side_of_a_pair_by_the_sides_own_word() {
    let (prefill, decode) = (Side::Prefill, Side::Decode);
    let stages: SideWord = (PlacedBy::Stages, false);
    // For subscribed events, `Untold` hides issue and dispatch on sides placed by the rule
    // alone. Completion still reaches the stage. The default (`Told`) passes all three.
    let heard = |sent: Sent, words: [SideWord; 2]| -> SideWords {
        let told = match sent {
            Sent::Together => [
                ("issued", prefill),
                ("issued", decode),
                ("dispatched", prefill),
                ("dispatched", decode),
            ],
            Sent::Again | Sent::Later => [
                ("issued", prefill),
                ("dispatched", prefill),
                ("issued", decode),
                ("dispatched", decode),
            ],
        };
        let hears = |side: Side| !words[usize::from(side == decode)].1;
        let mut heard: SideWords = told.into_iter().filter(|word| hears(word.1)).collect();
        heard.extend([("completed", prefill), ("completed", decode)]);
        heard
    };
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let host = kept_host(Assignment::Delegate, kept);
        let ruled: SideWord = (PlacedBy::Rule, kept == RulePlaced::Untold);
        let downs = [None, Some(prefill), Some(decode)];
        let ways = [Sent::Together, Sent::Again, Sent::Later];
        let cases = downs
            .into_iter()
            .flat_map(|down| ways.map(|sent| (down, sent)));
        for (nth, (down, sent)) in cases.enumerate() {
            let case = format!("{kept:?}, {down:?} down, {sent:?}");
            let key = 100 + nth as u64;
            let (pinned, words, told) = served(&host, key, sent);
            assert_eq!(words, [stages; 2], "{case}: a new key");
            assert_eq!(told, heard(sent, words), "{case}: a new key");
            let gone = match down {
                Some(Side::Prefill) => Some(&host.prefills[pinned.0]),
                Some(Side::Decode) => Some(&host.decodes[pinned.1]),
                _ => None,
            };
            if let Some(worker) = gone {
                worker.set_status(WorkerStatus::NotReady);
            }
            let (places, words, told) = served(&host, key, sent);
            if let Some(worker) = gone {
                worker.set_status(WorkerStatus::Ready);
            }
            let by = |side: Side| if down == Some(side) { stages } else { ruled };
            assert_eq!(words, [by(prefill), by(decode)], "{case}");
            assert_eq!(told, heard(sent, words), "{case}");
            let stayed = (places.0 == pinned.0, places.1 == pinned.1);
            assert_eq!(
                stayed,
                (down != Some(prefill), down != Some(decode)),
                "{case}"
            );
        }
    }
}

/// Even under `Untold`, dispatch pins the decode actually taken, including a second target.
#[test]
fn the_session_table_hears_the_dispatch_of_a_side_kept_from_the_profile() {
    let host = kept_host(Assignment::MinLoad, RulePlaced::Untold);
    let classes = every(2, 2);
    let mut asks = host.asks(&classes, false);
    asks.0.facts.session_key = Identity::hashed(7);
    let now = Instant::now();
    let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
    let mut guard = guard.expect("a decision");
    let ruled: SideWord = (PlacedBy::Rule, true);
    assert_eq!(side_words(guard.decision()), [ruled; 2]);
    let first = host.picked(guard.decision());
    let taken = guard.take(1).expect("a second target");
    let pair = taken.pair.expect("a pair");
    assert_eq!(taken.position as usize, first.0, "the one prefill");
    assert_ne!(pair.decode_position as usize, first.1, "another decode");
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Prefill, taken.id), now);
    guard.completed(&outcome(Side::Decode, pair.decode_id), now);
    let ends = [("completed", Side::Prefill), ("completed", Side::Decode)];
    let heard: SideWords = host.words().into_iter().map(|w| (w.0, w.1)).collect();
    assert_eq!(heard, ends);
    let (places, words, heard) = served(&host, 7, Sent::Together);
    assert_eq!(places, (first.0, pair.decode_position as usize));
    assert_eq!((words, heard), ([ruled; 2], ends.to_vec()));
}

/// Release after a failed commit must undo the call's claim under the original pair lease.
#[test]
fn a_guards_decode_call_claims_under_its_pairs_lease() {
    let mut document = kept_document("round_robin", Assignment::Delegate, RulePlaced::Told);
    let rule = document.rule_mut(0);
    // The claim made last leads the key's pins while it stands.
    rule.expect("the pair's rule").recovery = Recovery::Latest;
    let host = host_of(document, 2, 2);
    let classes = every(2, 2);
    let mut asks = host.asks(&classes, true);
    asks.0.facts.session_key = Identity::hashed(7);
    let now = Instant::now();
    let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
    let mut guard = guard.expect("a decision");
    let first = host.picked(guard.decision());
    guard.dispatched(now);
    let claimed = &host.decodes[first.1];
    claimed.set_status(WorkerStatus::NotReady);
    let call = now + Duration::from_secs(1);
    let again = *guard.decide_decode_under(&asks, call).expect("a decision");
    claimed.set_status(WorkerStatus::Ready);
    let moved = host.picked(&again);
    assert_eq!(moved.0, first.0, "the held prefill");
    assert_ne!(moved.1, first.1, "the call claims the other decode");
    guard.released(ReleaseReason::CommitFailed, call);
    drop(guard);
    let (next, _, _) = served(&host, 7, Sent::Together);
    assert_eq!(next.1, first.1, "the call's claim left with its release");
}

/// When either decode entry follows a pin from a new session after idle expiry, the table
/// accepts dispatch at the original pair's lease date but rejects it one microsecond earlier.
#[test]
fn a_decode_call_that_follows_a_pin_dates_its_keys_life_through_each_entry() {
    for leased in [true, false] {
        let mut document = kept_document("round_robin", Assignment::Delegate, RulePlaced::Told);
        let rule = document.rule_mut(0);
        let rule = rule.expect("the pair's rule");
        (rule.ttl_s, rule.sweep_s, rule.recovery) = (1, 1, Recovery::Latest);
        let host = host_of(document, 2, 2);
        let classes = every(2, 2);
        let mut asks = host.asks(&classes, true);
        asks.0.facts.session_key = Identity::hashed(7);
        let now = Instant::now() + Duration::from_secs(1);
        let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
        let mut guard = guard.expect("a decision");
        guard.dispatched(now);
        let issued = guard.lease().expect("the pair's lease").lease.issued_micros;
        assert_ne!(issued, 0, "the lease states its instant");
        let later = now + Duration::from_secs(10);
        let other = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, later);
        let mut other = other.expect("a decision");
        other.dispatched(later);
        other.dispatched_decode(later);
        let served = first_target(other.decision())
            .pair
            .expect("a pair")
            .decode_id;
        let call = later + Duration::from_secs(1);
        let again = if leased {
            *guard.decide_decode_under(&asks, call).expect("a decision")
        } else {
            let held = first_target(guard.decision());
            let own = host.engine.loaded();
            let none = (Session::NONE, WorkerId(0));
            let again = own.decide_decode_without_lease(&asks, &held, none, issued, call);
            again.expect("a decision")
        };
        let pair = first_target(&again).pair.expect("a pair");
        assert_eq!(pair.decode_id, served, "the new life's pin");
        let verdict = pair.decode_verdict.on(served);
        assert_eq!(verdict, SessionVerdict::Pinned, "{leased}");
        let own = host.engine.loaded();
        let table = own.document.spec.engine().sessions();
        let (key, elsewhere) = (decode_session(&asks.0.facts), WorkerId(9_000));
        table.dispatched(key, SessionVerdict::Pinned, elsewhere, issued - 1);
        let front = || table.pins(key).map(|pins| pins[0]);
        assert_eq!(front(), Some(served), "{leased}: one before");
        table.dispatched(key, SessionVerdict::Pinned, elsewhere, issued);
        assert_eq!(front(), Some(elsewhere), "{leased}: the lease's date");
    }
}

fn decide_prompt(host: &Host, hashes: &PromptHashes, seed: u64, held: Option<&Target>) -> Decision {
    decide_prompt_at(host, hashes, seed, held, Instant::now())
}

/// With `held`, decide only the decode behind that prefill.
fn decide_prompt_at(
    host: &Host,
    hashes: &PromptHashes,
    seed: u64,
    held: Option<&Target>,
    now: Instant,
) -> Decision {
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let Asks(mut request, lists, _) = host.asks(&classes, false);
    request.facts = RequestFacts { seed, ..facts() };
    hashes.write_to(&mut request.facts);
    lists.decide(&host.engine, None, now, &mut request, held)
}

#[test]
fn a_side_that_reads_no_affinity_keeps_its_own_rule() {
    let host = host_under("cache_aware", "round_robin");
    let sent = prompt(&host, 1_000);
    let (prefill, _) = host.picked(&decide_prompt(&host, &sent, 1, None));
    let mut decodes = BTreeSet::new();
    for seed in 2..10 {
        let again = host.picked(&decide_prompt(&host, &sent, seed, None));
        assert_eq!(again.0, prefill, "seed {seed}");
        decodes.insert(again.1);
    }
    assert_eq!(decodes.len(), 4, "{decodes:?}");
}

/// Lengths left on this thread by its last pair decision, prefill first.
pub(super) fn column_lengths() -> [usize; 2] {
    BUFFERS.with(|buffers| {
        let columns = &buffers.borrow().columns;
        columns.each_ref().map(|column| column.rows().len())
    })
}

/// A side reading affinity gets one row per worker here. A skipped fill must hide old
/// rows on the same thread, even when both sides draw and neither fills a column.
#[test]
fn a_side_that_reads_no_affinity_keeps_an_empty_column() {
    for (prefill, decode, lengths) in [
        ("cache_aware", "round_robin", [4, 0]),
        ("round_robin", "cache_aware", [0, 4]),
        ("cache_aware", "round_robin", [4, 0]),
    ] {
        let host = host_under(prefill, decode);
        let sent = prompt(&host, 1_000);
        host.picked(&decide_prompt(&host, &sent, 1, None));
        assert_eq!(column_lengths(), lengths, "{prefill} and {decode}");
    }
    let filled = host_under("cache_aware", "cache_aware");
    let sent = prompt(&filled, 1_000);
    filled.picked(&decide_prompt(&filled, &sent, 1, None));
    assert_eq!(column_lengths(), [4, 4], "both sides read");
    let drawing = PolicySpec::pair_presets("power_of_two", "power_of_two");
    let drawing = host_of(drawing.expect("the pair presets"), 8, 8);
    assert!(drawing.decide(&OPEN, 5, None).pick().is_some());
    assert_eq!(column_lengths(), [0, 0], "a pair its draws decide");
}

#[test]
fn the_decode_asked_again_is_handed_no_column_of_the_prefills() {
    let host = host_under("cache_aware", "cache_aware");
    let sent = prompt(&host, 1_000);
    let (prefill, _) = host.picked(&decide_prompt(&host, &sent, 1, None));
    assert_eq!(column_lengths(), [4, 4]);
    let held = prefill_alone(worker_id(host.prefills[prefill].as_ref()));
    host.picked(&decide_prompt(&host, &sent, 2, Some(&held)));
    assert_eq!(column_lengths(), [0, 4]);
}

/// Prefill writes first to the shared model record. At a one-placement limit, the same
/// block cannot also claim a place for the decode.
#[test]
fn a_pairs_prefill_is_recorded_ahead_of_its_decode() {
    let mut document =
        PolicySpec::pair_presets("cache_aware", "cache_aware").expect("the pair presets");
    // Room for one placement: one block's tokens.
    document.index.entry("*".into()).or_default().max_size = 16;
    let host = host_of(document, 1, 1);
    let tokens: Vec<u32> = (1_000..1_016).collect();
    let spec = host.engine.spec();
    let seeds = HashSeeds::PLAIN;
    let sent = PromptHashes::under_document(&spec, Some(16), Some(&tokens), None, seeds);
    host.picked(&decide_prompt(&host, &sent, 1, None));
    host.picked(&decide_prompt(&host, &sent, 2, None));
    let recorded = BUFFERS.with(|buffers| {
        let columns = &buffers.borrow().columns;
        columns
            .each_ref()
            .map(|column| column.rows()[0].predicted_blocks)
    });
    assert_eq!(recorded, [1, 0]);
}

fn the_decode_stays_and_the_prefills_turn(host: &Host) {
    let sent = prompt(host, 1_000);
    let (prefill, decode) = host.picked(&decide_prompt(host, &sent, 1, None));
    let held = prefill_alone(worker_id(host.prefills[prefill].as_ref()));
    let mut prefills = BTreeSet::from([prefill]);
    for seed in 2..10 {
        let again = host.picked(&decide_prompt(host, &sent, seed, None));
        assert_eq!(again.1, decode, "seed {seed}");
        prefills.insert(again.0);
        let behind = decide_prompt(host, &sent, seed, Some(&held));
        assert_eq!(host.picked(&behind), (prefill, decode), "seed {seed}");
    }
    assert_eq!(prefills.len(), 4, "{prefills:?}");
}

/// Only the decode writes a sent prefix in this pair.
#[test]
fn a_decode_that_reads_alone_keeps_its_prompts_decode() {
    the_decode_stays_and_the_prefills_turn(&host_under("round_robin", "cache_aware"));
}

/// The stock sessions rule is uncapped. `assignment` places new keys and `kept` controls
/// whether the profile sees requests the rule places alone.
pub(super) fn kept_document(policy: &str, assignment: Assignment, kept: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::pair_presets(policy, policy).expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned().expect("the stock rule");
    (rule.assignment, rule.rule_placed) = (assignment, kept);
    document.set_rule(0, Some(rule));
    document.view.headers.extend(stock.view.headers);
    document
}

/// The decode picker subscribes to all four lease events via `Lifecycle::hears`.
fn kept_host(assignment: Assignment, kept: RulePlaced) -> Host {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let words = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears", move || Box::new(Hears(Arc::clone(&words))))
        .expect("a free picker name");
    let mut document = kept_document("round_robin", assignment, kept);
    document.generation = 3;
    let decode = document.profiles.get_mut("decode");
    decode.expect("the decode profile").pick = "hears".into();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    Host::under((spec.expect("a valid document"), heard), 2, 2)
}

/// With or without a claim, a verdict passes the pair's lease date to the session the call
/// read. Zero leaves the oldest reader's date unchanged. No verdict means no key lookup.
#[test]
fn a_decode_calls_verdict_hands_the_table_its_pairs_lease_date() {
    let (id, pinned) = (WorkerId, SessionVerdict::Pinned);
    let host = kept_host(Assignment::Delegate, RulePlaced::Told);
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: Some(1_000),
        sweep_micros: 100,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let call = |verdict: SessionVerdict| {
        let mut prefill = Targets::new();
        prefill.push(Target {
            id: id(1),
            ..Target::default()
        });
        let mut targets = Targets::new();
        targets.push(Target {
            id: id(102),
            ..Target::default()
        });
        let first = *prefill.first().expect("a prefill");
        targets.pair_under(&first, verdict, prefill.placing(), false);
        Decision::Pick(Pick {
            targets,
            ..Pick::default()
        })
    };
    // Times are in microseconds. A dispatch at 10 can update the session begun at 4,000
    // only if the call at 5,000 passes on the lease date.
    let rows = [
        (pinned, 10, [id(101), id(102)]),
        (SessionVerdict::Respill, 10, [id(101), id(102)]),
        (SessionVerdict::None, 10, [id(102), id(0)]),
        (pinned, 0, [id(102), id(0)]),
    ];
    for (hash, (verdict, lease, pins)) in (70..).zip(rows) {
        let facts = RequestFacts {
            now_micros: 5_000,
            session_key: Identity { hash, plain: None },
            ..facts()
        };
        let key = decode_session(&facts);
        table.lookup(key, 4_000, &rule);
        table.dispatched(key, pinned, id(102), 4_000);
        let asked = Cell::new(false);
        let made = || {
            asked.set(true);
            key
        };
        let none = || (Session::NONE, WorkerId(0));
        date_decode_claim(own, &call(verdict), made, 5_000, none, lease);
        let stated = verdict != SessionVerdict::None;
        assert_eq!(asked.get(), stated, "{verdict:?} under {lease}");
        table.dispatched(key, pinned, id(101), 10);
        assert_eq!(table.pins(key), Some(pins), "{verdict:?} under {lease}");
    }
    // Dispatch to 101 under the pair's lease must retire the call's claim on 102.
    let facts = RequestFacts {
        now_micros: 5_000,
        ..keyed()
    };
    let key = decode_session(&facts);
    let seen = table.lookup(key, 5_000, &rule);
    let made = table.claim(key, seen, id(102), 5_000, &rule);
    assert_eq!(made, Claim::Made(id(102)));
    let claimed = SessionVerdict::Claimed(id(102));
    let none = || (Session::NONE, WorkerId(0));
    date_decode_claim(own, &call(claimed), || key, 5_000, none, 10);
    table.dispatched(key, claimed, id(101), 10);
    assert_eq!(table.pins(key), Some([id(101), id(0)]), "with a claim");
}

/// A keyless repeat isolates the record from the pin. Here a side placed by the rule under
/// `Untold` records no send, so the repeat may draw a different worker.
#[test]
fn each_sides_record_keeps_a_prompt_by_the_sides_own_word() {
    const PROMPTS: u32 = 16;
    let downs = [None, Some(Side::Prefill), Some(Side::Decode)];
    let words = [RulePlaced::Untold, RulePlaced::Told];
    for (kept, down) in words.into_iter().flat_map(|w| downs.map(|d| (w, d))) {
        let case = format!("{kept:?}, {down:?} down");
        let document = kept_document("cache_aware", Assignment::Delegate, kept);
        let host = host_of(document, 4, 4);
        let classes = every(4, 4);
        let decide = |hashes: &PromptHashes, seed: u64, key: Option<u64>| {
            let Asks(mut request, lists, _) = host.asks(&classes, false);
            request.facts = RequestFacts {
                seed,
                session_key: key.map_or(Identity::NONE, Identity::hashed),
                ..facts()
            };
            hashes.write_to(&mut request.facts);
            let now = Instant::now();
            let decision = lists.decide(&host.engine, None, now, &mut request, None);
            let stated = decision.pick().is_some_and(|pick| pick.overlap().of != 0);
            (host.picked(&decision), stated)
        };
        let mut back = [0; 2];
        for at in 0..PROMPTS {
            let (key, seed) = (Some(500 + u64::from(at)), u64::from(at));
            let (pinned, _) = decide(&prompt(&host, 1_000_000 + 1_000 * at), seed, key);
            let gone = match down {
                Some(Side::Prefill) => Some(&host.prefills[pinned.0]),
                Some(Side::Decode) => Some(&host.decodes[pinned.1]),
                _ => None,
            };
            if let Some(worker) = gone {
                worker.set_status(WorkerStatus::NotReady);
            }
            let sent = prompt(&host, 2_000_000 + 1_000 * at);
            let (went, stated) = decide(&sent, seed, key);
            if let Some(worker) = gone {
                worker.set_status(WorkerStatus::Ready);
            }
            let stayed = (went.0 == pinned.0, went.1 == pinned.1);
            let stands = (down != Some(Side::Prefill), down != Some(Side::Decode));
            assert_eq!(stayed, stands, "{case}: prompt {at}");
            // An `Untold` prefill suppresses overlap regardless of who placed the decode.
            let prefill_told = kept == RulePlaced::Told || down == Some(Side::Prefill);
            assert_eq!(stated, prefill_told, "{case}: prompt {at}: stated");
            let (next, _) = decide(&sent, seed + 1, None);
            back[0] += u32::from(next.0 == went.0);
            back[1] += u32::from(next.1 == went.1);
        }
        for (side, back) in [(Side::Prefill, back[0]), (Side::Decode, back[1])] {
            if down == Some(side) || kept == RulePlaced::Told {
                assert_eq!(back, PROMPTS, "{case}: {side:?}, recorded");
            } else {
                assert!(back < PROMPTS, "{case}: {side:?}, kept from the record");
            }
        }
    }
}

/// If the keyless call's stages choose the same decode, the held pair's `Untold` must
/// still suppress the record write.
#[test]
fn the_decode_asked_again_writes_by_the_word_of_the_pair_that_holds_it() {
    let document = kept_document("cache_aware", Assignment::Delegate, RulePlaced::Untold);
    let host = host_of(document, 4, 1);
    let classes = every(4, 1);
    let decide = |hashes: &PromptHashes, key: Option<u64>, held: Option<&Target>| {
        let Asks(mut request, lists, _) = host.asks(&classes, false);
        request.facts = RequestFacts {
            seed: 1,
            session_key: key.map_or(Identity::NONE, Identity::hashed),
            ..facts()
        };
        hashes.write_to(&mut request.facts);
        lists.decide(&host.engine, None, Instant::now(), &mut request, held)
    };
    let untold = |decision: &Decision| decision.pick().expect("a pick").decode_untold();
    // Each decision reads the clock. A four-hour stall between them could expire the pin.
    decide(&prompt(&host, 1_000), Some(500), None);
    let sent = prompt(&host, 2_000);
    let followed = decide(&sent, Some(500), None);
    assert!(untold(&followed), "the rule placed the decode");
    let held = first_target(&followed);
    let again = decide(&sent, None, Some(&held));
    assert!(untold(&again), "the word of the pair that holds it");
    decide(&sent, None, None);
    let recorded: Vec<u32> = BUFFERS.with(|buffers| {
        let column = &buffers.borrow().columns[1];
        column
            .rows()
            .iter()
            .map(|held| held.predicted_blocks)
            .collect()
    });
    assert_eq!(recorded, [0]);
}

/// Pair decisions stamp distinct prefill and decode session hits and clear both kept buffers
/// on return so subsequent decisions on the same thread do not inherit the previous key's hit.
#[test]
fn pair_session_hit_stamps_both_sides_and_clears_kept_rows() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "weighted": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "weighted", "decode": "weighted" }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("pair affinity spec parses");
    let spec = AppliedSpec::validate(&doc).expect("pair affinity spec validates");
    let host = Host::under((spec, Arc::default()), 2, 2);
    let classes = every(2, 2);
    let now = Instant::now();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let prefill_facts = RequestFacts {
        phase: Phase::Prefill,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        ..prefill_facts
    };
    let _ = table.claim(
        prefill_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.prefills[0].as_ref()),
        0,
        &rule,
    );
    let _ = table.claim(
        decode_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.decodes[1].as_ref()),
        0,
        &rule,
    );

    // Load the pinned workers (prefill 0, decode 1) while prefill 1 and decode 0 stay idle.
    host.prefills[0].increment_load();
    host.decodes[1].increment_load();

    let decide = |key: Option<&str>| {
        let Asks(mut request, lists, _) = host.asks(&classes, false);
        request.facts = RequestFacts {
            seed: 1,
            session_key: key.map_or(Identity::NONE, Identity::plain),
            ..facts()
        };
        let decision = lists.decide(&host.engine, None, now, &mut request, None);
        host.picked(&decision)
    };

    // Keyed request favors loaded pinned prefill 0 and loaded pinned decode 1.
    assert_eq!(decide(Some("talk-1")), (0, 1));
    // Unkeyed request on the same thread must not inherit either kept row's session_hit.
    assert_eq!(decide(None), (1, 0));
    // Repeat keyed then another key on the same thread.
    assert_eq!(decide(Some("talk-1")), (0, 1));
    assert_eq!(decide(Some("talk-2")), (1, 0));
}

/// A later decode follows the held pair's canary bit even when current request headers change.
#[test]
fn later_decode_follows_held_pair_canary_not_changed_request_header() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-canary"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "live_decode": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            },
            "canary_decode": {
                "filter": ["healthy", "has-capacity"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            },
            "prefill_plain": {
                "filter": ["healthy"],
                "pick": "passthrough"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill_plain", "decode": "live_decode" },
                "canary": {
                    "profile": { "prefill": "prefill_plain", "decode": "canary_decode" },
                    "header": { "name": "x-canary", "values": ["1"] }
                }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("canary pair spec parses");
    let catalog = StageRegistry::builtin().following_first_decisions();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("canary pair spec validates");
    let host = Host::under((spec, Arc::default()), 1, 3);
    let classes = every(1, 3);
    let now = Instant::now();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let _ = table.claim(
        decode_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.decodes[1].as_ref()),
        0,
        &rule,
    );
    table.dispatched(
        decode_facts.session(),
        SessionVerdict::Claimed(worker_id(host.decodes[1].as_ref())),
        worker_id(host.decodes[1].as_ref()),
        0,
    );
    table.respilled(
        decode_facts.session(),
        worker_id(host.decodes[0].as_ref()),
        0,
    );

    // Decode 0 is overloaded (still kept by live_decode's [healthy]), decode 1 is loaded, decode 2 idle.
    assert!(host.decodes[0].set_overloaded(true));
    host.decodes[0].increment_load();
    host.decodes[1].increment_load();

    // First decision has no canary header -> held pair runs live_decode (under_canary = false).
    let Asks(mut first_req, first_lists, _) = host.asks(&classes, true);
    first_req.facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let first = first_lists.decide(&host.engine, None, now, &mut first_req, None);
    let held = *first
        .pick()
        .expect("first pick")
        .targets
        .first()
        .expect("first target");
    assert!(!held.pair.expect("pair").decode_placing.under_canary());
    assert_eq!(host.picked(&first).1, 0);

    // Later decode arrives WITH canary header: must still follow held live_decode, keeping hit on 0.
    let canary_headers = [Header {
        name: 0,
        value: "1",
    }];
    let Asks(mut later_req, later_lists, _) = host.asks(&classes, false);
    later_req.facts = RequestFacts {
        headers: &canary_headers,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let later = later_lists.decide(&host.engine, None, now, &mut later_req, Some(&held));
    assert_eq!(
        host.picked(&later).1,
        0,
        "later decode follows held live profile (keeps overloaded pin 0), ignoring changed canary header"
    );
}

/// Steering prefill profiles with a load-balancing affinity scorer lift overload; pin selection
/// must match the lifted pass so an overloaded preferred pin keeps session_hit.
#[test]
fn pair_prefill_session_hit_respects_weighing_overload_lift() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "weighing_prefill": {
                "filter": ["healthy", "has-capacity"],
                "score": [
                    { "prefix-affinity": { "weight": 1.0 } },
                    { "session-affinity": { "weight": 5.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            },
            "decode_plain": {
                "filter": ["healthy"],
                "pick": "passthrough"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "weighing_prefill", "decode": "decode_plain" }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("weighing pair spec parses");
    let spec = AppliedSpec::validate(&doc).expect("weighing pair spec validates");
    let host = Host::under((spec, Arc::default()), 3, 1);
    let classes = every(3, 1);
    let now = Instant::now();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let prefill_facts = RequestFacts {
        phase: Phase::Prefill,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let _ = table.claim(
        prefill_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.prefills[1].as_ref()),
        0,
        &rule,
    );
    table.dispatched(
        prefill_facts.session(),
        SessionVerdict::Claimed(worker_id(host.prefills[1].as_ref())),
        worker_id(host.prefills[1].as_ref()),
        0,
    );
    table.respilled(
        prefill_facts.session(),
        worker_id(host.prefills[0].as_ref()),
        0,
    );

    // Prefill 0 is overloaded, prefill 1 is healthy with equal load, prefill 2 is idle.
    // Because prefix-affinity weighs load against affinity, decide_pair lifts overload on prefill.
    assert!(host.prefills[0].set_overloaded(true));
    host.prefills[0].increment_load();
    host.prefills[1].increment_load();

    let Asks(mut req, lists, _) = host.asks(&classes, false);
    req.facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let decision = lists.decide(&host.engine, None, now, &mut req, None);
    assert_eq!(
        host.picked(&decision).0,
        0,
        "weighing prefill lifts overload, so preferred pin 0 survives and keeps session_hit"
    );
}

/// Decode session_hit must resolve within the chosen prefill's partner classes, not across
/// non-partner decodes outside the partner set.
#[test]
fn pair_decode_session_hit_resolves_within_chosen_prefill_partners() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "prefill_plain": {
                "filter": ["healthy"],
                "pick": "passthrough"
            },
            "decode_room": {
                "filter": ["healthy", "has-room"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill_plain", "decode": "decode_room" }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("partner decode spec parses");
    let spec = AppliedSpec::validate(&doc).expect("partner decode spec validates");
    let host = Host::under((spec, Arc::default()), 1, 3);
    // Sole prefill 0 partners only with decodes 0 and 2; decode 1 cannot partner.
    let classes = PartnerClasses::number(3, [&[0u32, 2][..]]);
    let now = Instant::now();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let _ = table.claim(
        decode_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.decodes[1].as_ref()),
        0,
        &rule,
    );
    table.dispatched(
        decode_facts.session(),
        SessionVerdict::Claimed(worker_id(host.decodes[1].as_ref())),
        worker_id(host.decodes[1].as_ref()),
        0,
    );
    table.respilled(
        decode_facts.session(),
        worker_id(host.decodes[0].as_ref()),
        0,
    );

    // Partner decodes 0 and 2 are both full (has_room = false), while non-partner 1 has room.
    // Within {0, 2}, has-room falls back softly so pin 0 survives and must beat idle 2.
    host.decodes[0].increment_load();
    let gates = Gates(|_| true, |decode| decode == 1);
    let Asks(mut req, mut lists, _) = host.asks(&classes, false);
    lists.admission = &gates;
    req.facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let decision = lists.decide(&host.engine, None, now, &mut req, None);
    assert_eq!(
        host.picked(&decision).1,
        0,
        "decode session_hit must resolve within partners {{0, 2}}, keeping hit on 0 under has-room soft fallback"
    );
}

/// Pair side shadows resolve session_hit against their own filters rather than inheriting
/// the live side's hit.
#[test]
fn pair_side_shadow_resolves_session_hit_against_its_own_filters() {
    use crate::engine::{
        in_process::pair::side_shadows::SidesSaid, records::with_shadow::Lends,
        view::SessionCountedUnder,
    };

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "prefill_plain": {
                "filter": ["healthy"],
                "pick": "passthrough"
            },
            "decode_live": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            },
            "decode_shadow": {
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill_plain", "decode": "decode_live" },
                "shadow": { "decode": "decode_shadow" }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("pair shadow spec parses");
    let spec = AppliedSpec::validate(&doc).expect("pair shadow spec validates");
    let host = Host::under((spec, Arc::default()), 1, 3);
    let classes = every(1, 3);
    let now = Instant::now();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let own = host.engine.loaded();
    let table = own.document.spec.engine().sessions();
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        session_key: Identity::plain("talk-1"),
        ..facts()
    };
    let _ = table.claim(
        decode_facts.session(),
        [WorkerId(0); 2],
        worker_id(host.decodes[1].as_ref()),
        0,
        &rule,
    );
    table.dispatched(
        decode_facts.session(),
        SessionVerdict::Claimed(worker_id(host.decodes[1].as_ref())),
        worker_id(host.decodes[1].as_ref()),
        0,
    );
    table.respilled(
        decode_facts.session(),
        worker_id(host.decodes[0].as_ref()),
        0,
    );

    host.decodes[1].increment_load();
    let tried = [worker_id(host.decodes[0].as_ref())];
    let Asks(mut req, lists, _) = host.asks(&classes, false);
    req.facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        tried: &tried,
        ..facts()
    };
    let sides = (own.members_of(lists.prefill), own.members_of(lists.decode));
    let mut said: SidesSaid = [None; 2];
    let lends: Lends<'_> = &|_| None;
    let mut decision = undecided();
    lists.decide_sides::<false>(
        own,
        sides,
        None,
        now,
        &mut req,
        (None, None),
        |_| None,
        overlap::no_list,
        |_| true,
        SessionCountedUnder::default,
        Some((&mut said, lends)),
        false,
        false,
        NoStep,
        &mut decision,
    );
    assert_eq!(host.picked(&decision).1, 0, "live decode keeps tried pin 0");
    let decode_shadow = said[PairSide::Decode.index()].expect("decode shadow ran");
    assert_eq!(
        decode_shadow.first,
        Some(worker_id(host.decodes[1].as_ref())),
        "decode shadow has not-tried so failover pin 1 must get session_hit and beat idle 2"
    );
}
