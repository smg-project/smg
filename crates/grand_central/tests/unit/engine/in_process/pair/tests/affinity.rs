//! What a pair's sides read and write of a prompt and of a key. Who was
//! sent a prompt and who holds it is read in each side's own column.
//! Each side reads and writes the record of the prompts sent under its
//! own word, the prefill's side writes first, and a pick among many
//! holders leaves no write out. Of each side's key under a sessions rule
//! the cases read its pin, its claim, its count and when a decision asks
//! where it is counted, the date of its life and the word its side is
//! told by.

use super::*;

/// A pair's first pick states what its prefill holds of the request
/// ([`Pick::overlap`](crate::engine::Pick::overlap)), where the
/// request's own profile reads who holds the prompt at the prefill
/// phase: with no prompt sent before, a miss of the request's blocks.
/// The decode asked again states nothing: its prefill ran, and no
/// column of the prefills is read for it. Neither does a pair whose
/// prefill side reads no holder, whatever its decode side reads.
#[test]
fn a_pairs_first_pick_states_what_its_prefill_holds() {
    use crate::engine::decision::Overlap;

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

/// The word a pair's pass states by is the lookup's for every model that
/// a binding names, under every document. The document's own word stands
/// ahead of the lookup where every binding that can be a model's first
/// binding of the prefill phase reads who holds a prompt by its own
/// profile: the bindings up to the first that names every model. A
/// document one of whose such bindings reads none says no such word: its
/// pass asks the model's binding. The word is the model's, as the lookup
/// is, and no request's own. A binding behind the first that names every
/// model can decide a request only under a document that states a request
/// field, and there this build's validator leaves no pair a side that
/// reads holders: the last row pins it. For a model that no binding names
/// the word answers yes where the lookup answers no, and no pass states
/// by it: such a request has no pick. A road that asks its lists by the
/// answer stands on a second word, said where the first is and one of
/// those bindings names every model: it answers as the lookup for every
/// model. Each document's row pins where the build says each word.
#[test]
fn the_documents_word_of_its_prefills_holders_is_the_lookups() {
    // Whether the build says the passes' word, whether it says the word of
    // a road that asks its lists by the answer, and the lookup's answer.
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
    // Two pair bindings: the models named `plain-*` take a prefill profile
    // that is drawn, and every other model one that reads holders.
    let mixed = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "reading": { "score": [ { "prefix-affinity": {} } ], "pick": "best" },
            "drawn": { "pick": "random" }
          },
          "bindings": [
            { "match": { "model": "plain-*" }, "plan": "pd-pair",
              "profiles": { "prefill": "drawn", "decode": "drawn" } },
            { "plan": "pd-pair",
              "profiles": { "prefill": "reading", "decode": "drawn" } }
          ]
        }"#;
    let mixed: PolicySpec = serde_json::from_str(mixed).expect("a document of this build");
    assert_eq!(
        words(&mixed, "plain-1"),
        (false, false, false),
        "its own is drawn"
    );
    assert_eq!(words(&mixed, "any"), (false, false, true), "its own reads");
    // One binding that reads, and none that names every model: a model
    // outside its pattern has no binding. The passes' word is said all the
    // same and answers yes for that model, which no pass states by: its
    // request has no pick. The word of a road that asks its lists by the
    // answer is not said, and answers as the lookup for that model too.
    let only = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "reading": { "score": [ { "prefix-affinity": {} } ], "pick": "best" },
            "drawn": { "pick": "random" }
          },
          "bindings": [
            { "match": { "model": "plain-*" }, "plan": "pd-pair",
              "profiles": { "prefill": "reading", "decode": "drawn" } }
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
    // The document that would say the word beside a request field: the
    // first binding names every model, asks a header and reads holders,
    // and a drawn pair stands behind it for a request without the header.
    // The build's walk ends at the first, and the lookup would answer by
    // it too. This build's validator refuses the document: no pair's side
    // reads who holds a prompt beside a request field. A build that admits
    // it turns this row to each word's equality with the lookup.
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
              "profiles": { "prefill": "reading", "decode": "drawn" } },
            { "plan": "pd-pair",
              "profiles": { "prefill": "drawn", "decode": "drawn" } }
          ]
        }"#;
    let asking: PolicySpec = serde_json::from_str(asking).expect("a document of this build");
    let refused = AppliedSpec::validate(&asking).err();
    let refused = refused.map(|refusal| format!("{refusal:?}"));
    let named = |text: &str| text.contains("bindings[0].profiles.prefill");
    assert!(refused.as_deref().is_some_and(named), "{refused:?}");
}

/// Under `cache_aware` on both sides, a prompt sent to a pair goes to
/// that pair again under any draw: each side reads its own list's
/// column of who was sent the prompt, and its pick is written behind
/// it. Prompts nobody was sent are placed by their draws, on more than
/// one pair.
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

/// The decode asked again behind a held prefill reads the decodes'
/// column: it goes to the decode its prompt was sent to, under any
/// draw.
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

/// The decode asked again writes no prefill's record. Behind a held
/// prefill that is not the one its prompt was sent to, it goes to the
/// prompt's decode, and the prompt's next first decisions still go to
/// the pair it was sent to, under any draw.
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

/// A binding of the decode phase alone listed ahead of the pair's takes
/// a decode request asked alone and leaves the pair its decode side.
/// The decodes' list keeps the record that side reads where the first
/// binding reads none, so a prompt's decode stays there too.
#[test]
fn a_decode_binding_listed_ahead_leaves_the_pair_its_record() {
    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("round_robin").expect("a preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let turns = stock.profiles.into_values().next();
    let turns = turns.expect("the preset's profile");
    document.profiles.insert("ahead".into(), turns);
    the_decode_stays_and_the_prefills_turn(&host_of(document, 4, 4));
}

/// A host's indexes of cache events: one chain index for every model,
/// of blocks of the sixteen tokens [`prompt`] hashes by.
struct Indexes(Arc<ChainIndex>);

impl overlap::CacheIndexes for Indexes {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn overlap::CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }
}

/// The document of [`decodes_with_blocks`]: prefills that take turns
/// and decodes under `cache_aware`, behind a binding of the decode
/// phase alone listed ahead of the pair's, `cache_aware` too. Where
/// `pair_alone`, the pair's decode profile reads sent prefixes alone
/// (`source: predictor`) and the binding ahead reads cache events too.
/// Where not, the two stand the other way round.
fn decode_binding_ahead(pair_alone: bool) -> PolicySpec {
    use crate::document::spec::{AffinitySource, ScoreSpec, ScoreStage};

    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("cache_aware").expect("a preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let aware = stock.profiles.into_values().next();
    let aware = aware.expect("the preset's profile");
    document.profiles.insert("ahead".into(), aware);
    let alone = if pair_alone { "decode" } else { "ahead" };
    let profile = document.profiles.get_mut(alone).expect("the profile");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    document
}

/// A host of four prefills and four decodes under
/// [`decode_binding_ahead`]. The host's index of cache events holds a
/// block of another prompt for every decode. The decodes' pool keeps
/// the word of the binding ahead, which is never the pair's decode
/// profile's here.
fn decodes_with_blocks(pair_alone: bool) -> Host {
    let host = host_of(decode_binding_ahead(pair_alone), 4, 4);
    let spec = host.engine.spec();
    let engine = spec.engine();
    assert_eq!(
        engine.side_reads_sent_alone(MODEL, Phase::Decode),
        pair_alone
    );
    let pools_word = engine.pool_record_for(MODEL, Phase::Decode);
    assert_eq!(pools_word, Some(!pair_alone), "the binding ahead's");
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
    host
}

/// A pair's decode side reads the record of sent prefixes by its own
/// profile's word, whichever profile its pool keeps the record for.
/// The index of cache events holds a block for every decode, and a
/// binding of the decode phase alone is listed ahead of the pair's.
/// Where the pair's decode profile reads sent prefixes alone, a
/// prompt's decode stays, at the pair's first decision and at the
/// decode asked again: that side is handed what it sent to a worker
/// with a block, and its pick is written there. Where the binding
/// ahead reads alone and the pair's decode profile reads cache events
/// too, that side reads the index for those workers, as before: a
/// prompt the index holds for none of them takes its draws.
#[test]
fn a_pairs_decode_side_reads_the_record_by_its_own_profiles_word() {
    the_decode_stays_and_the_prefills_turn(&decodes_with_blocks(true));

    let host = decodes_with_blocks(false);
    let sent = prompt(&host, 1_000);
    let decodes: BTreeSet<usize> = (1..33)
        .map(|seed| host.picked(&decide_prompt(&host, &sent, seed, None)).1)
        .collect();
    assert!(decodes.len() > 1, "{decodes:?}");
}

/// A document that turns a side's word of the record is read by the
/// pair's next decision, inside the second a list's table stands. The
/// word is read once a table, and the table is of the list's value,
/// which is made under one applied document and read under it alone.
/// Every decision here is made at one instant, so a table that stood
/// across the apply would be read by each of them. Under the first
/// document the pair's decode profile reads cache events too: the index
/// holds a block for every decode, the side reads no record, and a
/// prompt the index holds for no decode takes its draws. The next
/// document's decode profile reads sent prefixes alone: its first
/// decision writes the prompt's decode, and the prompt stays there.
#[test]
fn a_document_that_turns_a_sides_word_is_read_by_the_next_decision() {
    let host = decodes_with_blocks(false);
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

    let mut next = decode_binding_ahead(true);
    next.generation = 4;
    let next = AppliedSpec::validate(&next).expect("a valid document");
    let applied = host.engine.apply(next);
    applied.expect("a number above the standing one");
    let first = decode(33);
    for seed in 34..66 {
        assert_eq!(decode(seed), first, "seed {seed}");
    }
}

/// Each side's column is its own list's, whatever the lists' sizes:
/// over two prefills and four decodes a prompt sent to a pair goes to
/// that pair again under any draw.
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

/// The maker of a host that counts a key's requests by the decisions it
/// holds: the count stands under the session's number.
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

/// The key of the capped cases' request, in the clear.
const TALK: &str = "talk-1";

/// A host of `prefills` and `decodes` workers under the pair of the
/// stock sessions presets and a rule with the in-flight cap `cap`,
/// which places a key on the worker with the fewest requests.
fn ruled_host(cap: u16, prefills: usize, decodes: usize) -> Host {
    use crate::document::spec::Assignment;

    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.bindings[0].sessions.clone();
    let ruled = rule.as_mut().expect("the stock rule");
    (ruled.inflight_cap, ruled.assignment) = (cap, Assignment::MinLoad);
    document.bindings[0].sessions = rule;
    host_of(document, prefills, decodes)
}

/// [`ruled_host`] under an in-flight cap of two.
fn capped_host(prefills: usize, decodes: usize) -> Host {
    ruled_host(2, prefills, decodes)
}

/// The name each side of [`TALK`]'s request is counted under where the
/// session's number names the count: the prefill side's, then the
/// decode side's.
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

/// Under a capped sessions rule each side of a pair reads the count of
/// its key's requests on a worker's object, under the name the
/// request's maker states for that side's session. A maker that says
/// nothing is of a host whose own guard counts: the key's text names
/// both sides. A maker of a host that counts by the decisions it holds
/// says the session's number, and each side keeps a session of its
/// own: the prefills' count stands under the prefill side's number and
/// the decodes' under the decode side's. A side whose pin carries the
/// cap under its own name hands the key on, and a count under any
/// other name is no count of that side's key.
#[test]
fn a_pairs_sides_read_their_keys_count_under_the_name_the_maker_states() {
    /// The key's first pair is placed and both its sides dispatched,
    /// two requests of the key are counted on each side's worker
    /// under that side's name of `names`, the prefills' first, and
    /// the key's next pair is decided: each side's verdict.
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
    // Each side under its own session's number: the other side's is no
    // count of its key.
    let crossed = [numbers[1], numbers[0]];
    assert_eq!(decided(true, crossed), kept, "the other side's number");
}

/// A decode asked again under a capped rule reads its key's count as
/// its first decision does, under the name the request's maker states.
/// A host that counts the request on its first decode across the call
/// says so, and its guard counts under the request's key: that
/// decode's record is read with one of the key's requests less. One
/// other request of the key there leaves the request on its decode
/// under a cap of two, and two hand it on. A host that says nothing is
/// read as it counts: the request is one of the key's there. A host
/// that counts by the decisions it holds is read under the decode
/// side's number.
#[test]
fn a_decode_asked_again_reads_its_keys_other_requests_on_its_first_decode() {
    /// A pair's request is decided with its decode sent later, and
    /// its prefill dispatched. `others` requests of the key stand on
    /// the decode it chose, under `name`, and the host's guard counts
    /// the request itself there under the key's text. The decode is
    /// asked again: whether it stands, and the side's verdict.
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

/// A decode asked again takes the key's pin with it from the first claim
/// of its own pair alone. A key that idled out behind a pair's first
/// decision starts over, and a second request of the key that claims the
/// same decode holds a claim of its own. The first pair's decode, asked
/// again, then claims its decode behind that claim, and its dispatch
/// leaves both: the key's next request follows the second request's
/// decode, though it is the busier of the two by then.
#[test]
fn a_decode_asked_again_leaves_the_claim_of_a_later_request_of_its_key() {
    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.bindings[0].sessions.clone();
    let ruled = rule.as_mut().expect("the stock rule");
    // A key idles out inside the life of a pair's lease.
    (ruled.ttl_s, ruled.sweep_s) = (1, 1);
    ruled.assignment = Assignment::MinLoad;
    document.bindings[0].sessions = rule;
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
    // The first pair claims the one decode that is ready.
    host.decodes[1].set_status(WorkerStatus::NotReady);
    let mut first = decided(now);
    assert_eq!(verdict(first.decision()), claimed(0), "the first claim");
    first.dispatched(now);
    // Past the key's idle time a second request claims that decode anew.
    let second = decided(later);
    assert_eq!(verdict(second.decision()), claimed(0), "the second claim");
    // The first pair's decode, asked again, lands on the other decode and
    // claims it.
    host.decodes[0].set_status(WorkerStatus::NotReady);
    host.decodes[1].set_status(WorkerStatus::Ready);
    let again = *first.decide_decode_under(&asks, later).expect("a decision");
    assert_eq!(verdict(&again), claimed(1), "the call's claim");
    first.dispatched_decode(later);
    // The key's next request, with the first decode ready again and the
    // busier of the two: the load alone would take the call's decode.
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

/// A pair's decision asks its request's maker where the key's requests
/// are counted under a document that reads the count, once a decision,
/// and under no other: a rule with no cap asks nothing, and neither
/// does a binding with no rule.
#[test]
fn a_pairs_decision_asks_where_a_key_is_counted_under_a_capped_rule_alone() {
    use std::cell::Cell;

    /// A maker that counts how often it is asked.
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

/// A pick of a decode that holds the whole prompt, among however many
/// holders, moves no count of writes left out through the pair's own
/// decision: the decode side's write is handed the decode side's
/// column. Ten decodes are each sent the prompt once. Then, while a
/// reader holds the record, a thread of its own picks the ninth and the
/// tenth and ends: a write it had kept would be left out there, as the
/// write of a prompt no decode was sent is.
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
    // The count is live in this setup: every block of a prompt no
    // decode was sent is still to add, and its write meets the reader.
    assert_eq!(left_out_behind(&prompt(&host, 2_000), &[9]), 1);
}

/// The prefill side's twin of the case above: the prefill side's write
/// is handed the prefill side's column. Ten prefills are each sent the
/// prompt once, each decision held to its one place of the prefill
/// list. Then, while a reader holds the record, a thread of its own
/// picks the ninth and the tenth and ends, and no write is left out.
#[test]
fn a_pick_of_a_ninth_prefill_holder_leaves_nothing_out() {
    let pair = PolicySpec::pair_presets("cache_aware", "round_robin");
    let host = host_of(pair.expect("the pair presets"), 10, 2);
    // One instant for every decision: the list's table is read once.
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
    // The count is live here too: a prompt no prefill was sent has
    // every block still to add, and its write meets the reader.
    assert_eq!(left_out_behind(&prompt(&host, 2_000), &[9]), 1);
}

/// Who placed a side, and whether its rule keeps it from the profile.
type SideWord = (PlacedBy, bool);

/// Each side's word of `decision`: the prefill side's, then the decode
/// side's.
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

/// The words a stage hears of a pair's side: each word and its side.
type SideWords = Vec<(&'static str, Side)>;

/// The request of `key` served through its guard as its host serves
/// it: decided, its prefill dispatched, its decode sent as `sent` says
/// and both sides ended. The two places, each side's word as the
/// guard's pick states it behind every call, and what the stages heard.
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

/// Each side of a pair is told to the stages by its own word, through
/// the engine's entries and a guard's words. A key's first pair is the
/// stages' on both sides. Its next follows both pins and is the
/// rule's on both. With the worker of its prefill pin down, the stages
/// place the prefill beside a decode the rule placed, and the other
/// way round with the worker of its decode pin down. Under the rule's
/// word `untold` a stage hears the issue and the dispatch of a side
/// the stages placed and of no side the rule placed alone, and the end
/// of both. Under its default word a stage hears every word. The case's
/// stage names all four words: the engine tells a stage a word only
/// where the stage names it (`Lifecycle::hears`).
///
/// So it is for a decode sent with its prefill, for one decided again
/// behind its prefill, and for one sent there with no call. A decode
/// the stages placed at the pair's first decision stays the stages'
/// where it is decided again: the call follows the claim that decision
/// made for the key, and places nothing. The pick the guard keeps
/// behind the call states the first decision's word of the prefill
/// side.
///
/// A gateway's sticky map tags a key by its role
/// (`model_gateway/src/policies/registry.rs:762-769`) and selects a
/// pair's two roles apart, each once a request
/// (`model_gateway/src/routers/common/placement.rs:3026`, `:3088`): a
/// role whose pin stands under its cap asks its policy nothing
/// (`registry.rs:794-797`), beside a role its policy places.
#[test]
fn a_guard_tells_each_side_of_a_pair_by_the_sides_own_word() {
    let (prefill, decode) = (Side::Prefill, Side::Decode);
    let stages: SideWord = (PlacedBy::Stages, false);
    // What a stage hears of a request whose sides state `words`.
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
            // A key of the case's own: the stages place its first
            // pair, which pins it on both sides.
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
            // The rule follows a pin that stands, and the stages place
            // the side whose pin's worker is down.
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

/// The session table hears the dispatch of a side its rule keeps from
/// the profile. Under a rule whose own assignment places a new key,
/// both sides of the key's first pair are the rule's, and no stage
/// hears their issue or their dispatch. The host takes the pick's
/// second target, the other decode: the decode's dispatch pins the key
/// there, and the key's next pair follows it.
///
/// A gateway's sticky map keeps the worker a key's request went to,
/// whoever placed it (`model_gateway/src/policies/registry.rs:832-841`).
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

/// A guard's decode call dates the claim it makes by its pair's lease.
/// The pair's first decision claims a decode for the key, and that
/// decode is down at the call, a second later: the call claims the
/// other decode. The guard's release for a refused commit is told under
/// the pair's lease and takes the call's claim back. The key's next
/// pair follows the decode the first decision claimed.
#[test]
fn a_guards_decode_call_claims_under_its_pairs_lease() {
    let mut document = kept_document("round_robin", Assignment::Delegate, RulePlaced::Told);
    let rule = document.bindings[0].sessions.as_mut();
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

/// A decode call that follows a pin hands the session table its pair's
/// lease date through each of its two entries. One is a guard's call,
/// and the other issues no lease. The pair's first decision is older than
/// the key's idle time by the call. Another request began the key's new
/// life and was served, and the call follows that pin.
///
/// A word under the pair's lease is then of that life, and a word one
/// microsecond older is not.
///
/// A gateway's sticky map pins a decode where that role's selection
/// picks it (`model_gateway/src/policies/manual.rs:322-368`).
#[test]
fn a_decode_call_that_follows_a_pin_dates_its_keys_life_through_each_entry() {
    for leased in [true, false] {
        let mut document = kept_document("round_robin", Assignment::Delegate, RulePlaced::Told);
        let rule = document.bindings[0].sessions.as_mut();
        let rule = rule.expect("the pair's rule");
        (rule.ttl_s, rule.sweep_s, rule.recovery) = (1, 1, Recovery::Latest);
        let host = host_of(document, 2, 2);
        let classes = every(2, 2);
        let mut asks = host.asks(&classes, true);
        asks.0.facts.session_key = Identity::hashed(7);
        // The pair's first decision, and its prefill's dispatch.
        let now = Instant::now() + Duration::from_secs(1);
        let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
        let mut guard = guard.expect("a decision");
        guard.dispatched(now);
        let issued = guard.lease().expect("the pair's lease").lease.issued_micros;
        assert_ne!(issued, 0, "the lease states its instant");
        // The key idles out. Another request of the key begins its new
        // life and is served.
        let later = now + Duration::from_secs(10);
        let other = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, later);
        let mut other = other.expect("a decision");
        other.dispatched(later);
        other.dispatched_decode(later);
        let served = first_target(other.decision())
            .pair
            .expect("a pair")
            .decode_id;
        // The first request's decode call follows that pin.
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

/// One decision of a pair for the prompt `hashes`, drawing by `seed`:
/// the pair's first, or the decode's again behind `held`.
fn decide_prompt(host: &Host, hashes: &PromptHashes, seed: u64, held: Option<&Target>) -> Decision {
    decide_prompt_at(host, hashes, seed, held, Instant::now())
}

/// [`decide_prompt`] at the instant `now`.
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

/// A side reads its own list's column and no other's: with
/// `cache_aware` on the prefills and `round_robin` on the decodes, a
/// prompt's prefill stays and its decodes take their turns.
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

/// How many entries each of the calling thread's two columns shows, the
/// prefills' first, as its last decision of a pair left them.
fn column_lengths() -> [usize; 2] {
    BUFFERS.with(|buffers| {
        let columns = &buffers.borrow().columns;
        columns.each_ref().map(|column| column.rows().len())
    })
}

/// A side whose phase reads no affinity is shown an empty column: its fill
/// stops at one test. The side that reads holds an entry a worker of its
/// list. The first three decisions run on one thread: each side's column
/// goes from read to not read once, and what the decision before left in
/// it is shown no more. A pair that its two draws decide runs no fill, and
/// shows both columns empty behind a decision that filled both.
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

/// The decode asked again is handed no column of the prefills: the one
/// its thread's decision before it filled is shown no more, and the
/// decodes' is filled for it.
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

/// A pair's two sides write one model's record, the prefill's side ahead
/// of the decode's. Under a record held to one placement the prefill's
/// write takes that placement, and the decode's write of the same block
/// finds it taken and gives its worker none. So the prompt's next pair
/// reads the prefills' column holding the prompt, and the decodes'
/// holding none of it.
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
    // The prompt's next pair reads what each side's record holds of it.
    host.picked(&decide_prompt(&host, &sent, 2, None));
    let recorded = BUFFERS.with(|buffers| {
        let columns = &buffers.borrow().columns;
        columns
            .each_ref()
            .map(|column| column.rows()[0].predicted_blocks)
    });
    assert_eq!(recorded, [1, 0]);
}

/// Asserts that under `host` a prompt's decode stays while its prefills
/// take their turns, and that the decode asked again behind a held
/// prefill is the prompt's too.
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

/// The mirror of `a_side_that_reads_no_affinity_keeps_its_own_rule`,
/// where the decode alone reads: with `round_robin` on the prefills and
/// `cache_aware` on the decodes, a prompt's decode stays and its prefills
/// take their turns. The decode's pick is written and none for the
/// prefill.
#[test]
fn a_decode_that_reads_alone_keeps_its_prompts_decode() {
    the_decode_stays_and_the_prefills_turn(&host_under("round_robin", "cache_aware"));
}

/// The stock pair document over `policy` on both sides, under a
/// sessions rule with no cap: `assignment` places a new key, and
/// `kept` is the rule's word of a request it places.
pub(super) fn kept_document(policy: &str, assignment: Assignment, kept: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::pair_presets(policy, policy).expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.bindings[0].sessions.clone().expect("the stock rule");
    (rule.assignment, rule.rule_placed) = (assignment, kept);
    document.bindings[0].sessions = Some(rule);
    document.view.headers.extend(stock.view.headers);
    document
}

/// A host of two workers a side under [`kept_document`] over round
/// robin, its decode profile picking through a stage that keeps what
/// it hears.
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

/// A decode call that states a verdict of its key hands the session
/// table its pair's lease date, with a claim and with none. The side's
/// dispatch is told under that lease, and it is then written into the
/// life the call read. A decode that states no verdict hands the table
/// nothing, and neither does a lease that states no instant.
///
/// A gateway's sticky map pins a decode where that role's selection
/// picks it (`model_gateway/src/policies/manual.rs:322-368`).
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
    // The call's pick: the held prefill (worker 1) with decode 102.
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
    // The call decides at 5,000. Its pair's lease is of 10, or states no
    // instant. Another request began the key's life at 4,000 and was
    // served on decode 102. The call follows that pin, and its send
    // lands on decode 101.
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
        // A decode that states no verdict never asks for its key.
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
    // The call begins a key's life at 5,000 and claims decode 102. Its
    // send lands on decode 101 under the lease's date: the claim goes.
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

/// Each side's record of sent prefixes keeps where a prompt went by
/// the side's own word. A key is pinned on both sides, and its next
/// request states a prompt nobody was sent: the rule follows a pin
/// that stands, and the stages place a side whose pin's worker is
/// down. The prompt then comes with no key. On a side the stages
/// placed it goes back to the worker it went to, and so it does on
/// every side under the rule's default word. On a side the rule keeps
/// from the profile the record took nothing: the prompt is placed
/// anew, and of sixteen prompts some go elsewhere.
///
/// The pick states what its prefill holds of the prompt by the prefill
/// side's word alone: under the word that keeps a request from the
/// profile it states nothing where the rule placed the prefill,
/// whatever placed the decode, and it states it where the stages placed
/// the prefill beside a decode the rule placed.
///
/// A gateway's policy is asked nothing behind a pin its sticky map
/// followed, so its record never sees that prompt
/// (`model_gateway/src/policies/registry.rs:794-797`), and each role's
/// policy keeps a record of its own
/// (`model_gateway/src/routers/common/placement.rs:2827-2828`).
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
        // The places of one decision of the prompt `hashes`, under
        // `key` where one is given.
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
        // How many prompts went back to their worker, a side.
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
            // The statement is the prefill side's: the stages placed
            // that side under the default word, or with its pin down.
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

/// The decode asked again takes the decode side's word of the pair that
/// holds it ahead of its side's write, which asks that word. A key's pin
/// is followed under a rule that keeps what it places from the profile.
/// The decode is then asked again behind that pair with no key: its own
/// stages find the one decode again, the word of the pair stands, and
/// the decode's record takes nothing of the prompt. So the prompt's next
/// pair reads a decodes' column that holds none of it.
#[test]
fn the_decode_asked_again_writes_by_the_word_of_the_pair_that_holds_it() {
    let document = kept_document("cache_aware", Assignment::Delegate, RulePlaced::Untold);
    let host = host_of(document, 4, 1);
    let classes = every(4, 1);
    // One decision of the prompt `hashes`, under `key` where one is
    // given: the pair's first, or the decode's again behind `held`.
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
    // The key is pinned, and its next request follows the pin: the rule
    // placed that pair, and keeps it from the profile. Each decision
    // reads the clock itself, and a pin stands for the rule's idle window
    // of four hours: only a run stalled that long between the two loses
    // it.
    decide(&prompt(&host, 1_000), Some(500), None);
    let sent = prompt(&host, 2_000);
    let followed = decide(&sent, Some(500), None);
    assert!(untold(&followed), "the rule placed the decode");
    let held = first_target(&followed);
    // With no key the decode asked again is placed by its own stages,
    // and it names the decode of the pair that holds it.
    let again = decide(&sent, None, Some(&held));
    assert!(untold(&again), "the word of the pair that holds it");
    // What the decodes' column holds of the prompt by the record, read
    // by the prompt's next pair: nothing.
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
