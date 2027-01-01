use std::{
    cell::{Cell, RefCell},
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    thread,
    time::Instant,
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

use super::{InForce, Loaded, SpecHandle};
use crate::{
    document::spec::{AppliedSpec, BindingSpec, Match, Pairing, PolicySpec, ProfileNames},
    engine::{
        decision::{Decision, Target, Targets},
        decision_engine::{Decides, DecisionEngine, DecisionRefused, Request, RequestMaker},
        explain::shadow::{ShadowCounts, Shadowed},
        framework::{EncodeItems, EncodePlaced, Issuing, Picker, Scorer, TieBand},
        in_process::{
            lists::PublishedList,
            membership::tests::{handed, id, registry, remove},
            single::tests::{
                decided, hearing_spec_at, hearing_stages, keyed_by_block, keyed_cache_aware,
                lending, pool, request, Asks, Heard, MODEL,
            },
            task::tests::stock,
            InProcess, LendsLists, WorkerLists,
        },
        prompt_hashes::HashSeeds,
        view::{Candidate, RequestFacts, WorkerId},
    },
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle, DEFAULT_MEAN_PREFILL_TOKENS},
    store::{GatewayId, StaleGeneration},
    tracking::{
        lease::{EventKind, EventSet, Membership},
        DecisionGuard, Lease, Placement, PlacementSide, ReleaseReason, Side,
    },
};

mod said_two_specs_on;
mod start_warning;

impl InProcess {
    #[cfg(feature = "controller")]
    pub(crate) fn behind_the_store_for_test(step: impl FnOnce() + 'static) {
        behind_the_store(step);
    }

    pub(crate) fn loaded(&self) -> Loaded<'_, 'static> {
        self.under(Box::leak(Box::new(self.document.load_full())))
    }

    pub(crate) fn standing_spec(&self) -> &'static AppliedSpec {
        &self.loaded().document.spec
    }

    /// Each such profile holds a document of its own, so the 65,535 profile numbers of the process
    /// cannot be spent by a spec; the numbers are taken from the engine's own document.
    pub(crate) fn with_no_number(self) -> Self {
        let mut document = Arc::into_inner(self.document)
            .expect("an engine no thread shares holds its document alone")
            .into_inner();
        let held = Arc::get_mut(&mut document);
        let held = held.expect("an engine no thread shares holds its document alone");
        for named in &mut held.named {
            named.number = None;
        }
        Self {
            document: Arc::new(ArcSwap::new(document)),
            ..self
        }
    }

    pub(crate) fn decide_without_lease(
        &self,
        maker: &impl LendsLists,
        now: Instant,
    ) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
        let document = self.in_force();
        self.under(&document).decide_without_lease(maker, now)
    }

    pub(crate) fn decide_decode_without_lease(
        &self,
        maker: &impl LendsLists,
        held: &Target,
        now: Instant,
    ) -> Result<Decision, DecisionRefused> {
        let document = self.in_force();
        self.under(&document)
            .decide_decode_without_lease(maker, held, Default::default(), 0, now)
    }

    pub(crate) fn decide_encode_without_lease(
        &self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        now: Instant,
    ) -> Result<Decision, DecisionRefused> {
        self.decide_encode_without_lease_beside(maker, items, placed, now, None)
    }

    pub(crate) fn decide_encode_without_lease_beside(
        &self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<Decision, DecisionRefused> {
        let document = self.in_force();
        self.under(&document)
            .decide_encode_without_lease(maker, items, placed, None, now, sides)
    }

    pub(crate) fn count_shadow(&self, said: Option<Shadowed>) {
        let document = self.in_force();
        self.under(&document).count_shadow(said);
    }

    pub(crate) fn decide_without_lease_beside(
        &self,
        maker: &impl LendsLists,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
        let document = self.in_force();
        self.under(&document)
            .decide_without_lease_beside(maker, None, now, sides)
    }

    pub(crate) fn count_sides(&self, said: [Option<Shadowed>; 2], again: bool) {
        let document = self.in_force();
        self.under(&document).count_sides(said, again);
    }

    pub(crate) fn decide_decode_without_lease_beside(
        &self,
        maker: &impl LendsLists,
        held: &Target,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<Decision, DecisionRefused> {
        let document = self.in_force();
        self.under(&document).decide_decode_without_lease_beside(
            maker,
            held,
            Default::default(),
            0,
            now,
            sides,
        )
    }
}

impl InForce {
    pub(in crate::engine::in_process) fn shadow_tables(&self) -> &OnceLock<Box<ShadowCounts>> {
        &self.shadow_tables
    }
}

#[derive(Debug, Default)]
struct AmongJoined(Mutex<Vec<WorkerId>>);

impl Lifecycle for AmongJoined {
    fn on_membership(&self, change: &Membership<'_>) {
        if let Membership::Added(id) = *change {
            self.0.lock().push(id);
        }
    }
}

impl Picker for AmongJoined {
    fn name(&self) -> &'static str {
        "among-joined"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let joined = self.0.lock();
        let heard = |at: &u32| joined.contains(&candidates[*at as usize].id);
        let among: Vec<u32> = kept.iter().copied().filter(heard).collect();
        Random.pick(facts, candidates, &among, scores, band, out);
    }
}

fn among_joined(number: u64) -> AppliedSpec {
    let mut stages = StageRegistry::builtin();
    let make = || -> Box<dyn Picker> { Box::new(AmongJoined::default()) };
    stages.picker("among-joined", make).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "among-joined".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    spec.expect("the stages hold the picker")
}

#[test]
fn a_new_documents_stages_hear_the_standing_workers_before_its_first_decision() {
    let engine = InProcess::new(among_joined(1));
    engine.set_registry(handed(&registry(3)));
    let members = PublishedList::new(pool(3));
    let asks = Asks::of(request(), Some(&members));
    let untold = decided(&engine, &asks).decision;
    assert!(untold.pick().is_none(), "no task ran: nobody was heard");

    let applied = engine.apply(among_joined(2));
    applied.expect("a number above the standing one");
    let told = decided(&engine, &asks).decision;
    let pick = told.pick().expect("a worker the stage heard join");
    assert_eq!(pick.trace.generation, 2, "under the new document");
}

#[test]
fn a_new_document_is_told_each_join_and_then_the_ids_that_stand() {
    let (first, before) = hearing_spec_at(1);
    let engine = InProcess::new(first);
    engine.set_registry(handed(&registry(2)));
    let (next, heard) = hearing_spec_at(2);
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");

    let heard = heard.lock();
    let words: Vec<&str> = heard.iter().map(|word| word.0).collect();
    assert_eq!(words, ["joined", "joined", "standing", "standing"]);
    for told in [&heard[..2], &heard[2..]] {
        let mut ids: Vec<WorkerId> = told.iter().map(|word| word.1).collect();
        ids.sort_by_key(|id| id.0);
        let mut standing = vec![id(0), id(1)];
        standing.sort_by_key(|id| id.0);
        assert_eq!(ids, standing);
    }
    assert!(before.lock().is_empty(), "the document replaced hears none");
}

fn sends_to(engine: &InProcess, to: &Target) -> u32 {
    let row = Candidate {
        id: to.id,
        dp_rank: to.dp_rank,
        ..Candidate::default()
    };
    let credit = &engine.standing_spec().engine().sent_credits[0];
    credit.read(&RequestFacts::default(), &row).requests
}

fn stock_anew(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut(name);
    profile.expect("the preset's profile").filter.reverse();
    AppliedSpec::validate(&document).expect("the document validates")
}

fn stock_delayed(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut(name);
    profile.expect("the preset's profile").sent_report_delay_ms = Some(60_000);
    AppliedSpec::validate(&document).expect("the document validates")
}

#[test]
fn a_count_of_sends_taken_over_stands_behind_the_joins_told_at_an_apply() {
    let engine = InProcess::new(stock("least_load", 1));
    engine.set_registry(handed(&registry(2)));
    let mut follow = None;
    engine.follow_registry(&mut follow);
    let members = PublishedList::new(pool(2));
    let asks = Asks::of(request(), Some(&members));
    let now = Instant::now();
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let sent_to = first.take(0).expect("the first target");
    first.dispatched(now);
    assert!([id(0), id(1)].contains(&sent_to.id), "a worker that stands");
    assert_eq!(sends_to(&engine, &sent_to), 1, "the send is counted");

    let applied = engine.apply(stock_delayed("least_load", 2));
    applied.expect("a number above the standing one");
    assert_eq!(engine.spec().generation(), 2);
    assert_eq!(sends_to(&engine, &sent_to), 1, "behind the told joins");
    engine.follow_registry(&mut follow);
    assert_eq!(sends_to(&engine, &sent_to), 1, "behind the read owed");
}

#[test]
fn a_send_to_a_worker_that_stands_no_more_is_not_taken_over_at_an_apply() {
    for (later, at_the_call) in [
        (stock_delayed("least_load", 2), 0),
        (stock_anew("least_load", 2), 1),
        (stock("least_load", 2), 1),
    ] {
        let engine = InProcess::new(stock("least_load", 1));
        let live = registry(2);
        engine.set_registry(handed(&live));
        let members = PublishedList::new(pool(2));
        let asks = Asks::of(request(), Some(&members));
        let now = Instant::now();
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut first = decided.expect("a decision");
        let sent_to = first.take(0).expect("the first target");
        remove(&live, usize::from(sent_to.id == id(1)));
        first.dispatched(now);
        assert_eq!(sends_to(&engine, &sent_to), 1, "the rank is entered");

        engine
            .apply(later)
            .expect("a number above the standing one");
        assert_eq!(sends_to(&engine, &sent_to), at_the_call, "at the call");
        let mut follow = None;
        engine.follow_registry(&mut follow);
        assert_eq!(sends_to(&engine, &sent_to), 0, "behind the read owed");
    }
}

fn cache_aware_under(number: u64, credits: bool) -> AppliedSpec {
    use crate::document::spec::{ScoreSpec, ScoreStage};
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut("cache_aware");
    for stage in &mut profile.expect("the preset's profile").score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = credits.then_some(true);
        }
    }
    AppliedSpec::validate(&document).expect("the document validates")
}

fn tokens_sent_to(engine: &InProcess, to: &Target) -> u64 {
    let row = Candidate {
        id: to.id,
        dp_rank: to.dp_rank,
        ..Candidate::default()
    };
    let credit = &engine.standing_spec().engine().sent_credits[0];
    credit.read(&RequestFacts::default(), &row).tokens
}

#[test]
fn a_later_document_that_writes_the_uncached_credit_counts_a_send_by_what_its_worker_holds() {
    const PROMPT: u32 = 4_096;
    let (engine, _tree) = lending(cache_aware_under(1, false));
    engine.set_registry(handed(&registry(2)));
    let members = PublishedList::new(pool(2));
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let send = |seed: u64| {
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.prompt_tokens = PROMPT;
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(asked, Some(&members))
        };
        let now = Instant::now();
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut guard = decided.expect("a decision");
        let sent_to = guard.take(0).expect("the first target");
        guard.dispatched(now);
        sent_to
    };
    let holder = send(0);
    assert_eq!(tokens_sent_to(&engine, &holder), u64::from(PROMPT));
    assert_eq!(send(1).id, holder.id, "the prompt goes back to its worker");
    assert_eq!(tokens_sent_to(&engine, &holder), 2 * u64::from(PROMPT));

    let applied = engine.apply(cache_aware_under(2, true));
    applied.expect("a number above the standing one");
    let stood = tokens_sent_to(&engine, &holder);
    assert_eq!(send(2).id, holder.id, "the prompt goes back to its worker");
    // The holder holds the whole prompt: nothing is left to prefill, so the send counts at the
    // floor, the mean `least-load` prefill.
    assert_eq!(
        tokens_sent_to(&engine, &holder) - stood,
        u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
        "the holder of the whole prompt is sent the mean prefill"
    );
}

fn two_limits(number: u64, limits: [u32; 2]) -> AppliedSpec {
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    document.generation = number;
    let mut late = document.profiles["least_load"].clone();
    late.sent_ttl_ms = Some(limits[1]);
    document.profiles.insert("late".into(), late);
    let stock = document.profiles.get_mut("least_load");
    stock.expect("the preset's profile").sent_ttl_ms = Some(limits[0]);
    let elsewhere = BindingSpec {
        matcher: Match {
            model: "elsewhere".into(),
            ..Match::default()
        },
        profile: Some("late".into()),
        ..BindingSpec::default()
    };
    document.bindings.insert(0, elsewhere);
    AppliedSpec::validate(&document).expect("the document validates")
}

fn sends_under(engine: &InProcess, limit_ms: u32, to: &Target, now_micros: u64) -> u32 {
    let row = Candidate {
        id: to.id,
        dp_rank: to.dp_rank,
        ..Candidate::default()
    };
    let facts = RequestFacts {
        now_micros,
        ..RequestFacts::default()
    };
    let mut counts = engine.standing_spec().engine().sent_credits.iter();
    let count = counts.find(|count| count.settings.ttl_ms == Some(limit_ms));
    let count = count.expect("a count under the limit");
    count.read(&facts, &row).requests
}

#[test]
fn a_count_under_another_limit_keeps_the_sends_that_limit_counts_at_an_apply() {
    let engine = InProcess::new(two_limits(1, [1, 9]));
    engine.set_registry(handed(&registry(2)));
    let members = PublishedList::new(pool(2));
    let asks = Asks::of(request(), Some(&members));
    let now = Instant::now();
    let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
    let mut first = decided.expect("a decision");
    let sent_to = first.take(0).expect("the first target");
    first.dispatched(now);
    let later = engine.clock().micros(now) + 2_000;
    assert_eq!(sends_under(&engine, 1, &sent_to, later), 0, "past one");
    assert_eq!(sends_under(&engine, 9, &sent_to, later), 1, "inside nine");

    let applied = engine.apply(two_limits(2, [9, 43]));
    applied.expect("a number above the standing one");
    let held = [9, 43].map(|limit| sends_under(&engine, limit, &sent_to, later));
    assert_eq!(held, [1, 1], "under the limit that stood and a longer one");
}

#[test]
fn a_document_whose_number_is_not_above_the_standing_one_is_refused() {
    let engine = InProcess::new(stock("random", 2));
    for offered in [1, 2] {
        let refused = StaleGeneration {
            standing: 2,
            offered,
        };
        assert_eq!(engine.apply(stock("least_load", offered)), Err(refused));
    }
    let standing = engine.spec();
    assert_eq!(standing.generation(), 2);
    assert!(!standing.needs().loads, "the document that stood");
}

#[test]
fn a_handle_shows_the_document_it_was_asked_under() {
    let engine = InProcess::new(stock("random", 1));
    let first = engine.spec();
    let copy = first.clone();
    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    assert_eq!((first.generation(), copy.generation()), (1, 1));
    assert_eq!(engine.spec().generation(), 2);
}

fn worded(number: u64, pairing: Pairing, sample: u32) -> AppliedSpec {
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = number;
    document.plans.pd_pair.pairing = pairing;
    document.explain.sample = sample;
    AppliedSpec::validate(&document).expect("the document validates")
}

#[test]
fn the_two_words_a_host_reads_by_one_load_turn_where_a_document_is_put_in_force() {
    let said = |engine: &InProcess| (engine.pairing(), engine.keeps_sample());
    let engine = InProcess::new(worded(1, Pairing::Strict, 0));
    assert_eq!(said(&engine), (Pairing::Strict, false), "as it was made");
    let turns = [
        (2, Pairing::Off, 1),
        (3, Pairing::Lenient, 0),
        (4, Pairing::Strict, 7),
    ];
    for (number, pairing, sample) in turns {
        let applied = engine.apply(worded(number, pairing, sample));
        applied.expect("a number above the standing one");
        assert_eq!(said(&engine), (pairing, sample != 0), "document {number}");
        let standing = engine.spec();
        let handle = (standing.pairing(), standing.engine().explain_sample() != 0);
        assert_eq!(said(&engine), handle, "as the document's handle says them");
    }
    let refused = engine.apply(worded(4, Pairing::Off, 0));
    assert!(refused.is_err(), "a number not above the standing one");
    assert_eq!(said(&engine), (Pairing::Strict, true), "what stood");
}

#[test]
fn the_word_on_profile_names_turns_where_a_document_is_put_in_force() {
    use crate::{document::spec::Override, stages::registry::StageRegistry};

    let catalog = StageRegistry::builtin().naming_profiles();
    let worded = |number: u64, allowed: bool| {
        let mut document = PolicySpec::preset("random").expect("a built-in preset");
        document.generation = number;
        if allowed {
            document.bindings[0].profile_override = Override::Allowed;
        }
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        spec.expect("the document validates")
    };
    let engine = InProcess::new(worded(1, false));
    assert!(!engine.takes_profile_names(), "as it was made");
    for (number, allowed) in [(2, true), (3, false), (4, true)] {
        let applied = engine.apply(worded(number, allowed));
        applied.expect("a number above the standing one");
        assert_eq!(engine.takes_profile_names(), allowed, "document {number}");
    }
    let refused = engine.apply(worded(4, false));
    assert!(refused.is_err(), "a number not above the standing one");
    assert!(engine.takes_profile_names(), "what stood");
    let made = InProcess::new(worded(1, true));
    assert!(made.takes_profile_names(), "made under the word");
}

#[test]
fn a_requests_profile_is_read_by_the_header_its_host_names() {
    use crate::{
        document::spec::Override,
        engine::{in_process::MAX_NAMED_PROFILE, HeaderRead},
        stages::registry::StageRegistry,
    };

    struct Unread;
    impl HeaderRead for Unread {
        fn header(&self, name: &str) -> Option<&[u8]> {
            panic!("the header {name} was read")
        }
    }

    let catalog = StageRegistry::builtin().naming_profiles();
    let engine = |allowed: bool| {
        let mut document = PolicySpec::preset("random").expect("a built-in preset");
        if allowed {
            document.bindings[0].profile_override = Override::Allowed;
        }
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        InProcess::new(spec.expect("the document validates"))
    };
    let (naming, locked) = (engine(true), engine(false));
    let header = http::HeaderName::from_static("x-profile");
    let stating = |value: &[u8]| {
        let mut headers = http::HeaderMap::new();
        let value = http::HeaderValue::from_bytes(value).expect("a header's value");
        headers.insert(&header, value);
        headers
    };
    let read = |headers: &http::HeaderMap| naming.named_profile(headers, &header).to_vec();
    assert_eq!(read(&stating(b"turns")), b"turns");
    assert_eq!(read(&stating(b"Turns \xfe.")), b"Turns \xfe.");
    let longest = vec![b'n'; MAX_NAMED_PROFILE];
    assert_eq!(read(&stating(&longest)), longest);
    let longer = vec![b'n'; MAX_NAMED_PROFILE + 1];
    assert_eq!(read(&stating(&longer)), [0xff]);
    assert!(read(&http::HeaderMap::new()).is_empty());
    assert!(naming.named_profile(&(), &header).is_empty());
    assert!(
        locked.named_profile(&Unread, &header).is_empty(),
        "not read"
    );
}

#[test]
fn a_request_needs_a_ring_where_a_decision_of_its_phases_places_by_one() {
    use crate::engine::view::Phase;

    let plain = || PolicySpec::preset("round_robin").expect("a built-in preset");
    let checked = |mut document: PolicySpec, number: u64| {
        document.generation = number;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let (single, pair) = ([Phase::Single], [Phase::Prefill, Phase::Decode]);
    let engine = InProcess::new(checked(plain(), 1));
    assert!(!engine.needs_ring(&single), "no ring picker");
    assert!(!engine.needs_ring(&pair), "no ring picker");

    // Pair requests take the plain binding ahead of the ring picker.
    let ringed = || {
        let pair = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = pair.expect("the pair presets");
        let mut rest = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
        document.profiles.append(&mut rest.profiles);
        document.bindings.append(&mut rest.bindings);
        document
    };
    let applied = engine.apply(checked(ringed(), 2));
    applied.expect("a number above the standing one");
    assert!(engine.needs_ring(&single), "the single phase's picker");
    assert!(!engine.needs_ring(&pair), "another phase's ring");
    assert!(engine.needs_ring(&[Phase::Prefill, Phase::Single]));
    assert!(!engine.needs_ring(&[]), "no phase");

    let applied = engine.apply(checked(plain(), 3));
    applied.expect("a number above the standing one");
    assert!(!engine.needs_ring(&single), "no ring picker again");
    let refused = engine.apply(checked(ringed(), 3));
    assert!(refused.is_err(), "a number not above the standing one");
    assert!(!engine.needs_ring(&single), "what stood");
    let made = InProcess::new(checked(ringed(), 1));
    assert!(made.needs_ring(&single), "made under the word");
    assert!(!made.needs_ring(&pair), "another phase's ring");
}

#[test]
fn a_word_of_a_lease_of_a_replaced_document_is_told_to_nobody() {
    let (first, heard) = hearing_spec_at(1);
    let engine = InProcess::new(first);
    let members = PublishedList::new(pool(4));
    let asks = Asks::of(request(), Some(&members));
    let now = Instant::now();
    let mut held =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    assert!(held.take(0).is_some(), "the first target");
    let issued: Vec<&str> = heard.lock().iter().map(|word| word.0).collect();
    assert_eq!(issued, ["issued"]);

    let (next, later) = hearing_spec_at(2);
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    held.dispatched(now);
    drop(held);
    assert_eq!(heard.lock().len(), 1, "its own stages hear no more");
    assert!(later.lock().is_empty(), "the stages in force hear none");
}

struct AppliesInside<'a> {
    asks: Asks<'a>,
    engine: &'a InProcess,
    next: Cell<Option<AppliedSpec>>,
}

impl RequestMaker for AppliesInside<'_> {
    fn model(&self) -> &str {
        self.asks.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        if let Some(next) = self.next.take() {
            let applied = self.engine.apply(next);
            applied.expect("a number above the standing one");
        }
        self.asks.make(spec)
    }
}

impl LendsLists for AppliesInside<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.workers()
    }
}

#[test]
fn a_document_put_in_force_inside_a_decision_decides_the_next_one() {
    let (first, heard) = hearing_spec_at(1);
    let (next, later) = hearing_spec_at(2);
    let engine = InProcess::new(first);
    let members = PublishedList::new(pool(4));
    let maker = AppliesInside {
        asks: Asks::of(request(), Some(&members)),
        engine: &engine,
        next: Cell::new(Some(next)),
    };
    let answer = engine.decide_under(GatewayId::LOCAL, &maker, Instant::now());
    let (began, _) = answer.expect("an answer").whole().expect("no place");
    let lease = began.lease.expect("a lease").lease;
    let stated = (began.decision.trace().generation, lease.generation);
    assert_eq!(stated, (1, 1), "the document the decision began under");
    assert_eq!(heard.lock().len(), 1, "its stage heard the issue");
    assert!(later.lock().is_empty(), "the new document's heard none");

    assert_eq!(engine.spec().generation(), 2);
    let after = decided(&engine, &maker.asks).decision;
    assert_eq!(after.trace().generation, 2, "the next decision");
}

#[test]
fn a_decision_is_kept_by_the_document_it_began_under() {
    let keeping_each = |number: u64| {
        let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
        document.generation = number;
        document.explain.sample = 1;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let engine = InProcess::new(keeping_each(1));
    let first = engine.spec();
    let members = PublishedList::new(pool(4));
    let maker = AppliesInside {
        asks: Asks::of(request(), Some(&members)),
        engine: &engine,
        next: Cell::new(Some(keeping_each(2))),
    };
    let answer = engine.decide_under(GatewayId::LOCAL, &maker, Instant::now());
    let (began, _) = answer.expect("an answer").whole().expect("no place");
    assert_eq!(engine.spec().generation(), 2, "the next is in force");
    let kept = first.0.kept_sample(b"request");
    let record = kept.expect("kept by the document the decision began under");
    assert_eq!(record.decision, began.decision);
    assert_eq!(record.decision.trace().generation, 1);
    assert_eq!(engine.explained(b"request"), None, "the ring in force");
}

#[test]
fn a_prompt_goes_back_to_its_worker_under_the_next_document() {
    let engine = InProcess::new(keyed_cache_aware(1));
    let members = PublishedList::new(pool(8));
    let sent = |tokens: &[u32], seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let prompt = |start: u32| (start..start + 1_024).collect::<Vec<u32>>();
    let prompts: Vec<Vec<u32>> = (1..=16).map(|at| prompt(at * 100_000)).collect();
    let seeded = (0_u64..).zip(&prompts);
    let picks: Vec<u32> = seeded.map(|(seed, tokens)| sent(tokens, seed)).collect();
    assert!(picks.iter().any(|&position| position != picks[0]));

    let mut next = PolicySpec::preset("cache_aware").expect("a built-in preset");
    next.generation = 2;
    let profile = next.profiles.get_mut("cache_aware");
    profile.expect("the preset's profile").filter.reverse();
    let next = AppliedSpec::validate(&keyed_by_block(next)).expect("the document validates");
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    for seed in 100..104 {
        for (tokens, &position) in prompts.iter().zip(&picks) {
            assert_eq!(sent(tokens, seed), position, "seed {seed}");
        }
    }
}

fn hearing_over(
    stages: &StageRegistry,
    number: u64,
    edit: impl FnOnce(&mut PolicySpec),
) -> AppliedSpec {
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "hears".into();
    edit(&mut document);
    let spec = AppliedSpec::validate_in(&document, stages, &[]);
    spec.expect("the stages hold the picker")
}

fn words(built: &Mutex<Vec<Heard>>, at: usize) -> Vec<&'static str> {
    let heard = Arc::clone(&built.lock()[at]);
    let words = heard.lock().iter().map(|word| word.0).collect();
    words
}

#[test]
fn a_later_document_keeps_the_stages_of_a_profile_whose_text_did_not_change() {
    let (stages, built) = hearing_stages();
    let engine = InProcess::new(hearing_over(&stages, 1, |_| {}));
    engine.set_registry(handed(&registry(2)));
    let mut follow = None;
    engine.follow_registry(&mut follow);
    let joins = ["joined", "joined", "standing", "standing"];
    assert_eq!(words(&built, 0), joins, "the first read of the registry");

    let applied = engine.apply(hearing_over(&stages, 2, |_| {}));
    applied.expect("a number above the standing one");
    assert_eq!(words(&built, 0), joins, "the call tells a kept stage none");
    engine.follow_registry(&mut follow);
    let told = words(&built, 0);
    assert_eq!(told[4..], ["standing", "standing"], "and no join again");
    assert!(words(&built, 1).is_empty(), "the one built for the call");

    let members = PublishedList::new(pool(2));
    let after = decided(&engine, &Asks::of(request(), Some(&members))).decision;
    assert_eq!(after.trace().generation, 2, "under the later document");
    assert_eq!(
        words(&built, 0).last(),
        Some(&"issued"),
        "the kept one hears"
    );
    assert!(words(&built, 1).is_empty());
}

#[test]
fn a_stage_built_new_is_told_the_workers_that_stand_beside_a_stage_kept() {
    let (stages, built) = hearing_stages();
    let engine = InProcess::new(hearing_over(&stages, 1, second_profile));
    engine.set_registry(handed(&registry(2)));
    assert!(words(&built, 0).is_empty() && words(&built, 1).is_empty());

    let applied = engine.apply(hearing_over(&stages, 2, second_anew));
    applied.expect("a number above the standing one");
    assert!(words(&built, 0).is_empty(), "the profile kept: told none");
    let joins = ["joined", "joined", "standing", "standing"];
    assert_eq!(words(&built, 3), joins, "the profile built new");
    assert!(
        words(&built, 1).is_empty(),
        "the one it replaces hears none"
    );
    assert!(words(&built, 2).is_empty(), "the one let go for the kept");
}

fn second_profile(document: &mut PolicySpec) {
    let profile = document.profiles["random"].clone();
    document.profiles.insert("second".into(), profile);
    let elsewhere = BindingSpec {
        matcher: Match {
            model: "elsewhere".into(),
            ..Match::default()
        },
        profile: Some("second".into()),
        ..BindingSpec::default()
    };
    document.bindings.insert(0, elsewhere);
}

fn second_anew(document: &mut PolicySpec) {
    second_profile(document);
    let second = document.profiles.get_mut("second");
    second.expect("the profile added").filter.reverse();
}

#[test]
fn an_older_requests_words_reach_the_stages_that_stood_under_its_document() {
    let (stages, built) = hearing_stages();
    let engine = InProcess::new(hearing_over(&stages, 1, second_profile));
    let members = PublishedList::new(pool(4));
    let asks = Asks::of(request(), Some(&members));
    let now = Instant::now();
    let held = || {
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut held = decided.expect("a decision");
        assert!(held.take(0).is_some(), "the first target");
        held
    };
    let mut first = held();
    let applied = engine.apply(hearing_over(&stages, 2, second_anew));
    applied.expect("a number above the standing one");
    let mut second = held();
    let applied = engine.apply(hearing_over(&stages, 3, second_anew));
    applied.expect("a number above the standing one");

    first.dispatched(now);
    second.dispatched(now);
    let kept_from_the_first = ["issued", "issued", "dispatched", "dispatched"];
    assert_eq!(words(&built, 0), kept_from_the_first);
    assert_eq!(words(&built, 1), ["issued"], "replaced: it hears no more");
    assert_eq!(
        words(&built, 3),
        ["issued", "dispatched"],
        "its own request"
    );
    for let_go in [2, 4, 5] {
        assert!(words(&built, let_go).is_empty(), "the picker at {let_go}");
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_stage_built_since_a_leases_generation_and_kept_later_did_not_stand_at_it() {
    let (stages, built) = hearing_stages();
    let engine = InProcess::new(hearing_over(&stages, 1, second_profile));
    for number in [2, 3] {
        let applied = engine.apply(hearing_over(&stages, number, second_anew));
        applied.expect("a number above the standing one");
    }
    for generation in [1, 2] {
        let lease = Lease {
            generation,
            ..Default::default()
        };
        let held = engine.spec();
        let stood = held.under(&engine).hearing(generation);
        let stood = stood.expect("a generation under the standing one");
        let side = Side::Single;
        stood.dispatched_stages(&lease, &Target::default(), side, 0);
    }
    assert_eq!(words(&built, 0), ["dispatched", "dispatched"]);
    assert_eq!(words(&built, 3), ["dispatched"], "born under the second");
    let held = engine.spec();
    let own = held.under(&engine).hearing(3);
    let own = own.expect("the standing generation");
    let lease = Lease {
        generation: 3,
        ..Default::default()
    };
    own.dispatched_stages(&lease, &Target::default(), Side::Single, 0);
    assert_eq!(words(&built, 0).len(), 3, "kept since the first");
    assert_eq!(words(&built, 3).len(), 2, "kept since the second");
    assert!(
        held.under(&engine).hearing(4).is_none(),
        "no stage booked it"
    );
    let applied = engine.apply(hearing_over(&stages, 4, second_profile));
    applied.expect("a number above the standing one");
    let held = engine.spec();
    let own = held.under(&engine).hearing(4);
    let own = own.expect("the standing generation");
    let lease = Lease {
        generation: 4,
        ..Default::default()
    };
    own.dispatched_stages(&lease, &Target::default(), Side::Single, 0);
    assert_eq!(words(&built, 0).len(), 4, "kept since the first");
    assert_eq!(words(&built, 7), ["dispatched"], "built under the fourth");
    assert_eq!(words(&built, 3).len(), 2, "replaced: it hears no more");
}

#[cfg(feature = "controller")]
#[test]
fn a_lease_of_the_last_generation_reaches_the_profile_its_document_built() {
    let (stages, built) = hearing_stages();
    let engine = InProcess::new(hearing_over(&stages, 1, |_| {}));
    let applied = engine.apply(hearing_over(&stages, u64::MAX, second_profile));
    applied.expect("a number above the standing one");
    let held = engine.spec();
    let side = Side::Single;
    let lease = |generation| Lease {
        generation,
        ..Default::default()
    };
    let own = held.under(&engine).hearing(u64::MAX);
    let own = own.expect("the standing generation");
    own.dispatched_stages(&lease(u64::MAX), &Target::default(), side, 0);
    assert_eq!(words(&built, 0), ["dispatched"]);
    assert_eq!(words(&built, 2), ["dispatched"], "built under the last");
    let older = held.under(&engine).hearing(1);
    let older = older.expect("a generation under the standing one");
    older.dispatched_stages(&lease(1), &Target::default(), side, 0);
    assert_eq!(words(&built, 0).len(), 2, "kept since the first");
    assert_eq!(words(&built, 2).len(), 1, "it did not stand by the first");
    assert!(words(&built, 1).is_empty(), "let go untold");
}

#[test]
fn a_document_holds_each_profile_once_whatever_generations_made_them() {
    const DOCUMENTS: u64 = 12;
    let (stages, built) = hearing_stages();
    let grown = |count: u64| {
        move |document: &mut PolicySpec| {
            for at in 2..=count {
                let name = format!("more-{at:02}");
                let profile = document.profiles["random"].clone();
                document.profiles.insert(name.clone(), profile);
                let elsewhere = BindingSpec {
                    matcher: Match {
                        model: name.clone(),
                        ..Match::default()
                    },
                    profile: Some(ProfileNames::One(name)),
                    ..BindingSpec::default()
                };
                document.bindings.insert(0, elsewhere);
            }
        }
    };
    let engine = InProcess::new(hearing_over(&stages, 1, grown(1)));
    for number in 2..=DOCUMENTS {
        let applied = engine.apply(hearing_over(&stages, number, grown(number)));
        applied.expect("a number above the standing one");
    }
    let dispatches = || -> Vec<usize> {
        let heard = |picker: &Heard| {
            let words = picker.lock();
            words.iter().filter(|word| word.0 == "dispatched").count()
        };
        built.lock().iter().map(heard).collect()
    };
    let held = engine.spec();
    let document = &held.0;
    let side = Side::Single;
    let mut reached_before: Vec<usize> = Vec::new();
    let mut built_before = 0;
    let above = [DOCUMENTS, DOCUMENTS + 5, u64::MAX];
    for (holds, generation) in (1_usize..).zip((1..DOCUMENTS).chain(above)) {
        let lease = Lease {
            generation,
            ..Default::default()
        };
        let before = dispatches();
        let hears = document.stood_at(generation);
        hears.dispatched_stages(&lease, &Target::default(), side, 0);
        let after = dispatches();
        let places = 0..after.len();
        let reached: Vec<usize> = places.filter(|&at| after[at] != before[at]).collect();
        for &at in &reached {
            assert_eq!(after[at], before[at] + 1, "a lease of {generation}");
        }
        if generation < DOCUMENTS {
            let own = built_before..built_before + holds;
            let joined = |at: &&usize| !reached_before.contains(at);
            let joined: Vec<usize> = reached.iter().filter(joined).copied().collect();
            assert_eq!(reached.len(), reached_before.len() + 1, "{generation}");
            assert_eq!(joined.len(), 1, "a lease of {generation}: {reached:?}");
            assert!(own.contains(&joined[0]), "a lease of {generation}");
            built_before += holds;
        } else {
            assert_eq!(reached, reached_before, "a lease of {generation}");
        }
        reached_before = reached;
    }
    let profiles = document.spec.engine().profiles();
    assert_eq!(profiles.len() as u64, DOCUMENTS);
    assert_eq!(reached_before.len() + 1, profiles.len(), "the eleven kept");
    for profile in profiles {
        let holders = Arc::strong_count(profile);
        assert_eq!(holders, 1, "{} is held {holders} times", profile.name);
    }
}

#[derive(Debug)]
struct Sends(Heard);

impl Lifecycle for Sends {
    fn hears(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Dispatched)
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        let heard = ("dispatched", target.id, lease.target_index);
        self.0.lock().push(heard);
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        let heard = ("released", lease.booked, lease.target_index);
        self.0.lock().push(heard);
    }
}

impl Scorer for Sends {
    fn name(&self) -> &'static str {
        "sends"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

#[test]
fn an_older_leases_word_is_told_to_the_stages_that_stood_and_name_it() {
    let (mut stages, built) = hearing_stages();
    let scored = Arc::new(Mutex::new(Vec::new()));
    let lists = Arc::clone(&scored);
    let added = stages.scorer("sends", move || {
        let heard = Heard::default();
        lists.lock().push(Arc::clone(&heard));
        Box::new(Sends(heard))
    });
    added.expect("a free name");
    scored.lock().clear();
    let scoring = |document: &mut PolicySpec| {
        second_profile(document);
        let second = document.profiles.get_mut("second");
        second
            .expect("the profile added")
            .score
            .push("sends".into());
    };
    let grown = |document: &mut PolicySpec| {
        scoring(document);
        let third = document.profiles["second"].clone();
        document.profiles.insert("third".into(), third);
        let mut bound = document.bindings[0].clone();
        "a third model".clone_into(&mut bound.matcher.model);
        bound.profile = Some("third".into());
        document.bindings.insert(0, bound);
    };
    let engine = InProcess::new(hearing_over(&stages, 1, scoring));
    let applied = engine.apply(hearing_over(&stages, 2, grown));
    applied.expect("a number above the standing one");

    let held = engine.spec();
    let stood = held.0.stood_at(1);
    let lease = Lease {
        generation: 1,
        ..Lease::default()
    };
    stood.dispatched_stages(&lease, &Target::default(), Side::Single, 0);
    stood.released(&lease, ReleaseReason::ClientGone);
    for kept in [0, 1] {
        assert_eq!(words(&built, kept), ["dispatched", "released"]);
    }
    assert_eq!(words(&scored, 0), ["dispatched"], "it names no release");
    for untold in [2, 3, 4] {
        assert!(words(&built, untold).is_empty(), "the picker at {untold}");
    }
    for untold in [1, 2] {
        assert!(words(&scored, untold).is_empty(), "the scorer at {untold}");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    First,
    Second,
    Reports,
    Also(EventKind),
}

#[derive(Debug)]
struct Switched {
    heard: Heard,
    says: Arc<Mutex<Says>>,
    second: bool,
}

impl Lifecycle for Switched {
    fn hears(&self) -> EventSet {
        let says = *self.says.lock();
        let crossed = says == Says::Second;
        let kind = if self.second == crossed {
            EventKind::Released
        } else {
            EventKind::Dispatched
        };
        let named = EventSet::NONE.with(kind);
        if let Says::Also(also) = says {
            named.with(also)
        } else {
            named
        }
    }

    fn keeps_loads(&self) -> bool {
        !self.second && *self.says.lock() == Says::Reports
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        let heard = ("dispatched", target.id, lease.target_index);
        self.heard.lock().push(heard);
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        let heard = ("released", lease.booked, lease.target_index);
        self.heard.lock().push(heard);
    }
}

impl Scorer for Switched {
    fn name(&self) -> &'static str {
        "switched"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

#[test]
fn a_later_document_keeps_a_profile_its_build_listed_as_the_standing_one() {
    let kinds = EventKind::ALL.iter().copied();
    let kinds = kinds.filter(|&kind| EventSet::LEASE.contains(kind));
    let answers = [Says::First, Says::Second, Says::Reports];
    let answers: Vec<Says> = answers.into_iter().chain(kinds.map(Says::Also)).collect();
    let picks = ["hears", "random"].into_iter();
    let passes = picks.flat_map(|pick| answers.iter().map(move |&later| (pick, later)));
    for (pick, later) in passes {
        let (mut stages, picked) = hearing_stages();
        let scored = Arc::new(Mutex::new(Vec::new()));
        let says = Arc::new(Mutex::new(Says::First));
        let (lists, switch) = (Arc::clone(&scored), Arc::clone(&says));
        let added = stages.scorer("switched", move || {
            let heard = Heard::default();
            let mut lists = lists.lock();
            let second = lists.len() % 2 == 1;
            lists.push(Arc::clone(&heard));
            let says = Arc::clone(&switch);
            Box::new(Switched {
                heard,
                says,
                second,
            })
        });
        added.expect("a free name");
        scored.lock().clear();
        let scoring = |document: &mut PolicySpec| {
            let profile = document.profiles.get_mut("random");
            let profile = profile.expect("the preset's profile");
            profile.pick = pick.into();
            profile.score.extend(["switched".into(), "switched".into()]);
        };
        let engine = InProcess::new(hearing_over(&stages, 1, scoring));
        let stood = engine.spec();
        *says.lock() = later;
        let next = hearing_over(&stages, 2, scoring);
        *says.lock() = Says::First;
        engine.apply(next).expect("a number above the standing one");
        let in_force = engine.spec();
        let profile = |of: &SpecHandle| Arc::clone(&of.0.spec.engine().profiles()[0]);
        let kept = Arc::ptr_eq(&profile(&in_force), &profile(&stood));
        assert_eq!(kept, later == Says::First, "{pick}, {later:?}");

        let members = PublishedList::new(pool(2));
        let asks = Asks::of(request(), Some(&members));
        let now = Instant::now();
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut held = decided.expect("a decision");
        assert!(held.take(0).is_some(), "the first target");
        held.dispatched(now);
        let named: &[usize] = match later {
            Says::First => &[1],
            Says::Second => &[2],
            Says::Also(EventKind::Dispatched) => &[2, 3],
            Says::Reports | Says::Also(_) => &[3],
        };
        for at in 0..4 {
            let told: &[&str] = if named.contains(&at) {
                &["dispatched"]
            } else {
                &[]
            };
            assert_eq!(
                words(&scored, at),
                told,
                "{pick}, {later:?}: the scorer at {at}"
            );
        }
        if pick == "hears" {
            let in_force = usize::from(!kept);
            assert_eq!(picked.lock().len(), 2, "{later:?}: a picker a document");
            let heard = words(&picked, in_force);
            assert_eq!(heard, ["issued", "dispatched"], "{later:?}: in force");
            let other = words(&picked, 1 - in_force);
            assert!(other.is_empty(), "{later:?}: the other document's");
        } else {
            assert!(picked.lock().is_empty(), "{later:?}: no `hears` is built");
        }
    }
}

#[test]
fn an_older_requests_send_is_counted_once_by_the_count_in_force() {
    for later in [
        stock_delayed("least_load", 2),
        stock_anew("least_load", 2),
        stock("least_load", 2),
    ] {
        let engine = InProcess::new(stock("least_load", 1));
        let members = PublishedList::new(pool(2));
        let asks = Asks::of(request(), Some(&members));
        let now = Instant::now();
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut first = decided.expect("a decision");
        let sent_to = first.take(0).expect("the first target");
        engine
            .apply(later)
            .expect("a number above the standing one");
        assert_eq!(sends_to(&engine, &sent_to), 0, "not said yet");
        first.dispatched(now);
        assert_eq!(sends_to(&engine, &sent_to), 1, "once");
    }
}

#[test]
fn a_later_document_that_changes_its_index_alone_keeps_its_stages() {
    let engine = InProcess::new(stock("cache_aware", 1));
    let members = PublishedList::new(pool(4));
    let tokens: Vec<u32> = (0..1_024).collect();
    let sent = |seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens[..]), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
        assert!(decision.pick().is_some(), "a pick");
    };
    sent(1);
    let stood = engine.standing_spec();
    let whole = engine.affinity().bound_of(MODEL);
    assert!(whole.is_some_and(|bound| bound > 1), "the default bound");

    let mut next = PolicySpec::preset("cache_aware").expect("a built-in preset");
    next.generation = 2;
    // One block's worth: the record is held to one placement.
    next.index.entry(MODEL.into()).or_default().max_size = u64::from(stood.block_size());
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");
    let (new, old) = (engine.standing_spec().engine(), stood.engine());
    assert!(Arc::ptr_eq(&new.profiles()[0], &old.profiles()[0]), "kept");
    assert_eq!(engine.affinity().bound_of(MODEL), whole, "no list read yet");
    sent(2);
    assert_eq!(engine.affinity().bound_of(MODEL), Some(1), "the new bound");
}

thread_local! {
    static AHEAD: Cell<Option<AsksAtItsEnd>> = const { Cell::new(None) };
    static BEHIND: Cell<Option<AsksAtItsEnd>> = const { Cell::new(None) };
}

struct AsksAtItsEnd(&'static InProcess, Arc<Mutex<Vec<Option<u64>>>>);

impl Drop for AsksAtItsEnd {
    fn drop(&mut self) {
        let asked = || self.0.with_spec(AppliedSpec::generation);
        let answered = catch_unwind(AssertUnwindSafe(asked));
        self.1.lock().push(answered.ok());
    }
}

#[test]
fn an_entry_behind_a_new_document_reads_it_and_lets_the_replaced_one_go() {
    let engine = InProcess::new(stock("random", 1));
    let first = engine.spec();
    let held = || Arc::strong_count(&first.0);
    assert_eq!(held(), 2, "the handle and the engine's cell");
    assert_eq!(engine.in_force().spec.generation(), 1);
    assert_eq!(held(), 3, "and this thread, from its first entry on");
    let again = engine.in_force();
    assert_eq!(held(), 3, "a later entry takes none");
    drop(again);

    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    assert_eq!(held(), 2, "the handle, and the thread that read it last");
    assert_eq!(engine.in_force().spec.generation(), 2, "the next entry");
    assert_eq!(held(), 1, "the handle alone");
}

#[test]
fn an_entry_inside_another_counts_on_the_threads_reference() {
    let engine = InProcess::new(stock("random", 1));
    let handle = engine.spec();
    let outer = engine.in_force();
    let counted = Arc::strong_count(&handle.0);
    let inner = engine.in_force();
    assert!(Rc::ptr_eq(&outer.0, &inner.0), "the thread's one reference");
    assert_eq!(engine.with_spec(AppliedSpec::generation), 1);
    assert_eq!(
        Arc::strong_count(&handle.0),
        counted,
        "none of the document"
    );
}

#[test]
fn a_thread_that_asks_two_engines_by_turns_reads_each_ones_own_document() {
    let one = InProcess::new(stock("random", 7));
    let two = InProcess::new(stock("least_load", 9));
    for _ in 0..3 {
        let first = one.in_force();
        assert_eq!(first.spec.generation(), 7);
        assert_eq!(two.in_force().spec.generation(), 9);
        let back = one.in_force();
        assert!(!Rc::ptr_eq(&first.0, &back.0), "the cell is read again");
        assert_eq!(back.applied, first.applied, "the one document");
    }
}

#[test]
fn a_panic_through_an_entry_leaves_the_thread_its_reference() {
    let engine = InProcess::new(stock("random", 1));
    let before = engine.in_force();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _held = engine.in_force();
        panic!("a decision's panic");
    }));
    assert!(unwound.is_err());
    let after = engine.in_force();
    assert!(Rc::ptr_eq(&before.0, &after.0));
    let counts = Rc::strong_count(&after.0);
    assert_eq!(counts, 3, "the thread's and the two held here");
}

#[derive(Debug)]
struct PanicsAtItsDrop(Arc<AtomicBool>);

impl Lifecycle for PanicsAtItsDrop {}

impl Picker for PanicsAtItsDrop {
    fn name(&self) -> &'static str {
        "panics-at-its-drop"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

impl Drop for PanicsAtItsDrop {
    fn drop(&mut self) {
        assert!(!self.0.load(Ordering::Relaxed), "a stage's drop");
    }
}

#[test]
fn a_stages_drop_that_panics_at_an_entry_unwinds_out_of_it() {
    let armed = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&armed);
    let make = move || -> Box<dyn Picker> { Box::new(PanicsAtItsDrop(Arc::clone(&flag))) };
    let mut stages = StageRegistry::builtin();
    stages
        .picker("panics-at-its-drop", make)
        .expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "panics-at-its-drop".into();
    let first = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(first.expect("the stages hold the picker"));
    assert_eq!(
        engine.in_force().spec.generation(),
        1,
        "the thread keeps it"
    );

    let applied = engine.apply(stock("random", 2));
    applied.expect("a number above the standing one");
    armed.store(true, Ordering::Relaxed);
    let unwound = catch_unwind(AssertUnwindSafe(|| engine.in_force().spec.generation()));
    armed.store(false, Ordering::Relaxed);
    assert!(unwound.is_err(), "the drop's panic leaves the entry");
    assert_eq!(
        engine.in_force().spec.generation(),
        2,
        "the cell, read again"
    );
}

#[test]
fn a_thread_lets_the_document_it_read_last_go_at_its_end() {
    let engine = InProcess::new(stock("random", 1));
    let handle = engine.spec();
    let held = || Arc::strong_count(&handle.0);
    assert_eq!(held(), 2, "the handle and the engine's cell");
    let while_it_ran = thread::scope(|scope| {
        let read = scope.spawn(|| {
            assert_eq!(engine.in_force().spec.generation(), 1);
            held()
        });
        // The join returns behind the end of the thread's own storage.
        read.join().expect("the thread's read")
    });
    assert_eq!(while_it_ran, 3, "the thread kept one");
    assert_eq!(held(), 2, "and let it go at its end");
}

#[test]
fn an_entry_between_an_applys_two_stores_reads_a_document_the_engine_held() {
    let engine = InProcess::new(stock("random", 1));
    let standing = engine.in_force().applied;
    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    // The engine as it stands between the two stores: the new document in
    // its cell, under the standing number.
    let next = engine.applied.swap(standing, Ordering::Release);
    assert_eq!(engine.in_force().spec.generation(), 1, "the one it kept");
    let fresh = thread::scope(|scope| {
        let read = scope.spawn(|| engine.in_force().spec.generation());
        read.join().expect("the thread's read")
    });
    assert_eq!(fresh, 2, "a thread that kept none reads the cell");

    engine.applied.store(next, Ordering::Release);
    assert_eq!(engine.in_force().spec.generation(), 2, "the number stands");
}

#[cfg(feature = "follower")]
#[test]
fn a_hello_between_an_applys_store_and_its_digest_waits_for_the_digest() {
    let engine = InProcess::new(stock("random", 1));
    let digest = engine.digest_in_force();
    let held = Arc::new(Mutex::new(None));
    let (seen, read) = (Arc::clone(&held), Arc::clone(&digest));
    behind_the_store(move || *seen.lock() = Some(read.0.try_lock().is_none()));
    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    assert_eq!(
        *held.lock(),
        Some(true),
        "the digest is held behind the store"
    );
    assert_eq!(digest.get(), engine.in_force().spec.digest());
}

#[test]
fn an_entry_made_while_a_threads_storage_is_torn_down_reads_the_cell() {
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(stock("random", 4))));
    let answers = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&answers);
    let asking = thread::spawn(move || {
        AHEAD.set(Some(AsksAtItsEnd(engine, Arc::clone(&told))));
        assert_eq!(engine.in_force().spec.generation(), 4);
        BEHIND.set(Some(AsksAtItsEnd(engine, told)));
    });
    asking.join().expect("the thread ends");
    assert_eq!(*answers.lock(), [Some(4), Some(4)]);
}

#[test]
fn a_public_value_that_holds_a_document_is_send_and_sync() {
    fn sent<T: Send + Sync>() {}
    sent::<InProcess>();
    sent::<SpecHandle>();
    sent::<Placement<'static>>();
    sent::<PlacementSide>();
    sent::<DecisionGuard<&'static InProcess>>();
}

thread_local! {
    /// What a case runs behind an apply's store of its document, once: a thread that kept no
    /// document reads the new one of the engine's cell there, while the call still runs.
    static BEHIND_THE_STORE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Called by `InProcess::apply` under the test gate, behind the store of its document; a hook kept
/// in every build would cost each apply a load and a branch.
pub(super) fn run_behind_the_store() {
    if let Some(step) = BEHIND_THE_STORE.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn behind_the_store(step: impl FnOnce() + 'static) {
    BEHIND_THE_STORE.with(|behind| *behind.borrow_mut() = Some(Box::new(step)));
}
