//! The cases of a new document put in force on a running engine
//! ([`InProcess::apply`]): each asks the engine's own entries, over a
//! list of worker objects and the worker crate's registry, and none polls
//! the engine's task.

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

mod start_warning;

impl InProcess {
    /// The engine with the document in force, for a case that asks a
    /// function of a decision by itself. The document it shows is never
    /// freed.
    pub(crate) fn loaded(&self) -> Loaded<'_, 'static> {
        self.under(Box::leak(Box::new(self.document.load_full())))
    }

    /// The document in force, for a case that reads it past one statement.
    /// It is never freed.
    pub(crate) fn standing_spec(&self) -> &'static AppliedSpec {
        &self.loaded().document.spec
    }

    /// The engine as it holds its document where the process had no number
    /// left for a name when it took it: no profile a request may name bears
    /// one. The process numbers 65,535 names, and every case shares them,
    /// so no case spends them. No spec could spend them either: each such
    /// profile holds a document of its own. The numbers are taken from the
    /// engine's own document instead. The caller holds the engine alone,
    /// and so the engine holds its document alone.
    pub(crate) fn with_no_number(self) -> Self {
        let mut document = self.document.into_inner();
        let held = Arc::get_mut(&mut document);
        let held = held.expect("an engine no thread shares holds its document alone");
        for named in &mut held.named {
            named.number = None;
        }
        Self {
            document: ArcSwap::new(document),
            ..self
        }
    }

    /// [`Loaded::decide_without_lease`] under the document in force, for a
    /// case of an engine by itself: no world hands it a document.
    pub(crate) fn decide_without_lease(
        &self,
        maker: &impl LendsLists,
        now: Instant,
    ) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
        let document = self.in_force();
        self.under(&document).decide_without_lease(maker, now)
    }

    /// [`Loaded::decide_decode_without_lease`] under the document in
    /// force, for a case of an engine by itself. The case states no date
    /// of the pair's lease.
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

    /// [`Loaded::decide_encode_without_lease`] under the document in
    /// force, for a case of an engine by itself: lent no room for its
    /// pair's sides' shadows.
    pub(crate) fn decide_encode_without_lease(
        &self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        now: Instant,
    ) -> Result<Decision, DecisionRefused> {
        self.decide_encode_without_lease_beside(maker, items, placed, now, None)
    }

    /// [`Loaded::decide_encode_without_lease`] under the document in
    /// force, lent `sides` as its caller lends them.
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

    /// [`Loaded::count_shadow`] under the document in force, for a case of
    /// an engine by itself.
    pub(crate) fn count_shadow(&self, said: Option<Shadowed>) {
        let document = self.in_force();
        self.under(&document).count_shadow(said);
    }

    /// [`Loaded::decide_without_lease_beside`] under the document in force,
    /// for a case of an engine by itself.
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

    /// [`Loaded::count_sides`] under the document in force, for a case of
    /// an engine by itself.
    pub(crate) fn count_sides(&self, said: [Option<Shadowed>; 2], again: bool) {
        let document = self.in_force();
        self.under(&document).count_sides(said, again);
    }

    /// [`Loaded::decide_decode_without_lease_beside`] under the document in
    /// force, for a case of an engine by itself. The case states no date of
    /// the pair's lease.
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
    /// The tables of the shadow decisions counted so far, for a case that
    /// reads whether they were allocated or writes a count of its own.
    pub(in crate::engine::in_process) fn shadow_tables(&self) -> &OnceLock<Box<ShadowCounts>> {
        &self.shadow_tables
    }
}

/// A picker of a host's own build that picks among the workers it heard
/// join, and names nobody while it heard none.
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

/// The `random` preset under the generation `number`, with [`AmongJoined`]
/// in its pick's place.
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

/// A new document's stages hear the workers that stand before its first
/// decision: the call that puts it in force tells them on its caller's
/// thread, with no step of the engine's task between. The first document's
/// stage heard nobody, since no task ran, and names no worker. The
/// decision made right behind the call names one.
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

/// The call tells the new document's stages what the task's whole read of
/// the registry tells: each worker that stands as joined, then the ids
/// that stand. The document it replaces hears nothing of it.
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

/// The sends the document in force counts for the worker `to` names.
fn sends_to(engine: &InProcess, to: &Target) -> u32 {
    let row = Candidate {
        id: to.id,
        dp_rank: to.dp_rank,
        ..Candidate::default()
    };
    let credit = &engine.standing_spec().engine().sent_credits[0];
    credit.read(&RequestFacts::default(), &row).requests
}

/// The stock document `name` under the generation `number`, its profile's
/// filters in the other order: they keep the same rows, and the profile has
/// another text, so a running engine builds its stages new.
fn stock_anew(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut(name);
    profile.expect("the preset's profile").filter.reverse();
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The stock document `name` under the generation `number`, whose profile
/// writes a report delay on its count of sends: no count of a stock
/// document stands under those settings, so a running engine builds the
/// count new, and it takes a copy.
fn stock_delayed(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    let profile = document.profiles.get_mut(name);
    profile.expect("the preset's profile").sent_report_delay_ms = Some(60_000);
    AppliedSpec::validate(&document).expect("the document validates")
}

/// A profile's count of sends taken over at the call stands behind the
/// joins the call tells: a join told of a worker that stands drops nothing
/// the standing document counted for it. The later document's profile
/// writes a report delay, so its count is built new and takes a copy of
/// the standing one's sends.
/// It stands behind the whole read of the registry the call owes the
/// engine's task too: that read tells no worker the task holds as joined
/// again. The case makes the task's two steps itself, the first ahead of
/// the request as a program's task runs.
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

/// A count of sends takes over ahead of the list the call tells: the list
/// drops from it what the standing count holds under an id that stands no
/// more. A worker is removed from the registry between its decision and
/// its dispatch's word, and the dispatch enters its rank in the standing
/// count, as a dispatch told behind a leave does. A count built new does
/// not hold that rank once the call returns. A count kept hears no list at
/// the call: it lets the rank go at the task's next upkeep, where the whole
/// read the call owes tells every stage the ids that stand. A count under
/// the standing count's settings is kept, under a profile kept and under
/// one built anew.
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

/// The `cache_aware` preset under the generation `number`, with its tree
/// index. Where `credits`, its `prefix-affinity` writes the uncached
/// credit.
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

/// The tokens the document in force counts as sent to the worker `to`
/// names.
fn tokens_sent_to(engine: &InProcess, to: &Target) -> u64 {
    let row = Candidate {
        id: to.id,
        dp_rank: to.dp_rank,
        ..Candidate::default()
    };
    let credit = &engine.standing_spec().engine().sent_credits[0];
    credit.read(&RequestFacts::default(), &row).tokens
}

/// A later document that writes the uncached credit counts a send to a
/// holder at what is left to prefill, from the call on. The standing
/// document's one count counts every send whole, and its engine tells it
/// a dispatch in line. The later document's count credits a send's
/// remainder, so its engine asks what the pick's worker holds of the
/// prompt, by the decision's own statement. A prompt sent again to the
/// worker that holds all of it then counts the mean prefill of the
/// profile's `least-load`, where it counted the whole prompt. The host
/// lends its token tree, and each request names its entry there: the
/// tree's match names the holder, and the pick states the match.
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
    // The prompt's first send is a miss and its second names the holder:
    // both count whole under the standing document.
    let holder = send(0);
    assert_eq!(tokens_sent_to(&engine, &holder), u64::from(PROMPT));
    assert_eq!(send(1).id, holder.id, "the prompt goes back to its worker");
    assert_eq!(tokens_sent_to(&engine, &holder), 2 * u64::from(PROMPT));

    let applied = engine.apply(cache_aware_under(2, true));
    applied.expect("a number above the standing one");
    let stood = tokens_sent_to(&engine, &holder);
    assert_eq!(send(2).id, holder.id, "the prompt goes back to its worker");
    assert_eq!(
        tokens_sent_to(&engine, &holder) - stood,
        u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
        "the holder of the whole prompt is sent the mean prefill"
    );
}

/// Under `spill.uncached_credit: true` with no admission load limit
/// (`Tells::Holding`), completing a full cache hit must subtract only the
/// uncached remainder its dispatch credited (`DEFAULT_MEAN_PREFILL_TOKENS`),
/// leaving a concurrent miss's full prompt tokens intact.
#[test]
fn uncached_credit_without_admission_subtracts_only_uncached_tokens_on_completion() {
    use crate::{
        engine::view::LoadRow,
        tracking::{
            dispatch_credit::ReportedSends,
            lease::{Outcome, TransportClass},
        },
    };

    const PROMPT: u32 = 4_096;
    let applied = cache_aware_under(1, true);
    assert!(
        applied.engine().ends_by_holding(),
        "Tells::Holding must recover held tokens on completion"
    );
    let (engine, _tree) = lending(applied);
    engine.set_registry(handed(&registry(1)));
    let members = PublishedList::new(pool(1));
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let dispatch = |seed: u64| {
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.prompt_tokens = PROMPT;
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(asked, Some(&members))
        };
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
        let target = guard.take(0).expect("the first target");
        guard.dispatched(now);
        (guard, target, now)
    };

    // First send is a 4,096-token miss; second is a full cache hit that credits
    // only DEFAULT_MEAN_PREFILL_TOKENS (1,024).
    let (miss_guard, holder, _) = dispatch(0);
    let (mut hit_guard, hit_target, hit_now) = dispatch(1);
    assert_eq!(hit_target.id, holder.id);

    // Complete the hit: it must subtract only its 1,024 uncached tokens, leaving
    // the concurrent miss's 4,096 tokens intact (subtracting 4,096 would leave 1,024).
    hit_guard.completed(&Outcome::reported(200, TransportClass::Ok), hit_now);
    drop(hit_guard);

    let credit = &engine.standing_spec().engine().sent_credits[0];
    let row = Candidate {
        id: holder.id,
        dp_rank: holder.dp_rank,
        load: Some(LoadRow::default()),
        ..Candidate::default()
    };
    let pass = credit.pass(&RequestFacts::default());
    let (remaining_tokens, remaining_reqs) =
        pass.rows().outstanding(&row, DEFAULT_MEAN_PREFILL_TOKENS);
    assert_eq!(remaining_reqs, 1, "the miss remains in flight");
    assert_eq!(
        remaining_tokens,
        u64::from(PROMPT),
        "completing the cache hit under Tells::Holding must subtract only its uncached remainder"
    );
    drop(miss_guard);
}

/// The stock document `least_load` under the generation `number`, with a
/// second profile `late` of the same stages bound to a model no case asks
/// for. `limits` are the milliseconds a send counts for under the stock
/// profile and under `late`: two limits, so each profile reads a count of
/// its own.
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

/// The sends the document in force counts for the worker `to` names under
/// the time limit `limit_ms`, as a decision at `now_micros` reads them.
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

/// A count of sends built new at the call holds the sends its own time
/// limit still counts, whichever standing count let them go. The first
/// document's two profiles count a send for one millisecond and for nine.
/// Two milliseconds behind a send, the count under one has let it go and
/// the count under nine holds it. The second document writes nine for the
/// one and a longer limit for the nine: the send is inside both, and both
/// of its counts hold it.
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

/// A document whose number is not above the standing one is refused, and
/// the standing document decides on.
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

/// A handle keeps showing the document it was asked under, and a copy of
/// it does: the engine decides under the next one meanwhile.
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

/// The `random` preset under the generation `number`, pairing by
/// `pairing` and keeping every `sample`th decision.
fn worded(number: u64, pairing: Pairing, sample: u32) -> AppliedSpec {
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = number;
    document.plans.pd_pair.pairing = pairing;
    document.explain.sample = sample;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The two words of the document in force that a host reads by one load:
/// the engine's doors answer the document it was made with, then each
/// document an apply puts in force, as that document's own handle says
/// them. A refused apply turns neither word.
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

/// The fourth word a host reads by that load: whether a binding of the
/// document in force lets a request name its profile
/// ([`InProcess::takes_profile_names`]). An engine says it as the document
/// it was made with says it, and it turns each way where a document is put
/// in force, which a spec a controller pushed is too. A refused apply
/// leaves the word.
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

/// The profile a request names is read by one call of the engine, by the
/// header its host names ([`InProcess::named_profile`]). Under a document
/// that lets a request name its profile the answer is the header's bytes,
/// whole: a value that is no text too. A value of the longest name a
/// frame carries is handed as it is, and a longer one as the one byte no
/// profile's name holds. A request that states no such header names
/// nothing, and neither does one that carries no header. Under a document
/// no binding of which says the word no header is read.
#[test]
fn a_requests_profile_is_read_by_the_header_its_host_names() {
    use crate::{
        document::spec::Override,
        engine::{in_process::MAX_NAMED_PROFILE, HeaderRead},
        stages::registry::StageRegistry,
    };

    /// A request whose headers must not be read.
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

/// Whether some decision of one of a request's phases places by a ring
/// under the document in force ([`InProcess::needs_ring`]). The whole
/// document's word is read first: under a document with no ring picker no
/// phase needs one. Here the pair uses round robin and the single binding
/// uses a ring. A request needs a ring if any of its phases does. The
/// word is the document's in force. An engine says it as the document it
/// was made with says it, and it turns each way where one is applied. A
/// refused apply leaves the word.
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

    // The word turns back where a document with no ring picker is put in
    // force, and a refused apply leaves it.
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

/// A word of a lease issued under a document that was replaced since is
/// told to nobody: the stages that issued it decide no more, and the
/// stages in force never heard of the lease.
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

/// A maker that puts a new document in force on its engine while it makes
/// its request, as a program's apply that lands inside a decision does.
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

/// A decision ends under the document it began under. A document put in
/// force while the decision makes its request changes nothing of it: the
/// trace and the lease name the first document, and that document's stage
/// hears the issue. The next decision runs under the new one.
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

/// A decision kept as a sample is kept by the document it began under. A
/// document put in force while the decision makes its request takes no
/// record of it. The record stands in the first document's ring, where a
/// handle of that document reads it. The engine reads the ring of the
/// document in force, and finds none there.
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

/// The record of sent prompts is the engine's and stands across a new
/// document: a prompt sent under one document goes back to its worker
/// under the next, at every seed. The next document's stages are built
/// new: what they read of a prompt's worker is the engine's record.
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

/// The `random` preset as `edit` leaves it. Ahead of `edit` it bears the
/// generation `number`, and its profile is picked by the `hears` of
/// `stages` ([`hearing_stages`]): an `edit` may turn either.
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

/// The words the picker a table built at the place `at` heard, in order.
fn words(built: &Mutex<Vec<Heard>>, at: usize) -> Vec<&'static str> {
    let heard = Arc::clone(&built.lock()[at]);
    let words = heard.lock().iter().map(|word| word.0).collect();
    words
}

/// A later document keeps the stages of a profile whose name and text did
/// not change: the picker that decided under the first document decides
/// and hears under the next. The call tells it no worker again, and the
/// whole read of the registry the call owes names it the ids that stand
/// and no join: it heard each worker as it came. The picker the later
/// document's validation built is let go untold.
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

/// A stage a later document builds new is told the workers that stand by
/// the call, beside a stage the document kept, which is told none. The
/// document changes the text of one of its two profiles.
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

/// [`hearing_over`]'s edit that adds the profile `second`, picked by
/// `hears` too and bound to a model no case asks for.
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

/// [`second_profile`] with the filters of `second` in the other order: the
/// profile has another text, and `random` the same.
fn second_anew(document: &mut PolicySpec) {
    second_profile(document);
    let second = document.profiles.get_mut("second");
    second.expect("the profile added").filter.reverse();
}

/// A word of a request whose lease an earlier document issued reaches the
/// stages that stood under that document where the document in force kept
/// them, and no stage built since: such a stage never heard the lease's
/// issue. A request of the first document is told to the profile kept
/// since then. A request of the second is told to the profile built under
/// the second too. The third document keeps both.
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
    // The pickers by the place the table built them at: `random` of the
    // first document, kept by both later ones, its `second`, replaced by
    // the second document's, and that one, kept by the third.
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

/// What a store reads for a lease on its file is the stages that stood
/// under the lease's generation ([`Loaded::hearing`]), and none built
/// since, though a later document kept that one too. The second document
/// builds the profile `second` anew and the third keeps both profiles. A
/// dispatch told for a lease of the first document reaches the stage kept
/// since then alone, and one for a lease of the second reaches both.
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
    // The pickers by the place the table built them at: `random` of the
    // first document, kept by both later ones, and the second document's
    // `second`, kept by the third.
    assert_eq!(words(&built, 0), ["dispatched", "dispatched"]);
    assert_eq!(words(&built, 3), ["dispatched"], "born under the second");
    // A lease of the document's own generation is heard by the document's
    // whole engine, and one of a generation above it by nobody.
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
    // A fourth document builds `second` anew. A lease of its generation
    // reaches the picker it built, which stood by no earlier generation:
    // the engine whole hears it, and not what the engine kept alone.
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

/// The last generation a document can bear is one as any other. On a host
/// with a file of leases, a lease of the document's own generation reaches
/// every profile of the document, the one it built under `u64::MAX` among
/// them. A lease of the first document reaches the profile kept since
/// then alone.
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
    // The pickers by the place the table built them at: `random` of the
    // first document, kept, the one let go for it, and the `second` the
    // last document built.
    assert_eq!(words(&built, 0), ["dispatched"]);
    assert_eq!(words(&built, 2), ["dispatched"], "built under the last");
    let older = held.under(&engine).hearing(1);
    let older = older.expect("a generation under the standing one");
    older.dispatched_stages(&lease(1), &Target::default(), side, 0);
    assert_eq!(words(&built, 0).len(), 2, "kept since the first");
    assert_eq!(words(&built, 2).len(), 1, "it did not stand by the first");
    assert!(words(&built, 1).is_empty(), "let go untold");
}

/// A document holds each of its profiles once, whatever the number of
/// generations they were made under, and nothing for an earlier
/// generation: a word of an older lease is told by the generations the
/// document's own profiles were made under ([`InForce::stood_at`]). Twelve
/// documents each add one profile and keep the ones that stand, as a
/// supplied spec may. Under the last, a dispatch of a lease of each
/// earlier generation reaches the pickers made by then and no other: the
/// ones the lease before reached, and one that its own generation's
/// document built. Asked the document's own generation, one above it or
/// the last a document can bear, `stood_at` answers the eleven the
/// document kept. Each profile's object is held by the document in force
/// alone.
#[test]
fn a_document_holds_each_profile_once_whatever_generations_made_them() {
    const DOCUMENTS: u64 = 12;
    let (stages, built) = hearing_stages();
    // `random` and a profile `more-<n>` for each generation from the
    // second to `count`, each bound to a model no case asks for.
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
    // The dispatches each picker the table built has heard so far, by the
    // place the table built it at.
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
    // The pickers the lease before reached, by their places, and the count
    // of pickers the documents before this lease's built: a document
    // builds one for each profile it holds.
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
            // The ones the lease before reached, and one more: a picker
            // that this generation's document built.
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

/// A scorer that keeps the words it hears and names the dispatch alone.
/// It implements a release too: an engine that told it one would show
/// here.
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

/// A word of an older lease that is told to the stages goes to the ones
/// that name it among those that stood under its generation
/// ([`InForce::stood_at`]). The profile `second` scores by a stage that
/// takes the dispatch alone, and picks by one that takes every word, as
/// the case's `random` does. The second document keeps both profiles and
/// adds a copy of `second`. A dispatch of a lease of the first document
/// reaches the three stages that stood. Its release reaches the two
/// pickers, and not the scorer, which does not name it. Neither word
/// reaches a stage of the profile made since.
#[test]
fn an_older_leases_word_is_told_to_the_stages_that_stood_and_name_it() {
    let (mut stages, built) = hearing_stages();
    // The scorers' lists, in the order the table built the scorers.
    let scored = Arc::new(Mutex::new(Vec::new()));
    let lists = Arc::clone(&scored);
    let added = stages.scorer("sends", move || {
        let heard = Heard::default();
        lists.lock().push(Arc::clone(&heard));
        Box::new(Sends(heard))
    });
    added.expect("a free name");
    // The registration built one scorer, to ask its name.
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
    // The pickers by the place the table built them at: the first
    // document's `random` and `second`, kept by the second, then the
    // second's own two, let go, and its `third`, made since. The scorers
    // likewise: of `second`, the one let go for it, and of `third`.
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

/// What the two [`Switched`] scorers of a profile say of themselves while
/// their case's switch stands so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    /// The first names the release and the second the dispatch, and
    /// neither keeps a report.
    First,
    /// The first names the dispatch and the second the release: each
    /// word's list holds one of the two, as under [`Self::First`], and
    /// the other one.
    Second,
    /// As [`Self::First`], and the first keeps reports.
    Reports,
    /// As [`Self::First`], and each names this word of a lease too: the
    /// word's list holds both, and every other list is as under
    /// [`Self::First`].
    Also(EventKind),
}

/// A scorer that answers of itself by a switch its case turns and by its
/// place in its profile, the first or the second. It implements the
/// dispatch and the release, and keeps each of the two it hears: an issue
/// or an end it names beside them is told to it and kept nowhere.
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

/// A later document keeps a profile only where its build listed the
/// profile's scorers and its picker as the standing engine's did: each
/// under the same words of a lease, and each among the stages that keep
/// reports or not. The profile scores by two scorers that answer by a
/// switch. The standing ones answered under [`Says::First`] at their
/// build, and by the apply the later document's two say the same of
/// themselves. Where they said so at their own build too, the profile is
/// kept. Where the two named each other's word there, each word's list
/// holds one scorer in both engines and another one: the profile is built
/// new. Where the first said it keeps reports there, the profile is built
/// new too. So it is where both named one word of a lease there, beside
/// their own or as their own: that word's list then holds both scorers,
/// and it alone differs. The case asks so of every word of a lease, as the
/// crate lists them.
///
/// Each answer is asked under two pickers. The picker `hears` names every
/// word of a lease: each word's list holds it beside the scorers that
/// name the word, so two lists that differ are both filled. The preset's
/// own `random` names none: a word that neither scorer names has an empty
/// list. Where the list is empty in both engines, the compare goes on
/// behind it. Where the later build filled it, the two differ. Each
/// pass is held to its picker: under `hears` each document's validation
/// built one, and the one in force heard the issue and the dispatch.
/// Under `random` no validation built a `hears`.
///
/// A dispatch under the later document then reaches the scorers that
/// named it at the build that made them, and no other. Where the two named
/// each other's word, a standing scorer kept would be told a dispatch it
/// never named.
#[test]
fn a_later_document_keeps_a_profile_its_build_listed_as_the_standing_one() {
    // Every word of a lease, read off the crate's own list of them: a word
    // added there is asked of the keep with no line changed here.
    let kinds = EventKind::ALL.iter().copied();
    let kinds = kinds.filter(|&kind| EventSet::LEASE.contains(kind));
    let answers = [Says::First, Says::Second, Says::Reports];
    let answers: Vec<Says> = answers.into_iter().chain(kinds.map(Says::Also)).collect();
    // Each answer under each of the two pickers.
    let picks = ["hears", "random"].into_iter();
    let passes = picks.flat_map(|pick| answers.iter().map(move |&later| (pick, later)));
    for (pick, later) in passes {
        let (mut stages, picked) = hearing_stages();
        // The scorers' lists, in the order the table built the scorers:
        // a document's first and its second, by turns.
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
        // The registration built one scorer, to ask its name.
        scored.lock().clear();
        let scoring = |document: &mut PolicySpec| {
            let profile = document.profiles.get_mut("random");
            let profile = profile.expect("the preset's profile");
            // The pass's picker in the place of the helper's `hears`:
            // neither keeps a report.
            profile.pick = pick.into();
            profile.score.extend(["switched".into(), "switched".into()]);
        };
        let engine = InProcess::new(hearing_over(&stages, 1, scoring));
        let stood = engine.spec();
        // The later document's build asks its scorers under `later`. The
        // apply asks all four under the first answer.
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
        // The scorers that named the dispatch at the build that made
        // them, by the places the table built them at: the standing
        // second where the profile is kept; of the later document's two
        // the first under `Second`, both where each named the dispatch
        // too, and the second under every other answer.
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
        // The pass's picker is each document's own. Under `hears` each
        // document's validation built one, and the one of the profile in
        // force heard the issue and the dispatch: it stands in every
        // word's list. Under `random` no validation built a `hears`.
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

/// A send said behind a later document, for a decision the document before
/// made, is counted once by the count of sends in force, built new or kept:
/// a send is a fact of its worker, whatever document decided it. A count
/// kept is the standing object, and the stages kept hear the word beside
/// it: the count takes the send once.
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

/// A later document that changes its `index` block alone keeps every
/// profile's stages: no stage reads that block at its build. The engine's
/// record of sent prompts takes the block's new bound where the first
/// value of a list is made under the later document.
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
    /// What a thread holds from ahead of its first read of an engine, and
    /// what it holds from behind it ([`AsksAtItsEnd`]): whichever way round
    /// the thread's own storage is torn down, one of the two is dropped
    /// behind the document the thread kept.
    static AHEAD: Cell<Option<AsksAtItsEnd>> = const { Cell::new(None) };
    static BEHIND: Cell<Option<AsksAtItsEnd>> = const { Cell::new(None) };
}

/// Asks its engine for the generation in force where it is dropped, as a
/// host's value that says a word of a lease from a destructor does, and
/// writes down what the entry answered: `None` where it panicked.
struct AsksAtItsEnd(&'static InProcess, Arc<Mutex<Vec<Option<u64>>>>);

impl Drop for AsksAtItsEnd {
    fn drop(&mut self) {
        let asked = || self.0.with_spec(AppliedSpec::generation);
        let answered = catch_unwind(AssertUnwindSafe(asked));
        self.1.lock().push(answered.ok());
    }
}

/// A thread keeps one counted reference of the document it read last, and
/// an entry compares that document's number with the engine's. An entry
/// that finds it takes no reference of the document. The first entry
/// behind a new document reads the engine's cell, and the thread lets the
/// replaced document go there: until then the thread holds it.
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

/// An entry made inside another on one thread counts on the reference the
/// thread keeps: it reads no cell and takes no reference of the document.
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

/// A thread keeps one document, of the engine it asked last. A thread that
/// asks two engines by turns reads each one's cell at each turn, and each
/// engine is answered its own document: the numbers are compared, and no
/// two documents of the process share one.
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

/// A panic that unwinds through an entry lets the entry's count go and
/// leaves the thread its reference: the next entry counts on it.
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

/// A picker of a host's own build whose drop panics while its flag is set.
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

/// The stages of a replaced document that the new one did not keep are
/// dropped where its last reference goes: as a rule at the next entry of
/// a thread that read it last. A stage's drop that panics there unwinds
/// out of that entry. The thread is left no document, and its next entry
/// reads the engine's cell.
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

    // The next document is the stock table's: it keeps no stage of the
    // first, and this thread holds the first's last reference.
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

/// A thread lets the document it read last go at its end.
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

/// The call that puts a document in force stores the document and then
/// its number. An entry made between the two reads a document the engine
/// held: a thread that kept the standing one decides under it once more,
/// as a decision that began ahead of the call does, and a thread that
/// kept none reads the new one of the cell. Once the number stands, every
/// entry reads the new document.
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

/// An entry made while a thread's own storage is torn down answers, and
/// does not panic: where the thread's kept document is gone already, the
/// entry reads the engine's cell. A value the thread holds from ahead of
/// its first read and one it holds from behind it each ask at their drop.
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

/// The read stays on its thread, and no public value holds one: each
/// public value that holds or hands a reference of a document is `Send`
/// and `Sync`, as it was before a thread kept its document.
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
    /// What a case runs behind an apply's store of its document, once. A
    /// thread that kept no document reads the new one of the engine's
    /// cell there, while the call that put it in force still runs.
    static BEHIND_THE_STORE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Runs the case's step, where one is set, and takes it away.
///
/// [`InProcess::apply`] calls it under the test gate, behind the store of
/// its document. A case reaches that instant by this call alone. A hook
/// that every build kept would cost each apply a load and a branch.
pub(super) fn run_behind_the_store() {
    if let Some(step) = BEHIND_THE_STORE.with(RefCell::take) {
        step();
    }
}

/// Runs `step` behind the store of the next document that this thread
/// puts in force, once. The cases of the asking call set one, so it stands
/// under their feature.
#[cfg(feature = "follower")]
pub(in crate::engine::in_process) fn behind_the_store(step: impl FnOnce() + 'static) {
    BEHIND_THE_STORE.with(|behind| *behind.borrow_mut() = Some(Box::new(step)));
}
