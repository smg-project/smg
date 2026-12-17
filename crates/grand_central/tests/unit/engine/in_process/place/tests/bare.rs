//! For plain single requests the bare path gives stages default facts. It requires a compatible
//! spec and stages that declare they need only the seed and decision time.
//! At equal seeds and times, both paths must agree on targets and trace even without a lease.

use super::*;
use crate::engine::{
    decision_engine::Decides,
    framework::AloneAsks,
    in_process::{
        hold::NoAsker,
        single::{
            self,
            tests::{request, Asks},
        },
    },
};

#[derive(Debug, Default)]
pub(super) struct Noted {
    pub(super) seen: Mutex<Vec<i32>>,
    pub(super) issued: Mutex<Vec<Lease>>,
}

/// Equal scores leave the draw to the seed. Even when `unread` declares only seed and time, record
/// priority to distinguish bare facts from the full request.
#[derive(Debug)]
struct Level {
    unread: bool,
    noted: Arc<Noted>,
}

impl Lifecycle for Level {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.noted.issued.lock().push(*lease);
    }
}

impl Scorer for Level {
    fn name(&self) -> &'static str {
        "level"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.noted.seen.lock().push(facts.priority);
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        !self.unread
    }
}

pub(super) fn leveled(
    unread: bool,
    edit: impl FnOnce(&mut PolicySpec),
) -> (&'static InProcess, Arc<Noted>) {
    let noted = Arc::new(Noted::default());
    let kept = Arc::clone(&noted);
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("level", move || {
        Box::new(Level {
            unread,
            noted: Arc::clone(&kept),
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").score = vec!["level".into()];
    edit(&mut document);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the scorer"));
    (hosted(engine), noted)
}

/// Both `least-requests` and the preset's `least-load` declare that they read no request facts.
pub(super) fn two_by(scorers: &[&str]) -> InProcess {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("power_of_two");
    let scorers = scorers.iter().map(|&name| name.into()).collect();
    profile.expect("the preset's profile").score = scorers;
    engine_of(&document)
}

/// `None` rules out the shortcut for this model's single requests.
pub(super) fn word_under(engine: &'static InProcess) -> Option<AloneAsks> {
    let members = PublishedList::new(pool(2));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let word = own.alone(&loaded.document.spec, MODEL);
    word.map(|(_, asks)| asks)
}

/// The ID, tenant, header and priority distinguish a full request from bare defaults.
pub(super) fn stated<'a>(members: &'a PublishedList, prompt: Prompt<'a>) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt,
        headers: &[("x-team", "a-team")],
        request_id: Some("r-1"),
        tenant: Some("a-tenant"),
        priority: 7,
        streaming: true,
        max_output_tokens: 64,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

pub(super) fn of_tokens(tokens: &[u32]) -> Prompt<'_> {
    Prompt {
        tokens: Some(tokens),
        ..Prompt::NONE
    }
}

/// A non-plain request or a stage that omits its declaration requires the full request.
#[test]
fn a_plain_request_of_a_place_that_reads_none_is_decided_with_none_made() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let plain = stated(&members, Prompt::NONE);
    let again = PlaceRequest {
        attempt: 1,
        ..stated(&members, Prompt::NONE)
    };

    let (engine, noted) = leveled(true, |_| {});
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    let placement = engine.place(&plain).expect("a placement");
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    assert!(list.iter().any(taken), "a worker of the list");
    let seen = std::mem::take(&mut *noted.seen.lock());
    assert!(!seen.is_empty(), "the scorer scored");
    assert!(seen.iter().all(|&priority| priority == 0), "{seen:?}");
    assert_eq!(noted.issued.lock().len(), 1, "one lease issued");
    engine.place(&again).expect("a placement");
    let seen = std::mem::take(&mut *noted.seen.lock());
    assert!(!seen.is_empty(), "the scorer scored");
    assert!(seen.iter().all(|&priority| priority == 7), "{seen:?}");

    let (engine, noted) = leveled(false, |_| {});
    assert_eq!(word_under(engine), None);
    engine.place(&plain).expect("a placement");
    let seen = std::mem::take(&mut *noted.seen.lock());
    assert!(!seen.is_empty(), "the scorer scored");
    assert!(seen.iter().all(|&priority| priority == 7), "{seen:?}");
    assert_eq!(noted.issued.lock().len(), 1, "one lease issued");
}

/// When both paths issue leases here, only their IDs may differ. The scorer must hear both.
#[test]
fn the_bare_decision_is_the_made_requests_at_one_seed() {
    let tokens: Vec<u32> = (0..300).collect();
    let prompts = [
        Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        Prompt {
            text: Some("a prompt of text, with two words and more"),
            ..Prompt::NONE
        },
        Prompt::NONE,
    ];
    let (level, noted) = leveled(true, |_| {});
    // The flag says whether `single::issued` leases the full decision. With `least-load` here only
    // send counts use the lease. With `least-requests` alone nothing does.
    let engines = [
        (hosted(preset("power_of_two")), true, None),
        (hosted(two_by(&["least-requests"])), false, None),
        (
            hosted(two_by(&["least-load", "least-requests"])),
            true,
            None,
        ),
        (level, true, Some(noted)),
    ];
    for (engine, leased, noted) in engines {
        assert_eq!(word_under(engine), Some(AloneAsks::Bare));
        // Give each worker a distinct load so the built-in scorers can distinguish them.
        let list = pool(8);
        for (at, worker) in list.iter().enumerate() {
            (0..at).for_each(|_| worker.increment_load());
        }
        let members = PublishedList::new(Arc::clone(&list));
        let loaded = engine.loaded();
        let own = loaded.members_of(members.lent());
        let mut drawn = BTreeSet::new();
        for prompt in prompts {
            let request = stated(&members, prompt);
            let call = Call::default();
            let made = Made::asked(loaded, &request, &call);
            let plain = made.plain().expect("a plain request");
            for seed in 0..64u64 {
                let now = Instant::now();
                let mut whole = None;
                loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
                let (bare, later) = whole.expect("the decision");
                assert!(!later, "a single request states no later decode");

                let mut whole = loaded.made(&made, true, true);
                whole.facts.seed = seed;
                let mut said = None;
                let decision = loaded.decide_made(
                    &made,
                    Some(&made),
                    NoAsker,
                    &mut whole,
                    own,
                    now,
                    &mut said,
                    None,
                );
                assert!(said.is_none(), "no shadow");
                let whole = single::issued(loaded, decision, &whole, now);

                assert_eq!(bare.decision, whole.decision, "seed {seed}");
                assert_eq!(bare.decode_session, whole.decode_session);
                let pick = whole.decision.pick().expect("a pick");
                let picked = *pick.targets.first().expect("a target");
                drawn.insert(picked.position);
                assert_eq!(whole.lease.is_some(), leased, "the made request's lease");
                let Some(whole) = whole.lease else {
                    assert!(bare.lease.is_none(), "no stage takes a lease's word");
                    continue;
                };
                assert_eq!(whole.lease.booked, picked.id, "the lease books the pick");
                // When only send counts use a lease, placement skips it for either path here.
                // Calling `single::issued` directly gives the full request a lease.
                let Some(bare) = bare.lease else {
                    assert!(noted.is_none(), "the preset's own scorer");
                    continue;
                };
                assert!(noted.is_some(), "a stage takes the lease's words");
                assert_ne!(bare.lease.id, whole.lease.id, "each issue takes an id");
                let alike = Lease {
                    id: whole.lease.id,
                    ..bare.lease
                };
                assert_eq!(alike, whole.lease, "seed {seed}");
                assert_eq!(bare.due, whole.due);
            }
        }
        assert!(drawn.len() > 2, "{drawn:?}");
        // Both built-in scorers penalize the busiest worker.
        assert!(noted.is_some() || !drawn.contains(&7), "{drawn:?}");
        let Some(noted) = noted else { continue };
        let issued = noted.issued.lock();
        assert_eq!(issued.len(), 2 * 64 * prompts.len());
        for heard in issued.chunks(2) {
            let alike = Lease {
                id: heard[1].id,
                ..heard[0]
            };
            assert_eq!(alike, heard[1], "the issue a stage hears");
        }
    }
}

/// Routing key sources and canaries need request facts. If one single decision looks up prompt
/// holders by block, all single requests do. Sampling alone allows bare decisions.
#[test]
fn a_document_that_reads_more_of_a_request_has_it_made() {
    let (plain, _) = leveled(true, |_| {});
    assert_eq!(word_under(plain), Some(AloneAsks::Bare));

    let (keyed, noted) = leveled(true, |document| {
        document.view.routing_key = Some(RoutingKeySpec {
            sources: vec![KeySourceSpec {
                header: Some("x-conversation".to_owned()),
                ..KeySourceSpec::default()
            }],
            strip_lineage: false,
        });
    });
    assert_eq!(word_under(keyed), None);
    let members = PublishedList::new(pool(4));
    keyed
        .place(&stated(&members, Prompt::NONE))
        .expect("a placement");
    let seen = noted.seen.lock();
    assert!(!seen.is_empty() && seen.iter().all(|&priority| priority == 7));

    let beside = |name: &'static str| {
        leveled(true, move |document| {
            let other = PolicySpec::preset(name).expect("a built-in preset");
            document.profiles.extend(other.profiles);
            let mut first = document.bindings[0].clone();
            first.matcher.model = "another-model".into();
            first.profile = Some(name.into());
            document.bindings.insert(0, first);
        })
    };
    let (held, _) = beside("cache_aware");
    assert_eq!(word_under(held), None);
    let (drawn, _) = beside("random");
    assert_eq!(word_under(drawn), Some(AloneAsks::Bare));

    let (canaried, _) = leveled(true, |document| {
        let next = PolicySpec::preset("random").expect("a built-in preset");
        document.profiles.extend(next.profiles);
        let canary = serde_json::json!({ "profile": "random", "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(canary).ok();
        assert!(document.bindings[0].canary.is_some(), "the canary parses");
    });
    assert_eq!(word_under(canaried), None);

    let (sampled, _) = leveled(true, |document| document.explain.sample = 1);
    assert_eq!(word_under(sampled), Some(AloneAsks::Bare));
}

#[test]
fn a_bare_decision_is_kept_as_a_sample_under_its_requests_id() {
    let (engine, _) = leveled(true, |document| document.explain.sample = 1);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let placement = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("a placement");
    let record = engine.explained(b"r-1").expect("the decision is kept");
    let pick = record.decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    let named = &list[first.position as usize];
    assert!(Arc::ptr_eq(named, &placement.worker), "the worker taken");
    assert_eq!((record.binding, record.shadow), (Some(0), None));
}

/// Even where placement can use bare facts, the host's maker must run once to supply its seed.
#[test]
fn a_hosts_own_maker_makes_its_request() {
    let (engine, noted) = leveled(true, |_| {});
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    let members = PublishedList::new(pool(8));
    let mut stated = request();
    stated.facts.priority = 7;
    let asks = Asks::of(stated, Some(&members));
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
    let (decided, _) = answered.expect("an answer").whole().expect("no place");
    let pick = decided.decision.pick().expect("a pick");
    assert_eq!(pick.trace.seed, 7, "the maker's own seed");
    assert_eq!(asks.made.get(), 1, "the request is made once");
    let seen = noted.seen.lock();
    assert!(!seen.is_empty() && seen.iter().all(|&priority| priority == 7));
}
