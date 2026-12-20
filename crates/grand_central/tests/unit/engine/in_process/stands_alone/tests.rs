//! For token counts the classic router selects one prefill by the model's policy, with no decode.
//! It selects pairs together and asks for neither decode nor encode alone.

use std::{cell::Cell, sync::Arc, time::Instant};

use smg_worker::identity::basic::Worker;

use super::super::{
    pair::{PairAdmission, PairLists},
    single::tests::{pool, request, Asks},
    InProcess,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec, PRESETS},
    engine::{
        decision::{Decision, ShedReason, Target},
        decision_engine::{DecideOutcome, Decides, DecisionRefused, Request, RequestMaker},
        demands::{DemandFacts, Demands},
        framework::pair_classes::PartnerClasses,
        in_process::{lists::PublishedList, LendsLists, WorkerLists},
        view::{FixedFacts, Phase},
    },
    store::GatewayId,
};

fn engine_of(document: &PolicySpec) -> InProcess {
    let spec = AppliedSpec::validate(document);
    InProcess::new(spec.expect("the document validates"))
}

fn stating<'a>(phase: Phase, seed: u64) -> Request<'a> {
    let mut stated = request();
    stated.facts.phase = phase;
    stated.facts.seed = seed;
    stated
}

/// Compare target positions with optional decode positions, shed reasons and stages, or refusals.
#[derive(Clone, Debug, PartialEq)]
enum Answer {
    Picked(Vec<(u32, Option<u32>)>),
    Shed(ShedReason, &'static str),
    Refused(DecisionRefused),
}

fn answer(decided: Result<Decision, DecisionRefused>) -> Answer {
    match decided {
        Ok(Decision::Shed(shed)) => Answer::Shed(shed.reason, shed.emptied_by),
        Ok(decision) => {
            let pick = decision.pick().expect("a pick");
            let place = |target: &Target| {
                let decode = target.pair.map(|pair| pair.decode_position);
                (target.position, decode)
            };
            Answer::Picked(pick.targets.iter().map(place).collect())
        }
        Err(refused) => Answer::Refused(refused),
    }
}

fn leased(
    engine: &InProcess,
    maker: &impl LendsLists,
    now: Instant,
) -> Result<DecideOutcome, DecisionRefused> {
    let decided = engine.decide_under(GatewayId::LOCAL, maker, now)?;
    Ok(decided.whole().expect("no place").0)
}

/// Use one engine only when earlier requests cannot change the answer. Use [`alike`] for rotations.
fn both(engine: &InProcess, maker: &impl LendsLists, now: Instant) -> (Answer, Answer) {
    let bare = engine.decide_without_lease(maker, now);
    let bare = answer(bare.map(|(decision, _)| decision));
    let theirs = answer(leased(engine, maker, now).map(|outcome| outcome.decision));
    (bare, theirs)
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// This maker does not advertise a plain request.
struct Hands<'a> {
    request: Request<'a>,
    lists: WorkerLists<'a>,
    made: Cell<u32>,
}

impl<'a> Hands<'a> {
    fn of(request: Request<'a>, lists: WorkerLists<'a>) -> Self {
        Self {
            request,
            lists,
            made: Cell::new(0),
        }
    }
}

impl RequestMaker for Hands<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.made.set(self.made.get() + 1);
        self.request
    }
}

impl LendsLists for Hands<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.lists
    }
}

/// Every prefill can pair with either decode.
struct Paired {
    engine: InProcess,
    sides: [PublishedList; 2],
    classes: PartnerClasses,
}

impl Paired {
    fn under(document: &PolicySpec) -> Self {
        let all = pool(4);
        let side = |from: usize| -> Arc<[Arc<dyn Worker>]> {
            all[from..from + 2].iter().map(Arc::clone).collect()
        };
        let both = [0, 1];
        Self {
            engine: engine_of(document),
            sides: [PublishedList::new(side(0)), PublishedList::new(side(2))],
            classes: PartnerClasses::number(2, [both.as_slice(), both.as_slice()]),
        }
    }

    fn lists(&self, count: usize) -> WorkerLists<'_> {
        let [prefill, decode] = &self.sides;
        match count {
            0 => WorkerLists::None,
            1 => WorkerLists::Single(prefill.lent()),
            _ => WorkerLists::Pair(PairLists {
                prefill: prefill.lent(),
                decode: decode.lent(),
                classes: &self.classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            }),
        }
    }
}

/// Provide matching engines with rotations in step.
fn alike(bare: &Paired, leasing: &Paired, phase: Phase, lists: usize, now: Instant) -> Answer {
    let asks = Hands::of(stating(phase, 3), bare.lists(lists));
    let alone = bare.engine.decide_without_lease(&asks, now);
    let alone = answer(alone.map(|(decision, _)| decision));
    assert_eq!(asks.made.get(), 1, "{phase:?}, {lists}: made once");
    let asks = Hands::of(stating(phase, 3), leasing.lists(lists));
    let theirs = leased(&leasing.engine, &asks, now);
    let theirs = answer(theirs.map(|outcome| outcome.decision));
    assert_eq!(asks.made.get(), 1, "{phase:?}, {lists}: made once");
    assert_eq!(alone, theirs, "{phase:?} over {lists} lists");
    alone
}

#[test]
fn a_phase_its_plan_pairs_no_side_of_stands_alone_at_both_entries() {
    for policy in PRESETS {
        let document = PolicySpec::preset(policy).expect("a built-in preset");
        for phase in [Phase::Prefill, Phase::Decode, Phase::Encode] {
            let (leasing, bare) = (engine_of(&document), engine_of(&document));
            let list = pool(8);
            let theirs = PublishedList::new(Arc::clone(&list));
            let ours = PublishedList::new(Arc::clone(&list));
            for seed in 0..8 {
                let now = Instant::now();
                let asks = Asks::of(stating(phase, seed), Some(&theirs));
                let named = answer(leased(&leasing, &asks, now).map(|outcome| outcome.decision));
                assert!(
                    matches!(&named, Answer::Picked(targets) if !targets.is_empty()),
                    "{policy}, {phase:?}, seed {seed}: {named:?}"
                );
                let asks = Asks::of(stating(phase, seed), Some(&ours));
                let alone = bare.decide_without_lease(&asks, now);
                let alone = answer(alone.map(|(decision, _)| decision));
                assert_eq!(alone, named, "{policy}, {phase:?}, seed {seed}");
            }
        }
    }
}

/// Encode belongs to the pair only under `epd`. Three-list encode requests use a separate entry.
/// Without a matching binding, every phase stands alone on one list and is declined as
/// `PolicyDeclined`.
#[test]
fn both_entries_answer_every_phase_over_every_shape_of_lists_alike() {
    let none = Answer::Shed(ShedReason::NoEndpoints, "none");
    let declined = Answer::Shed(ShedReason::PolicyDeclined, "binding");
    let refused = Answer::Refused(DecisionRefused::PairSide);
    let now = Instant::now();
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let epd = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let epd = epd.expect("the presets under the epd plan");
    for (document, shapes, encodes) in [(&pair, 3, false), (&epd, 2, true)] {
        let (leasing, bare) = (Paired::under(document), Paired::under(document));
        for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
            for lists in 0..shapes {
                let alone = alike(&bare, &leasing, phase, lists, now);
                let wanted = match (phase, lists) {
                    (Phase::Prefill, 2) => {
                        assert!(matches!(alone, Answer::Picked(_)), "{alone:?}");
                        continue;
                    }
                    (Phase::Single, 1) => &declined,
                    (Phase::Encode, 1) if !encodes => &declined,
                    (Phase::Single | Phase::Prefill, _) => &none,
                    (Phase::Encode, 0) if !encodes => &none,
                    (Phase::Decode | Phase::Encode, _) => &refused,
                };
                assert_eq!(
                    &alone, wanted,
                    "{phase:?} over {lists} lists, an encode side: {encodes}"
                );
            }
        }
    }
    let mut document = pair;
    document.bindings[0].matcher.model = "another-*".into();
    let engine = engine_of(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        let asks = Hands::of(stating(phase, 3), WorkerLists::Single(members.lent()));
        let answers = both(&engine, &asks, now);
        assert_eq!(answers, (declined.clone(), declined.clone()), "{phase:?}");
    }
}

/// Hosts state both bounds. Of these phases, only prefill leaves the output bound and decoding
/// constraint to decode. The classic token count asks for no completion.
#[test]
fn a_prefill_that_stands_alone_is_held_to_the_input_alone() {
    let document = PolicySpec::preset("random").expect("a built-in preset");
    let engine = engine_of(&document);
    let list = pool(1);
    let states = DemandFacts {
        window: 8,
        decoding: 1,
        ..DemandFacts::default()
    };
    let members = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts {
        demands: states,
        ..FixedFacts::default()
    });
    let window = |input_window, output_window| Demands {
        input_window,
        output_window,
        ..Demands::default()
    };
    let decoded = Demands {
        decoding: 2,
        ..Demands::default()
    };
    let met = Answer::Picked(vec![(0, None)]);
    let now = Instant::now();
    for (phase, demands, meets) in [
        (Phase::Prefill, window(4, 64), true),
        (Phase::Prefill, window(16, 64), false),
        (Phase::Prefill, decoded, true),
        (Phase::Single, window(4, 64), false),
        (Phase::Single, window(4, 8), true),
        (Phase::Single, decoded, false),
        (Phase::Decode, window(4, 64), false),
        (Phase::Decode, window(4, 8), true),
        (Phase::Encode, window(4, 64), false),
        (Phase::Encode, decoded, false),
    ] {
        let mut stated = stating(phase, 7);
        stated.constraints.demands = demands;
        let asks = Hands::of(stated, WorkerLists::Single(members.lent()));
        let (alone, theirs) = both(&engine, &asks, now);
        assert_eq!(alone, theirs, "{phase:?} {demands:?}");
        assert_eq!(alone == met, meets, "{phase:?} {demands:?}: {alone:?}");
        if !meets {
            assert!(
                matches!(alone, Answer::Shed(ShedReason::NoEndpoints, _)),
                "{phase:?} {demands:?}: {alone:?}"
            );
        }
    }
}
