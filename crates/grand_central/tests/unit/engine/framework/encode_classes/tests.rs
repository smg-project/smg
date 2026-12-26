use super::{
    hands_to, DecodeClasses, DeferredPlan, EncodeClasses, EncodeMember, EncoderClasses, EncoderOpen,
};
use crate::{
    engine::EncoderFacts,
    store::{EncodeHandoff, EncodeOffer},
};

impl EncoderClasses {
    pub(in crate::engine::framework) fn widths(&self) -> [usize; 2] {
        [self.open.words.len(), self.member.words.len()]
    }

    pub(in crate::engine::framework) fn far_lens(&self) -> [usize; 2] {
        [self.far_open.len(), self.far_member.len()]
    }
}

impl DecodeClasses {
    pub(in crate::engine::framework) fn widths(&self) -> [usize; 2] {
        [self.registered.words.len(), self.vision.words.len()]
    }
}

/// An empty runtime means unknown.
#[derive(Clone, Debug, Default)]
struct Worker {
    runtime: &'static str,
    offer: EncodeOffer,
}

fn silent(runtime: &'static str) -> Worker {
    Worker {
        runtime,
        ..Worker::default()
    }
}

fn pusher(runtime: &'static str, connector: &str) -> Worker {
    silent(runtime)
        .form(EncodeHandoff::Push)
        .producer()
        .on(connector)
}

fn taker(runtime: &'static str, connector: &str) -> Worker {
    silent(runtime)
        .form(EncodeHandoff::Push)
        .consumer()
        .on(connector)
}

fn meeter(runtime: &'static str) -> Worker {
    silent(runtime).form(EncodeHandoff::Rendezvous)
}

fn preparer(runtime: &'static str, contract: &str) -> Worker {
    silent(runtime)
        .form(EncodeHandoff::PreparedInput)
        .under(contract)
}

impl Worker {
    fn form(mut self, handoff: EncodeHandoff) -> Self {
        self.offer.handoff = handoff;
        self
    }

    fn producer(mut self) -> Self {
        self.offer.producer = true;
        self
    }

    fn consumer(mut self) -> Self {
        self.offer.consumer = true;
        self
    }

    fn on(mut self, connector: &str) -> Self {
        self.offer.connector = Some(connector.to_string());
        self
    }

    fn under(mut self, contract: &str) -> Self {
        self.offer.contract = Some(contract.to_string());
        self
    }

    fn member(&self) -> EncodeMember<'_> {
        EncodeMember {
            runtime: self.runtime,
            offer: &self.offer,
        }
    }
}

fn members(workers: &[Worker]) -> Vec<EncodeMember<'_>> {
    workers.iter().map(Worker::member).collect()
}

fn derive(encoders: &[Worker], prefills: &[Worker]) -> EncodeClasses {
    EncodeClasses::derive(members(encoders), members(prefills))
}

#[test]
fn an_encoder_and_a_prefill_that_state_one_end_are_one_class() {
    let classes = derive(&[pusher("rt-a", "c1")], &[taker("rt-a", "c1")]);
    assert_eq!(classes.encoders(), [1]);
    assert_eq!(classes.prefills(), [1]);
    assert_eq!(classes.classes(), 1);
    assert_eq!(classes.list(1), [0]);
    assert_eq!(classes.form(1), EncodeHandoff::Push);
}

#[test]
fn under_a_push_the_connector_tells_two_classes_apart() {
    let classes = derive(
        &[
            pusher("rt-a", "c1"),
            pusher("rt-a", "c2"),
            pusher("rt-a", "c2"),
        ],
        &[taker("rt-a", "c1"), taker("rt-a", "c2")],
    );
    assert_eq!(classes.encoders(), [1, 2, 2]);
    assert_eq!(classes.prefills(), [1, 2]);
    assert_eq!(classes.list(1), [0]);
    assert_eq!(classes.list(2), [1, 2]);
    assert_eq!(classes.prefill_class(1), 2);
    assert_eq!(classes.prefill_class(2), 0);
}

#[test]
fn under_a_push_an_encoder_states_the_producer_role_and_a_prefill_the_consumer_role() {
    let classes = derive(
        &[taker("rt-a", "c1"), pusher("rt-a", "c1")],
        &[taker("rt-a", "c1"), pusher("rt-a", "c1")],
    );
    assert_eq!(classes.encoders(), [0, 1]);
    assert_eq!(classes.prefills(), [1, 0]);
    assert_eq!(classes.list(1), [1]);
    let both = || pusher("rt-a", "c1").consumer();
    let classes = derive(&[both()], &[both()]);
    assert_eq!(classes.encoders(), [1]);
    assert_eq!(classes.prefills(), [1]);
}

#[test]
fn a_role_on_no_connector_is_no_end() {
    let unnamed = || {
        silent("rt-a")
            .form(EncodeHandoff::Push)
            .producer()
            .consumer()
    };
    let classes = derive(
        &[unnamed(), unnamed().on(""), pusher("rt-a", "c1")],
        &[unnamed(), unnamed().on(""), taker("rt-a", "c1")],
    );
    assert_eq!(classes.encoders(), [0, 0, 1]);
    assert_eq!(classes.prefills(), [0, 0, 1]);
}

#[test]
fn a_rendezvous_is_the_runtime_alone() {
    let classes = derive(
        &[meeter("rt-b"), meeter("rt-b").on("c1")],
        &[meeter("rt-b"), meeter("rt-b").consumer().on("c2")],
    );
    assert_eq!(classes.encoders(), [1, 1]);
    assert_eq!(classes.prefills(), [1, 1]);
    assert_eq!(classes.list(1), [0, 1]);
    assert_eq!(classes.form(1), EncodeHandoff::Rendezvous);
}

#[test]
fn a_worker_that_states_no_form_has_no_end() {
    let roles = || silent("rt-a").producer().consumer().on("c1");
    let classes = derive(
        &[silent("rt-a"), roles(), meeter("rt-a")],
        &[silent("rt-a"), roles(), meeter("rt-a")],
    );
    assert_eq!(classes.encoders(), [0, 0, 1]);
    assert_eq!(classes.prefills(), [0, 0, 1]);
    assert_eq!(classes.classes(), 1);
    assert_eq!(classes.list(0), [0u32; 0]);
    assert_eq!(classes.form(0), EncodeHandoff::None);
}

#[test]
fn a_worker_of_an_unknown_runtime_has_no_end() {
    let classes = derive(
        &[meeter(""), pusher("", "c1"), meeter("rt-a")],
        &[meeter(""), taker("", "c1"), meeter("rt-a")],
    );
    assert_eq!(classes.encoders(), [0, 0, 1]);
    assert_eq!(classes.prefills(), [0, 0, 1]);
}

#[test]
fn with_no_encoder_that_states_an_end_there_is_no_class_and_no_table() {
    let encoders = [silent("rt-a"), taker("rt-a", "c1")];
    let prefills = [taker("rt-a", "c1"), meeter("rt-a")];
    let mut read = 0;
    let unread = members(&prefills).into_iter().inspect(|_| read += 1);
    let classes = EncodeClasses::derive(members(&encoders), unread);
    assert_eq!(read, 0);
    assert_eq!(classes, EncodeClasses::default());
    assert_eq!((classes.classes(), classes.bytes()), (0, 0));
    assert!(classes.encoders().is_empty() && classes.prefills().is_empty());
    assert_eq!(classes.prefill_class(0), 0);
    assert_eq!(classes.prefill_class(1), 0);
    assert_eq!(derive(&[], &prefills), EncodeClasses::default());
}

#[test]
fn one_end_on_two_runtimes_is_two_classes() {
    let classes = derive(
        &[meeter("rt-a"), meeter("rt-b")],
        &[meeter("rt-b"), meeter("rt-a"), meeter("rt-c")],
    );
    assert_eq!(classes.encoders(), [1, 2]);
    assert_eq!(classes.prefills(), [2, 1, 0]);
}

#[test]
fn one_runtime_under_two_forms_is_two_classes() {
    let classes = derive(
        &[pusher("rt-a", "c1"), meeter("rt-a")],
        &[meeter("rt-a"), taker("rt-a", "c1")],
    );
    assert_eq!(classes.encoders(), [1, 2]);
    assert_eq!(classes.prefills(), [2, 1]);
    assert_eq!(classes.form(1), EncodeHandoff::Push);
    assert_eq!(classes.form(2), EncodeHandoff::Rendezvous);
}

#[test]
fn a_class_is_numbered_as_its_first_encoder_comes_and_lists_its_encoders_in_order() {
    let classes = derive(
        &[
            pusher("rt-a", "c2"),
            silent("rt-a"),
            pusher("rt-a", "c1"),
            pusher("rt-a", "c2"),
            meeter("rt-b"),
            pusher("rt-a", "c1"),
        ],
        &[],
    );
    assert_eq!(classes.encoders(), [1, 0, 2, 1, 3, 2]);
    assert_eq!(classes.classes(), 3);
    assert_eq!(classes.list(1), [0, 3]);
    assert_eq!(classes.list(2), [2, 5]);
    assert_eq!(classes.list(3), [4]);
    assert_eq!(classes.list(4), [0u32; 0]);
    assert_eq!(classes.form(4), EncodeHandoff::None);
    // Four bytes per encoder, list entry and class end, plus one byte per class for its form.
    assert_eq!(classes.bytes(), 6 * 4 + 5 * 4 + 3 * 4 + 3);
}

/// Keep this reference rule independent of both `hands_to` and class derivation.
fn rule(encoder: &Worker, prefill: &Worker) -> bool {
    let (ours, theirs) = (&encoder.offer, &prefill.offer);
    if encoder.runtime.is_empty() || encoder.runtime != prefill.runtime {
        return false;
    }
    match (ours.handoff, theirs.handoff) {
        (EncodeHandoff::Rendezvous, EncodeHandoff::Rendezvous) => true,
        (EncodeHandoff::Push, EncodeHandoff::Push) => {
            ours.producer
                && theirs.consumer
                && ours.connector == theirs.connector
                && ours
                    .connector
                    .as_deref()
                    .is_some_and(|name| !name.is_empty())
        }
        (EncodeHandoff::PreparedInput, EncodeHandoff::PreparedInput) => {
            ours.contract == theirs.contract
                && ours
                    .contract
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
        }
        _ => false,
    }
}

#[test]
fn the_classes_hold_exactly_the_handoffs_the_rule_makes_worker_by_worker() {
    let texts = [None, Some(""), Some("t1"), Some("t2")];
    let mut grid = Vec::new();
    for runtime in ["rt-a", "rt-b", ""] {
        for handoff in [
            EncodeHandoff::None,
            EncodeHandoff::Push,
            EncodeHandoff::Rendezvous,
            EncodeHandoff::PreparedInput,
        ] {
            for (producer, consumer) in [(false, false), (true, false), (false, true), (true, true)]
            {
                for (connector, contract) in texts
                    .iter()
                    .flat_map(|connector| texts.iter().map(move |contract| (connector, contract)))
                {
                    grid.push(Worker {
                        runtime,
                        offer: EncodeOffer {
                            handoff,
                            producer,
                            consumer,
                            connector: connector.map(str::to_string),
                            references: false,
                            contract: contract.map(str::to_string),
                        },
                    });
                }
            }
        }
    }
    assert_eq!(grid.len(), 768);
    let classes = derive(&grid, &grid);
    assert_eq!(classes.encoders().len(), grid.len());
    assert_eq!(classes.prefills().len(), grid.len());
    let mut handoffs = 0;
    for (e, &encoder_class) in classes.encoders().iter().enumerate() {
        for (p, &prefill_class) in classes.prefills().iter().enumerate() {
            let by_rule = rule(&grid[e], &grid[p]);
            let by_class = encoder_class != 0 && encoder_class == prefill_class;
            assert_eq!(by_class, by_rule, "encoder {e} and prefill {p}");
            assert_eq!(hands_to(&grid[e].member(), &grid[p].member()), by_rule);
            assert_eq!(classes.prefill_class(p), prefill_class);
            handoffs += usize::from(by_rule);
        }
    }
    // Per known runtime and side, 64 rendezvous offers, 8 per named push connector
    // and 16 per nonempty prepared input contract.
    assert_eq!(handoffs, 2 * (64 * 64 + 2 * 8 * 8 + 2 * 16 * 16));
    let mut listed = 0;
    for class in 1..=classes.classes() {
        let list = classes.list(class);
        assert!(list.is_sorted(), "class {class}");
        for &at in list {
            assert_eq!(classes.encoders()[at as usize], class);
        }
        listed += list.len();
    }
    let classed = classes.encoders().iter().filter(|&&class| class != 0);
    assert_eq!(listed, classed.count());
    let firsts: Vec<u32> = (1..=classes.classes())
        .map(|class| classes.list(class)[0])
        .collect();
    assert!(firsts.is_sorted());
}

#[test]
fn under_a_prepared_input_the_contract_tells_two_classes_apart() {
    let classes = derive(
        &[
            preparer("rt-a", "t1"),
            preparer("rt-a", "t2"),
            preparer("rt-a", "t2"),
            silent("rt-a").form(EncodeHandoff::PreparedInput),
            preparer("rt-a", ""),
        ],
        &[
            preparer("rt-a", "t1"),
            preparer("rt-a", "t2"),
            silent("rt-a").form(EncodeHandoff::PreparedInput),
            preparer("rt-b", "t1"),
            preparer("rt-a", "t1 "),
        ],
    );
    assert_eq!(classes.encoders(), [1, 2, 2, 0, 0]);
    assert_eq!(classes.prefills(), [1, 2, 0, 0, 0]);
    assert_eq!(classes.list(2), [1, 2]);
    assert_eq!(classes.form(1), EncodeHandoff::PreparedInput);
    let (encoder, prefill) = (preparer("rt-a", "t1"), preparer("rt-a", "t1"));
    assert!(hands_to(&encoder.member(), &prefill.member()));
    assert!(!hands_to(
        &encoder.member(),
        &taker("rt-a", "t1").under("t1").member()
    ));
    let offer = preparer("rt-a", "t1").offer;
    let facts: Vec<EncoderFacts> = classes.encoder_facts([&offer]);
    let stated = EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::PreparedInput,
        references: false,
    };
    assert_eq!(facts, [stated]);
    let mut written = offer.clone();
    written.contract = Some("  t1\t".to_owned());
    assert_eq!(written.normalized(), offer);
    let mut blank = offer.clone();
    blank.contract = Some(" \t ".to_owned());
    assert_eq!(blank.normalized().contract, None);
}

#[test]
fn an_encoders_facts_are_its_class_and_what_its_offer_states() {
    let mut reads = meeter("rt-b");
    reads.offer.references = true;
    let encoders = [
        pusher("rt-a", "c1"),
        silent("rt-a").form(EncodeHandoff::Push).on("c1"),
        reads,
        silent("rt-a"),
    ];
    let classes = derive(&encoders, &[taker("rt-a", "c1"), meeter("rt-b")]);
    assert_eq!(classes.encoders(), [1, 0, 2, 0]);
    let of = |class, handoff, references| EncoderFacts {
        class,
        handoff,
        references,
    };
    let offers = || encoders.iter().map(|worker| &worker.offer);
    let facts: Vec<EncoderFacts> = classes.encoder_facts(offers());
    let stated = [
        of(1, EncodeHandoff::Push, false),
        of(0, EncodeHandoff::Push, false),
        of(2, EncodeHandoff::Rendezvous, true),
        of(0, EncodeHandoff::None, false),
    ];
    assert_eq!(facts, stated);

    let late = pusher("rt-a", "c1");
    let facts: Vec<EncoderFacts> = classes.encoder_facts(offers().chain([&late.offer]));
    assert_eq!(facts[..4], stated);
    assert_eq!(facts[4], of(0, EncodeHandoff::Push, false));

    let facts: Vec<EncoderFacts> = EncodeClasses::default().encoder_facts(offers());
    let unclassed = stated.map(|fact| EncoderFacts { class: 0, ..fact });
    assert_eq!(facts, unclassed);
}

#[test]
fn read_tracks_reachable_overload_only_classes_in_one_pass_without_extra_reads() {
    use std::cell::Cell;

    use crate::engine::view::{Candidate, Role, WorkerId};

    let encoder = |at: u32, overloaded: bool| {
        let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
        row.health.overloaded = overloaded;
        row
    };
    let fact = |class: u32| EncoderFacts {
        class,
        handoff: EncodeHandoff::Push,
        references: false,
    };

    let classify = |row: &Candidate, can_record: bool| {
        if row.health.overloaded {
            if can_record {
                EncoderOpen::OverloadedReady
            } else {
                EncoderOpen::Rejected
            }
        } else {
            EncoderOpen::Open
        }
    };

    let mut classes = EncoderClasses::default();
    let encoders = [
        encoder(0, false),
        encoder(1, true),
        encoder(2, false),
        encoder(3, true),
    ];
    let facts = [fact(1), fact(2), fact(3), fact(4)];
    let open_asks = Cell::new(0u32);
    let any = classes.read(
        &encoders,
        &facts,
        Some(&[0]),
        DeferredPlan::none(),
        |_, _, _| true,
        |row, can_record| {
            open_asks.set(open_asks.get() + 1);
            classify(row, can_record)
        },
    );
    assert!(any);
    assert_eq!(
        open_asks.get(),
        1,
        "only the reached encoder at place 0 is filtered on the fast path"
    );
    assert_eq!(classes.opened(), [0]);
    assert!(classes.overloaded().is_empty());
    assert!(!classes.can_widen());
    assert!(
        classes.over.words.is_empty(),
        "overloaded bitset is untouched when no reached encoder is overloaded"
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "non-overloaded hot path must perform 0 deferred setup writes"
    );
    for class in 1..=4 {
        assert!(
            classes.serves(class),
            "membership still records class {class}"
        );
    }

    let encoders = [
        encoder(0, false),
        encoder(1, true),
        encoder(2, false),
        encoder(3, true),
    ];
    let facts = [fact(1), fact(1), fact(2), fact(2)];
    open_asks.set(0);
    classes.read(
        &encoders,
        &facts,
        Some(&[1, 3]),
        DeferredPlan::none(),
        |_, _, _| true,
        |row, can_record| {
            open_asks.set(open_asks.get() + 1);
            classify(row, can_record)
        },
    );
    assert_eq!(open_asks.get(), 2);
    assert!(classes.opened().is_empty());
    assert_eq!(classes.overloaded(), [1, 3]);
    assert!(
        classes.can_widen(),
        "unreached open encoders must not mask reached overload-only classes"
    );

    let encoders = [encoder(0, true), encoder(1, false), encoder(2, true)];
    let facts = [fact(1), fact(1), fact(1)];
    open_asks.set(0);
    let lifted_asks = Cell::new(0u32);
    classes.read(
        &encoders,
        &facts,
        Some(&[0, 1, 2]),
        DeferredPlan::none(),
        |_, _, _| true,
        |row, can_record| {
            open_asks.set(open_asks.get() + 1);
            if row.health.overloaded && can_record {
                lifted_asks.set(lifted_asks.get() + 1);
            }
            classify(row, can_record)
        },
    );
    assert_eq!(open_asks.get(), 3);
    assert_eq!(
        lifted_asks.get(),
        1,
        "only encoder 0 (seen before class 1 opened) can record overload; encoder 2 sees can_record=false"
    );
    assert_eq!(classes.opened(), [1]);
    assert_eq!(classes.overloaded(), [0]);
    assert!(
        !classes.can_widen(),
        "overloaded class seen before an open encoder of the same class cannot widen"
    );
    assert!(
        !classes.note_over_match(1),
        "class opened after an overloaded peer is removed from overload-only bits"
    );

    let big_encoders: Vec<_> = (0u32..130).map(|at| encoder(at, at > 0)).collect();
    let big_facts: Vec<_> = (0..130).map(|_| fact(1)).collect();
    open_asks.set(0);
    lifted_asks.set(0);
    classes.read(
        &big_encoders,
        &big_facts,
        Some(&[0, 1]),
        DeferredPlan::none(),
        |_, _, _| true,
        |row, can_record| {
            open_asks.set(open_asks.get() + 1);
            if row.health.overloaded && can_record {
                lifted_asks.set(lifted_asks.get() + 1);
            }
            classify(row, can_record)
        },
    );
    assert_eq!(open_asks.get(), 2);
    assert_eq!(
        lifted_asks.get(),
        0,
        "overloaded peer of already-open dense class receives can_record_over=false"
    );
    assert_eq!(classes.opened(), [0]);
    assert!(classes.overloaded().is_empty());
    assert!(!classes.can_widen());

    let far_encoders = [encoder(0, true), encoder(1, false)];
    classes.read(
        &far_encoders,
        &[fact(u32::MAX), fact(u32::MAX)],
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.can_widen());
    classes.read(
        &far_encoders,
        &[fact(u32::MAX - 1), fact(u32::MAX)],
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(classes.can_widen());
    assert!(classes.note_over_match(u32::MAX - 1));
    assert!(!classes.note_over_match(u32::MAX));
    classes.read(
        &[encoder(0, false)],
        &[fact(1)],
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(
        !classes.can_widen(),
        "stale far_over must not survive next read"
    );
}

#[test]
fn sparse_overloaded_peers_sharing_open_class_avoid_duplicate_entries_and_scans() {
    use std::cell::Cell;

    use crate::engine::view::{Candidate, Role, WorkerId};

    let encoder = |at: u32, overloaded: bool| {
        let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
        row.health.overloaded = overloaded;
        row
    };
    let fact = |class: u32| EncoderFacts {
        class,
        handoff: EncodeHandoff::Push,
        references: false,
    };
    let lifted_asks = Cell::new(0u32);
    let classify = |row: &Candidate, can_record: bool| {
        if row.health.overloaded {
            if can_record {
                lifted_asks.set(lifted_asks.get() + 1);
                EncoderOpen::OverloadedReady
            } else {
                EncoderOpen::Rejected
            }
        } else {
            EncoderOpen::Open
        }
    };

    let peers = 64u32;
    let mut classes = EncoderClasses::default();
    let encoders: Vec<_> = (0..=peers).map(|at| encoder(at, at > 0)).collect();
    let facts: Vec<_> = (0..=peers).map(|_| fact(u32::MAX)).collect();
    let any = classes.read(
        &encoders,
        &facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(any);
    assert_eq!(
        lifted_asks.get(),
        0,
        "sparse overloaded peers sharing an already-open class must receive can_record_over=false"
    );
    assert!(!classes.can_widen());
    assert_eq!(classes.opened(), [0]);
    assert!(
        classes.far_over.is_empty(),
        "sparse overloaded peers sharing an open class must not push N entries into far_over"
    );
    assert_eq!(classes.far_open, [u32::MAX]);
    assert!(
        classes.overloaded().is_empty(),
        "already-open sparse class is not queued for widening"
    );

    let reverse: Vec<_> = (0..=peers).map(|at| encoder(at, at < peers)).collect();
    classes.read(
        &reverse,
        &facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.can_widen());
    assert_eq!(classes.opened(), [peers]);
    assert!(
        classes.far_over.is_empty(),
        "sparse overloaded peers seen before an open peer must not populate far_over in read"
    );
    assert_eq!(classes.far_open, [u32::MAX]);

    let disjoint_facts: Vec<_> = (0..=peers)
        .map(|at| fact(if at == 0 { u32::MAX } else { u32::MAX - 1 }))
        .collect();
    classes.read(
        &encoders,
        &disjoint_facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(classes.can_widen());
    assert!(classes.far_over.is_empty());
    assert!(classes.widen_overloaded(&encoders, |_, _| panic!("verified skips tail")));
    assert_eq!(
        classes.far_over,
        [u32::MAX - 1],
        "widen_overloaded deduplicates sparse overloaded classes"
    );
    assert!(classes.serves_widened(u32::MAX));
    assert!(classes.serves_widened(u32::MAX - 1));
    assert_eq!(classes.overloaded().len(), peers as usize);

    let all_over: Vec<_> = (0..peers).map(|at| encoder(at, true)).collect();
    let all_facts: Vec<_> = (0..peers).map(|_| fact(u32::MAX)).collect();
    classes.read(
        &all_over,
        &all_facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.any_open());
    assert!(classes.read_lifted(&all_over, |_, _| panic!("verified skips tail")));
    assert_eq!(classes.opened().len(), peers as usize);
    assert_eq!(classes.far_open, [u32::MAX]);
}

#[test]
fn admits_matched_deferred_checks_only_matched_classes() {
    use std::cell::{Cell, RefCell};

    use crate::engine::view::{Candidate, Role, WorkerId};

    let encoder = |at: u32, overloaded: bool| {
        let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
        row.health.overloaded = overloaded;
        row
    };
    let fact = |class: u32| EncoderFacts {
        class,
        handoff: EncodeHandoff::Push,
        references: false,
    };
    let derive_offers = |tags: &[&str]| -> (EncodeClasses, Vec<EncoderFacts>) {
        let offers: Vec<EncodeOffer> = tags
            .iter()
            .map(|tag| EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: true,
                connector: Some((*tag).to_owned()),
                ..EncodeOffer::default()
            })
            .collect();
        let derived = EncodeClasses::derive(
            offers.iter().map(|o| EncodeMember::of("r", o)),
            std::iter::empty(),
        );
        let facts: Vec<EncoderFacts> = derived.encoder_facts(&offers);
        (derived, facts)
    };
    let classify = |row: &Candidate, can_record: bool| {
        if !row.health.overloaded {
            EncoderOpen::Open
        } else if can_record {
            EncoderOpen::OverloadedDeferred(1)
        } else {
            EncoderOpen::Rejected
        }
    };

    const UNRELATED: u32 = 64;
    let mut tags: Vec<String> = Vec::with_capacity((UNRELATED + 2) as usize);
    tags.push("open".to_owned());
    for i in 0..UNRELATED {
        tags.push(format!("u{i}"));
    }
    tags.push("matched".to_owned());
    let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
    let (derived, derived_facts) = derive_offers(&tag_refs);
    let matched = derived_facts.last().expect("matched").class;

    let mut classes = EncoderClasses::default();
    let open_only = [encoder(0, false)];
    let open_facts = [fact(1)];
    classes.read(
        &open_only,
        &open_facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "read with no overloaded encoders must perform 0 deferred setup writes"
    );

    let encoders: Vec<_> = (0..=UNRELATED + 1).map(|at| encoder(at, at > 0)).collect();
    classes.read(
        &encoders,
        &derived_facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        |row, can_record| {
            if !row.health.overloaded {
                EncoderOpen::Open
            } else if can_record {
                EncoderOpen::OverloadedReady
            } else {
                EncoderOpen::Rejected
            }
        },
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "read with only verified overloaded encoders must perform 0 deferred setup writes"
    );

    classes.read(
        &encoders,
        &derived_facts,
        None,
        DeferredPlan::all(Some(&derived)),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "dense derived contiguous read reuses overloaded records directly with 0 deferred setup writes"
    );
    assert!(!classes.note_over_match(matched));
    let tail_asks = Cell::new(0u32);
    assert!(
        classes.admits_matched_deferred(&encoders, Some(&derived), true, |row, skip| {
            assert_eq!(row.position, UNRELATED + 1);
            assert_eq!(skip, 1);
            tail_asks.set(tail_asks.get() + 1);
            true
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "admits_matched_deferred must visit only matched class directly, not {UNRELATED} unrelated classes"
    );

    let mut sparse_facts = Vec::with_capacity(encoders.len());
    sparse_facts.push(fact(1));
    for i in 0..UNRELATED {
        sparse_facts.push(fact(u32::MAX - UNRELATED + i));
    }
    sparse_facts.push(fact(u32::MAX));
    classes.read(
        &encoders,
        &sparse_facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(u32::MAX));
    tail_asks.set(0);
    assert!(
        !classes.admits_matched_deferred(&encoders, None, true, |row, _| {
            assert_eq!(row.position, UNRELATED + 1);
            tail_asks.set(tail_asks.get() + 1);
            false
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "sparse deferred lookup without EncodeClasses must visit only matched class"
    );

    let mut multi_sparse_encoders = encoders.clone();
    multi_sparse_encoders.push(encoder(UNRELATED + 2, true));
    let mut multi_sparse_facts = sparse_facts.clone();
    multi_sparse_facts.push(fact(u32::MAX));
    classes.read(
        &multi_sparse_encoders,
        &multi_sparse_facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(u32::MAX));
    assert!(!classes.note_over_match(u32::MAX - 1));
    let sparse_seen = RefCell::new(Vec::new());
    assert!(
        classes.admits_matched_deferred(&multi_sparse_encoders, None, true, |row, _| {
            sparse_seen.borrow_mut().push(row.position);
            row.position == UNRELATED + 1
        })
    );
    assert_eq!(*sparse_seen.borrow(), vec![UNRELATED + 1]);
    assert_eq!(classes.deferred_visits(), 1);
    sparse_seen.borrow_mut().clear();
    assert!(
        classes.admits_matched_deferred(&multi_sparse_encoders, None, true, |row, _| {
            sparse_seen.borrow_mut().push(row.position);
            row.position == UNRELATED + 2
        })
    );
    assert_eq!(*sparse_seen.borrow(), vec![UNRELATED + 1, UNRELATED + 2]);
    assert_eq!(classes.deferred_visits(), 2);
    sparse_seen.borrow_mut().clear();
    assert!(
        classes.admits_matched_deferred(&multi_sparse_encoders, None, true, |row, _| {
            sparse_seen.borrow_mut().push(row.position);
            row.position == UNRELATED
        })
    );
    assert_eq!(
        *sparse_seen.borrow(),
        vec![UNRELATED + 1, UNRELATED + 2, UNRELATED]
    );
    assert_eq!(classes.deferred_visits(), 3);
    assert!(classes.widen_overloaded(&multi_sparse_encoders, |_, _| true));
    assert!(
        !classes.admits_matched_deferred(&multi_sparse_encoders, None, true, |_, _| {
            panic!("widen clears deferred queue even for sparse classes")
        })
    );
    assert_eq!(classes.deferred_visits(), 0);

    tags.push("matched".to_owned());
    tags.push("matched".to_owned());
    let multi_tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
    let (multi_derived, multi_facts) = derive_offers(&multi_tag_refs);
    let matched = multi_facts.last().expect("matched").class;
    let encoders: Vec<_> = (0..=UNRELATED + 3).map(|at| encoder(at, at > 0)).collect();
    classes.read(
        &encoders,
        &multi_facts,
        None,
        DeferredPlan::all(Some(&multi_derived)),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(matched));
    tail_asks.set(0);
    assert!(
        classes.admits_matched_deferred(&encoders, Some(&multi_derived), true, |row, _| {
            assert_eq!(row.position, UNRELATED + 1);
            tail_asks.set(tail_asks.get() + 1);
            true
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "within a matched class, admits_matched_deferred stops at the first opening encoder"
    );

    tail_asks.set(0);
    assert!(
        classes.admits_matched_deferred(&encoders, Some(&multi_derived), true, |row, _| {
            tail_asks.set(tail_asks.get() + 1);
            row.position == UNRELATED + 2
        })
    );
    assert_eq!(tail_asks.get(), 2);
    assert_eq!(classes.deferred_visits(), 2);

    tail_asks.set(0);
    assert!(
        !classes.admits_matched_deferred(&encoders, Some(&multi_derived), true, |_, _| {
            tail_asks.set(tail_asks.get() + 1);
            false
        })
    );
    assert_eq!(tail_asks.get(), 3);
    assert_eq!(
        classes.deferred_visits(),
        3,
        "rejecting all 3 encoders in matched class must not visit any of the {UNRELATED} unrelated classes"
    );

    assert!(classes.widen_overloaded(&encoders, |_, _| true));
    assert!(
        !classes.admits_matched_deferred(&encoders, Some(&multi_derived), true, |_, _| {
            panic!("widen clears queue")
        })
    );
    assert_eq!(classes.deferred_visits(), 0);

    let mut inter_tags: Vec<String> = Vec::with_capacity((UNRELATED + 5) as usize);
    inter_tags.push("open".to_owned());
    for i in 0..UNRELATED {
        inter_tags.push(format!("u{i}"));
    }
    inter_tags.push("a".to_owned());
    inter_tags.push("b".to_owned());
    inter_tags.push("a".to_owned());
    inter_tags.push("b".to_owned());
    let inter_refs: Vec<&str> = inter_tags.iter().map(String::as_str).collect();
    let (inter_derived, inter_facts) = derive_offers(&inter_refs);
    let class_a = inter_facts[(UNRELATED + 1) as usize].class;
    let class_b = inter_facts[(UNRELATED + 2) as usize].class;
    let inter_encoders: Vec<_> = (0..=UNRELATED + 4).map(|at| encoder(at, at > 0)).collect();
    classes.read(
        &inter_encoders,
        &inter_facts,
        None,
        DeferredPlan::all(Some(&inter_derived)),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(class_b));
    assert!(!classes.note_over_match(class_a));
    let seen = RefCell::new(Vec::new());
    assert!(!classes.admits_matched_deferred(
        &inter_encoders,
        Some(&inter_derived),
        true,
        |row, _| {
            seen.borrow_mut().push(row.position);
            false
        }
    ));
    assert_eq!(
        *seen.borrow(),
        vec![UNRELATED + 2, UNRELATED + 4, UNRELATED + 1, UNRELATED + 3],
        "row-wise lookup visits only matched classes' lists without touching unrelated classes"
    );
    assert_eq!(classes.deferred_visits(), 4);

    classes.read(
        &inter_encoders,
        &inter_facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(class_b));
    assert!(!classes.note_over_match(class_a));
    seen.borrow_mut().clear();
    assert!(
        !classes.admits_matched_deferred(&inter_encoders, None, true, |row, _| {
            seen.borrow_mut().push(row.position);
            false
        })
    );
    assert_eq!(
        *seen.borrow(),
        vec![UNRELATED + 2, UNRELATED + 4, UNRELATED + 1, UNRELATED + 3],
        "dense lookup without EncodeClasses visits only matched classes' direct chains"
    );
    assert_eq!(
        classes.deferred_visits(),
        4,
        "direct dense chains visit only matched entries without scanning unrelated classes"
    );

    seen.borrow_mut().clear();
    assert!(classes.admits_matched_deferred(
        &inter_encoders,
        Some(&inter_derived),
        false,
        |row, _| {
            seen.borrow_mut().push(row.position);
            row.position == UNRELATED + 2
        }
    ));
    assert_eq!(
        *seen.borrow(),
        (1..=UNRELATED + 2).collect::<Vec<_>>(),
        "non-row-wise lookup visits every non-open overloaded encoder in ascending order like widen_overloaded"
    );

    classes.reserve_over_classes(256);
    let surplus = classes.over_classes_capacity();
    assert!(surplus >= 256);
    classes.read(
        &inter_encoders,
        &inter_facts,
        None,
        DeferredPlan::all(Some(&inter_derived)),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(class_b));
    assert!(!classes.note_over_match(class_a));
    seen.borrow_mut().clear();
    assert!(classes.admits_matched_deferred(
        &inter_encoders,
        Some(&inter_derived),
        true,
        |row, _| {
            seen.borrow_mut().push(row.position);
            row.position == UNRELATED + 4
        }
    ));
    assert_eq!(*seen.borrow(), vec![UNRELATED + 2, UNRELATED + 4]);
    assert_eq!(classes.deferred_visits(), 2);
    assert_eq!(
        classes.over_classes_capacity(),
        surplus,
        "repeated reads must reuse reserved over_classes capacity rather than rebuilding"
    );

    let (mixed_derived, mixed_facts) = derive_offers(&["m0", "m1", "m2"]);
    let mixed = [encoder(0, true), encoder(1, true), encoder(2, true)];
    classes.read(
        &mixed,
        &mixed_facts,
        None,
        DeferredPlan::all(Some(&mixed_derived)),
        |_, _, _| true,
        |row, _| {
            if row.position == 0 {
                EncoderOpen::OverloadedReady
            } else {
                EncoderOpen::OverloadedDeferred(1)
            }
        },
    );
    assert!(!classes.note_over_match(mixed_facts[0].class));
    assert!(
        classes.admits_matched_deferred(&mixed, Some(&mixed_derived), true, |_, _| {
            panic!("OverloadedReady entry skips open_tail")
        })
    );
    assert_eq!(classes.deferred_visits(), 1);
    assert!(classes.read_lifted(&mixed, |_, _| true));
    assert!(
        !classes.admits_matched_deferred(&mixed, Some(&mixed_derived), true, |_, _| {
            panic!("read_lifted clears queue")
        })
    );
    assert_eq!(classes.deferred_visits(), 0);
}

#[test]
fn admits_matched_deferred_probes_only_matched_class_under_alternating_places() {
    use std::cell::Cell;

    use crate::engine::view::{Candidate, Role, WorkerId};

    let encoder = |at: u32, overloaded: bool| {
        let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
        row.health.overloaded = overloaded;
        row
    };
    const PAIRS: u32 = 64;
    let total = 2 * PAIRS + 2;
    let mut offers: Vec<EncodeOffer> = Vec::with_capacity(total as usize);
    let push_offer = |tag: String| EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: true,
        connector: Some(tag),
        ..EncodeOffer::default()
    };
    offers.push(push_offer("open".to_owned()));
    for pos in 1..total {
        if pos % 2 == 1 {
            offers.push(push_offer("target-a".to_owned()));
        } else {
            offers.push(push_offer(format!("u{pos}")));
        }
    }
    let derived = EncodeClasses::derive(
        offers.iter().map(|o| EncodeMember::of("r", o)),
        std::iter::empty(),
    );
    let facts: Vec<EncoderFacts> = derived.encoder_facts(&offers);
    let target_a = facts[1].class;
    let last_a = total - 1;
    assert_eq!(facts[last_a as usize].class, target_a);

    let encoders: Vec<_> = (0..total).map(|at| encoder(at, at > 0)).collect();
    let mut places: Vec<u32> = Vec::with_capacity((PAIRS + 2) as usize);
    places.push(0);
    for pos in (2..last_a).step_by(2) {
        places.push(pos);
    }
    places.push(last_a);

    let mut classes = EncoderClasses::default();
    let classify = |row: &Candidate, can_record: bool| {
        if !row.health.overloaded {
            EncoderOpen::Open
        } else if can_record {
            EncoderOpen::OverloadedDeferred(1)
        } else {
            EncoderOpen::Rejected
        }
    };
    classes.read(
        &encoders,
        &facts,
        Some(&places),
        DeferredPlan::for_pass(Some(&derived), &[target_a], None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "single reachable class target_a stays in single_run with 0 setup writes"
    );
    assert_eq!(classes.deferred_setup_probes(), 0);
    assert!(!classes.note_over_match(target_a));
    let tail_asks = Cell::new(0u32);
    assert!(
        classes.admits_matched_deferred(&encoders, Some(&derived), true, |row, _| {
            assert_eq!(row.position, last_a);
            tail_asks.set(tail_asks.get() + 1);
            true
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "alternating places jumps directly to the sole eligible encoder of target_a in 1 probe"
    );

    let mut gapped_places: Vec<u32> = vec![0, 2];
    for pos in (6..last_a).step_by(4) {
        gapped_places.push(pos);
    }
    gapped_places.push(last_a);
    let mut gapped_offers = offers.clone();
    gapped_offers.push(push_offer("tail-gap".to_owned()));
    let gapped_derived = EncodeClasses::derive(
        gapped_offers.iter().map(|o| EncodeMember::of("r", o)),
        std::iter::empty(),
    );
    let gapped_facts: Vec<EncoderFacts> = gapped_derived.encoder_facts(&gapped_offers);
    let gapped_target = gapped_facts[1].class;
    let mut gapped_encoders = encoders.clone();
    gapped_encoders.push(encoder(total, true));
    gapped_places.push(total);
    classes.read(
        &gapped_encoders,
        &gapped_facts,
        Some(&gapped_places),
        DeferredPlan::all(Some(&gapped_derived)),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(gapped_target));
    tail_asks.set(0);
    assert!(classes.admits_matched_deferred(
        &gapped_encoders,
        Some(&gapped_derived),
        true,
        |row, _| {
            assert_eq!(row.position, last_a);
            tail_asks.set(tail_asks.get() + 1);
            true
        }
    ));
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "gapped places with EncodeClasses must visit only the sole eligible encoder directly"
    );

    classes.read(
        &gapped_encoders,
        &gapped_facts,
        Some(&gapped_places),
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(gapped_target));
    tail_asks.set(0);
    assert!(
        classes.admits_matched_deferred(&gapped_encoders, None, true, |row, _| {
            assert_eq!(row.position, last_a);
            tail_asks.set(tail_asks.get() + 1);
            true
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "gapped places without EncodeClasses must visit only the sole eligible encoder directly"
    );

    classes.read(
        &gapped_encoders,
        &gapped_facts,
        None,
        DeferredPlan::all(Some(&gapped_derived)),
        |_, _, _| true,
        |row, can_record| {
            if row.position == 0 {
                EncoderOpen::Open
            } else if row.position % 2 == 1 && row.position < last_a {
                EncoderOpen::Rejected
            } else if can_record {
                EncoderOpen::OverloadedDeferred(1)
            } else {
                EncoderOpen::Rejected
            }
        },
    );
    assert!(!classes.note_over_match(gapped_target));
    tail_asks.set(0);
    assert!(classes.admits_matched_deferred(
        &gapped_encoders,
        Some(&gapped_derived),
        true,
        |row, _| {
            assert_eq!(row.position, last_a);
            tail_asks.set(tail_asks.get() + 1);
            true
        }
    ));
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "rejected positions with places=None and EncodeClasses must still resolve in 1 probe"
    );

    let narrow = [0, last_a];
    classes.read(
        &encoders,
        &facts,
        Some(&narrow),
        DeferredPlan::all(Some(&derived)),
        |_, _, _| true,
        classify,
    );
    assert!(!classes.note_over_match(target_a));
    tail_asks.set(0);
    assert!(
        classes.admits_matched_deferred(&encoders, Some(&derived), true, |row, _| {
            assert_eq!(row.position, last_a);
            tail_asks.set(tail_asks.get() + 1);
            true
        })
    );
    assert_eq!(tail_asks.get(), 1);
    assert_eq!(
        classes.deferred_visits(),
        1,
        "narrow places resolves the sole eligible encoder in 1 probe"
    );
}

#[test]
fn interleaved_sparse_classes_visit_only_their_own_entries() {
    use std::cell::Cell;

    use crate::engine::view::{Candidate, Role, WorkerId};

    const CLASSES: u32 = 32;
    let total = 2 * CLASSES + 1;
    let encoders: Vec<Candidate> = (0..total)
        .map(|at| {
            let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
            row.health.overloaded = at > 0;
            row
        })
        .collect();
    let base = u32::MAX - CLASSES;
    let mut facts = Vec::with_capacity(total as usize);
    facts.push(EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Push,
        references: false,
    });
    for _ in 0..2 {
        for i in 0..CLASSES {
            facts.push(EncoderFacts {
                class: base + i,
                handoff: EncodeHandoff::Push,
                references: false,
            });
        }
    }

    let classify = |row: &Candidate, can_record: bool| {
        if !row.health.overloaded {
            EncoderOpen::Open
        } else if can_record {
            EncoderOpen::OverloadedDeferred(1)
        } else {
            EncoderOpen::Rejected
        }
    };

    let mut classes = EncoderClasses::default();
    classes.read(
        &encoders,
        &facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "untracked read must perform 0 sparse chain setup writes"
    );

    classes.read(
        &encoders,
        &facts,
        None,
        DeferredPlan::for_pass(None, &[1], None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        classes.deferred_setup_writes(),
        0,
        "unreachable sparse classes must perform 0 sparse chain setup writes"
    );

    classes.read(
        &encoders,
        &facts,
        None,
        DeferredPlan::all(None),
        |_, _, _| true,
        classify,
    );
    for i in 0..CLASSES {
        assert!(!classes.note_over_match(base + i));
    }
    let tail_asks = Cell::new(0u32);
    assert!(
        !classes.admits_matched_deferred(&encoders, None, true, |_, _| {
            tail_asks.set(tail_asks.get() + 1);
            false
        })
    );
    assert_eq!(tail_asks.get(), 2 * CLASSES);
    assert_eq!(
        classes.deferred_visits(),
        (2 * CLASSES) as usize,
        "interleaved sparse classes must visit only their own 2*N entries, never N*(N+1)"
    );
}

#[test]
fn prefill_reachability_skips_unrelated_classes_even_before_open_encoder() {
    use crate::engine::view::{Candidate, Role, WorkerId};

    let derived = derive(
        &[pusher("rt-a", "c1"), pusher("rt-a", "c2")],
        &[taker("rt-a", "c1"), taker("rt-a", "c1")],
    );
    assert_eq!(derived.prefill_bits(), &[1u64 << 1]);
    assert_eq!(derived.bytes(), 2 * 4 + 2 * 4 + 2 * 4 + 2 * 4 + 2 + 8);

    const OVER: u32 = 64;
    let encoders: Vec<Candidate> = (0..=OVER)
        .map(|at| {
            let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
            row.health.overloaded = at < OVER;
            row
        })
        .collect();
    let sparse_facts: Vec<EncoderFacts> = (0..=OVER)
        .map(|at| EncoderFacts {
            class: if at == OVER { 1 } else { u32::MAX },
            handoff: EncodeHandoff::Push,
            references: false,
        })
        .collect();
    let mut state = EncoderClasses::default();
    state.read(
        &encoders,
        &sparse_facts,
        None,
        DeferredPlan::for_pass(None, &[1], None, encoders.len()),
        |_, _, _| true,
        |row, can_record| {
            if !row.health.overloaded {
                EncoderOpen::Open
            } else if can_record {
                EncoderOpen::OverloadedDeferred(1)
            } else {
                EncoderOpen::Rejected
            }
        },
    );
    assert_eq!(
        state.deferred_setup_writes(),
        0,
        "unreachable sparse encoders preceding the open encoder must perform 0 setup writes"
    );
}

#[test]
fn late_eligibility_gap_keeps_contiguous_prefix_without_rescanning_earlier_records() {
    use std::cell::Cell;

    use crate::engine::view::{Candidate, Role, WorkerId};

    const UNRELATED: u32 = 64;
    let push_offer = |tag: &str| EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: true,
        connector: Some(tag.to_owned()),
        ..EncodeOffer::default()
    };
    let take_offer = |tag: &str| EncodeOffer {
        handoff: EncodeHandoff::Push,
        consumer: true,
        connector: Some(tag.to_owned()),
        ..EncodeOffer::default()
    };
    let encoder = |at: u32, overloaded: bool| {
        let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
        row.health.overloaded = overloaded;
        row
    };
    let classify = |row: &Candidate, can_record: bool| {
        if !row.health.overloaded {
            EncoderOpen::Open
        } else if can_record {
            EncoderOpen::OverloadedDeferred(1)
        } else {
            EncoderOpen::Rejected
        }
    };

    // N deferred class-B encoders followed by an excluded class-A and an open class-A.
    let mut enc_offers: Vec<EncodeOffer> = (0..UNRELATED).map(|_| push_offer("b")).collect();
    enc_offers.push(push_offer("a"));
    enc_offers.push(push_offer("a"));
    let prefill_offers = [take_offer("a")];
    let derived = EncodeClasses::derive(
        enc_offers.iter().map(|o| EncodeMember::of("r", o)),
        prefill_offers.iter().map(|o| EncodeMember::of("r", o)),
    );
    let facts: Vec<EncoderFacts> = derived.encoder_facts(&enc_offers);
    let encoders: Vec<Candidate> = (0..UNRELATED + 2)
        .map(|at| encoder(at, at <= UNRELATED))
        .collect();
    let mut places: Vec<u32> = (0..UNRELATED).collect();
    places.push(UNRELATED + 1);

    let mut state = EncoderClasses::default();
    state.read(
        &encoders,
        &facts,
        Some(&places),
        DeferredPlan::for_pass(Some(&derived), derived.prefills(), None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        state.deferred_setup_probes(),
        0,
        "late exclusion must keep the contiguous prefix without rescanning {UNRELATED} earlier records"
    );
    assert_eq!(state.deferred_setup_writes(), 0);

    // Prefix has [over A, N x over B], then excluded A, then post-gap [over A, over D, open C].
    let mut diag_offers = Vec::with_capacity((UNRELATED + 5) as usize);
    diag_offers.push(push_offer("a"));
    for _ in 0..UNRELATED {
        diag_offers.push(push_offer("b"));
    }
    diag_offers.push(push_offer("a"));
    diag_offers.push(push_offer("a"));
    diag_offers.push(push_offer("d"));
    diag_offers.push(push_offer("c"));
    let diag_prefills = [take_offer("a"), take_offer("d")];
    let diag_derived = EncodeClasses::derive(
        diag_offers.iter().map(|o| EncodeMember::of("r", o)),
        diag_prefills.iter().map(|o| EncodeMember::of("r", o)),
    );
    let diag_facts: Vec<EncoderFacts> = diag_derived.encoder_facts(&diag_offers);
    let class_a = diag_facts[0].class;
    let class_d = diag_facts[(UNRELATED + 3) as usize].class;
    let open_c = UNRELATED + 4;
    let diag_encoders: Vec<Candidate> = (0..=open_c).map(|at| encoder(at, at != open_c)).collect();
    let mut diag_places: Vec<u32> = (0..=UNRELATED).collect();
    diag_places.extend([UNRELATED + 2, UNRELATED + 3, open_c]);

    state.read(
        &diag_encoders,
        &diag_facts,
        Some(&diag_places),
        DeferredPlan::for_pass(
            Some(&diag_derived),
            diag_derived.prefills(),
            None,
            diag_encoders.len(),
        ),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        state.deferred_setup_probes(),
        0,
        "late exclusion before diagnosis must not rescan {UNRELATED} prefix records"
    );
    assert_eq!(
        state.deferred_setup_writes(),
        1,
        "only the second post-gap reachable class writes to dense_heads"
    );
    assert!(!state.note_over_match(class_a));
    assert!(!state.note_over_match(class_d));
    let seen = Cell::new(0u32);
    assert!(
        state.admits_matched_deferred(&diag_encoders, Some(&diag_derived), true, |row, _| {
            seen.set(seen.get() + 1);
            row.position == UNRELATED + 3
        })
    );
    assert_eq!(seen.get(), 3);
    assert_eq!(
        state.deferred_visits(),
        3,
        "prefix position 0 plus post-gap A and D resolve in 3 visits without touching {UNRELATED} B records"
    );
}

#[test]
fn no_derivation_repeated_prefill_classes_do_not_collapse_to_all() {
    use crate::engine::view::{Candidate, Role, WorkerId};

    const OVER: u32 = 64;
    let encoders: Vec<Candidate> = (0..=OVER)
        .map(|at| {
            let mut row = Candidate::ready(at, WorkerId(u64::from(at) + 1), Role::Encode);
            row.health.overloaded = at < OVER;
            row
        })
        .collect();
    let classify = |row: &Candidate, can_record: bool| {
        if !row.health.overloaded {
            EncoderOpen::Open
        } else if can_record {
            EncoderOpen::OverloadedDeferred(1)
        } else {
            EncoderOpen::Rejected
        }
    };

    let dense_facts: Vec<EncoderFacts> = (0..=OVER)
        .map(|at| EncoderFacts {
            class: if at == OVER { 1 } else { 2 },
            handoff: EncodeHandoff::Push,
            references: false,
        })
        .collect();
    let mut state = EncoderClasses::default();
    state.read(
        &encoders,
        &dense_facts,
        None,
        DeferredPlan::for_pass(None, &[1, 1, 1], None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        state.deferred_setup_writes(),
        0,
        "no-derivation [1, 1, 1] must not collapse to All and index unrelated dense class 2"
    );

    let sparse_facts: Vec<EncoderFacts> = (0..=OVER)
        .map(|at| EncoderFacts {
            class: if at == OVER { 1 } else { u32::MAX },
            handoff: EncodeHandoff::Push,
            references: false,
        })
        .collect();
    state.read(
        &encoders,
        &sparse_facts,
        None,
        DeferredPlan::for_pass(None, &[1, 1, 1], None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        state.deferred_setup_writes(),
        0,
        "no-derivation [1, 1, 1] must not collapse to All and link unrelated sparse class u32::MAX"
    );

    let multi_dense_facts: Vec<EncoderFacts> = (0..=OVER)
        .map(|at| EncoderFacts {
            class: if at == OVER { 1 } else { 4 + (at % 2) },
            handoff: EncodeHandoff::Push,
            references: false,
        })
        .collect();
    state.read(
        &encoders,
        &multi_dense_facts,
        None,
        DeferredPlan::for_pass(None, &[1, 2, 3, 1, 2, 3], None, encoders.len()),
        |_, _, _| true,
        classify,
    );
    assert_eq!(
        state.deferred_setup_writes(),
        0,
        "no-derivation 3+ distinct dense prefill classes must skip unrelated overloaded classes"
    );

    let all_open_encoders = [
        Candidate::ready(0, WorkerId(1), Role::Encode),
        Candidate::ready(1, WorkerId(2), Role::Encode),
        Candidate::ready(2, WorkerId(3), Role::Encode),
    ];
    let all_open_facts = [
        EncoderFacts {
            class: 1,
            handoff: EncodeHandoff::Push,
            references: false,
        },
        EncoderFacts {
            class: 200,
            handoff: EncodeHandoff::Push,
            references: false,
        },
        EncoderFacts {
            class: u32::MAX,
            handoff: EncodeHandoff::Push,
            references: false,
        },
    ];
    let mut open_state = EncoderClasses::default();
    open_state.read(
        &all_open_encoders,
        &all_open_facts,
        None,
        DeferredPlan::none(),
        |_, _, _| true,
        |_, _| EncoderOpen::Open,
    );
    for case in [
        &[][..],
        &[0][..],
        &[1, 0][..],
        &[1, 1, 1][..],
        &[1, 200, 1][..],
        &[1, 200, u32::MAX][..],
        &[1, 2, 200][..],
    ] {
        let plan = DeferredPlan::for_pass(None, case, None, all_open_encoders.len());
        assert_eq!(
            plan.all_open(&open_state),
            Some(open_state.every_open(case)),
            "all_open must match every_open for {case:?}"
        );
    }
    let many_sparse = [
        u32::MAX - 4,
        u32::MAX - 3,
        u32::MAX - 2,
        u32::MAX - 1,
        u32::MAX,
    ];
    let overflow_plan = DeferredPlan::for_pass(None, &many_sparse, None, all_open_encoders.len());
    assert_eq!(overflow_plan.all_open(&open_state), None);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "EncodePool::classes")]
fn read_debug_asserts_same_derivation_contract_with_facts() {
    use crate::engine::view::{Candidate, Role, WorkerId};

    let offers = [
        EncodeOffer {
            handoff: EncodeHandoff::Push,
            producer: true,
            connector: Some("a".to_owned()),
            ..EncodeOffer::default()
        },
        EncodeOffer {
            handoff: EncodeHandoff::Push,
            producer: true,
            connector: Some("b".to_owned()),
            ..EncodeOffer::default()
        },
    ];
    let derived = EncodeClasses::derive(
        offers.iter().map(|o| EncodeMember::of("r", o)),
        std::iter::empty(),
    );
    let mut facts: Vec<EncoderFacts> = derived.encoder_facts(&offers);
    facts[1].class = 1;
    let encoders = [
        Candidate::ready(0, WorkerId(1), Role::Encode),
        Candidate::ready(1, WorkerId(2), Role::Encode),
    ];
    let mut state = EncoderClasses::default();
    state.read(
        &encoders,
        &facts,
        None,
        DeferredPlan::for_pass(Some(&derived), &[1], None, encoders.len()),
        |_, _, _| true,
        |_, _| EncoderOpen::Open,
    );
}

impl EncoderClasses {
    pub(in crate::engine::framework) fn queued_over_matches(&self) -> &[u32] {
        &self.far_over
    }

    pub(in crate::engine::framework) fn queued_over_capacity(&self) -> usize {
        self.far_over.capacity()
    }

    pub(in crate::engine::framework) fn over_classes_capacity(&self) -> usize {
        self.over_classes.capacity()
    }

    pub(in crate::engine::framework) fn reserve_over_classes(&mut self, additional: usize) {
        self.over_classes.reserve(additional);
    }

    pub(in crate::engine::framework) fn deferred_visits(&self) -> usize {
        self.deferred_visits
    }

    pub(in crate::engine::framework) fn deferred_setup_writes(&self) -> usize {
        self.deferred_setup_writes
    }

    pub(in crate::engine::framework) fn deferred_setup_probes(&self) -> usize {
        self.deferred_setup_probes
    }
}
