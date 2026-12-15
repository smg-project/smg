//! What a pair's decode decided again leaves in the decisions an engine
//! keeps under `explain.sample`.

use smg_worker::worker::{WorkerSpec, WorkerType};

use super::*;
use crate::{
    document::spec::DecodePick,
    engine::{PairAdmission, PairLists, PartnerClasses},
    tracking::lease::Side,
};

/// A pair's host that admits every worker.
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

/// A ready worker of `worker_type` at `url`, with no health checker.
fn ready(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type,
        ..WorkerSpec::new(url)
    })
    .health_config(no_health_check())
    .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// One prefill and two decodes as their caller publishes them.
struct Pair {
    decodes: [Arc<dyn Worker>; 2],
    published: [PublishedList; 2],
    classes: PartnerClasses,
}

impl Pair {
    fn new() -> Self {
        let prefill: Arc<[Arc<dyn Worker>]> =
            Arc::new([ready("grpc://prefill-0:9000".into(), WorkerType::Prefill)]);
        let decodes =
            [0, 1].map(|at| ready(format!("grpc://decode-{at}:9000"), WorkerType::Decode));
        let listed: Arc<[Arc<dyn Worker>]> = decodes.iter().cloned().collect();
        Self {
            decodes,
            published: [PublishedList::new(prefill), PublishedList::new(listed)],
            classes: PartnerClasses::number(2, [&[0_u32, 1][..]]),
        }
    }

    /// A request under `id` whose caller asks its decode again.
    fn asked<'a>(&'a self, id: &'a str) -> PlaceRequest<'a> {
        let [prefill, decode] = &self.published;
        let lists = PairLists {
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
        };
        PlaceRequest {
            decode_again: true,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists))
        }
    }

    /// The place in the decodes' list of `decode`.
    fn at(&self, decode: Option<&Arc<dyn Worker>>) -> usize {
        let decode = decode.expect("a pair's decode");
        let at = self
            .decodes
            .iter()
            .position(|listed| Arc::ptr_eq(listed, decode));
        at.expect("a decode of the list")
    }

    /// Places `request` on the first decode, then moves its decode to the
    /// second behind the prefill's send.
    fn moved(&self, engine: &'static InProcess, request: &PlaceRequest<'_>) {
        self.decodes[1].increment_load();
        let mut placement = engine.place(request).expect("a placement");
        assert_eq!(self.at(placement.decode.as_ref()), 0, "the lighter decode");
        placement.sent(Side::Prefill);
        self.decodes[1].decrement_load();
        self.decodes[0].increment_load();
        assert_eq!(placement.decode_again(request), Ok(()));
        assert_eq!(self.at(placement.decode.as_ref()), 1, "decided again");
        self.decodes[0].decrement_load();
    }
}

/// A document that picks a pair's decode after its prefill, by load, and
/// keeps every `sample`th decision.
fn after_prefill(sample: u32) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.explain.sample = sample;
    hosted(&document)
}

/// watch-it.md: a pair's second pick of its decode is never kept. The
/// record of the request stays its first decision, on the first decode.
#[test]
fn a_decode_decided_again_leaves_the_pairs_first_decision_kept() {
    let engine = after_prefill(1);
    let pair = Pair::new();
    pair.moved(engine, &pair.asked("moved"));
    let record = engine
        .explained(b"moved")
        .expect("the first decision is kept");
    let pick = record.decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    let decode = first.pair.map(|pair| pair.decode_id);
    let listed = worker_id(pair.decodes[0].as_ref());
    assert_eq!(decode, Some(listed), "the first decision's decode");
}

/// metrics.md: a decode decided again is not sampled, so it moves no count.
/// Under `sample: 2` the next pair's first decision is the second counted.
#[test]
fn a_decode_decided_again_moves_no_sample_count() {
    let engine = after_prefill(2);
    let pair = Pair::new();
    pair.moved(engine, &pair.asked("first"));
    drop(engine.place(&pair.asked("second")).expect("a placement"));
    assert_eq!(engine.explained(b"first"), None, "the first counted");
    assert!(
        engine.explained(b"second").is_some(),
        "the second counted is kept"
    );
}
