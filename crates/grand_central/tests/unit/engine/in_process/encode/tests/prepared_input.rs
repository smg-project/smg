//! An encode request whose encoders take a prepared input: the engine of a
//! host's own process reads each encoder's count of requests and its limit
//! of running requests off the worker object.

use super::*;
use crate::store::EncodeHandoff;

/// What an encoder of class 1 states under a prepared input.
const PREPARED: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::PreparedInput,
    references: false,
};

/// A ready encoder at `place` of a host's encoder list that holds `held`
/// requests, with `limit` as the limit of running requests its
/// registration states, where it states one.
fn encoder(place: usize, held: usize, limit: Option<u16>) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(url(2, place))
        .worker_type(WorkerType::Encode)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-a"))
        .health_config(no_health_check());
    if let Some(limit) = limit {
        made = made.label("max_running_requests", limit.to_string());
    }
    let worker = made.build();
    worker.set_status(WorkerStatus::Ready);
    for _ in 0..held {
        worker.increment_load();
    }
    Arc::new(worker)
}

/// One prefill, one decode and `encoders`, under a document whose encode
/// side places a key by its text.
fn host(encoders: Vec<Arc<dyn Worker>>) -> Host {
    let ring = PolicySpec::epd_presets("consistent_hashing", "power_of_two", "power_of_two");
    let spec = AppliedSpec::validate(&ring.expect("the presets")).expect("a valid document");
    let mut host = Host::under(spec, 1, 1, encoders.len());
    host.lists[2] = PublishedList::with_facts(encoders.into(), |_| FixedFacts::default());
    host
}

/// The encoder each of eight requests of one item takes, where the host
/// says `said` of its two encoders.
fn taken(host: &Host, said: [EncoderFacts; 2]) -> Vec<usize> {
    let mut placed = EncodePlaced::new();
    let of_item = |item: u32| {
        let text = format!("item-{item}");
        let keys = [Identity::plain(&text)];
        let (decision, _, encoders) = host.decide((&said, &[1]), &keys, None, &mut placed);
        assert!(decision.pick().is_some(), "{decision:?}");
        encoders[0]
    };
    (0..8).map(of_item).collect()
}

/// The bound of a prepared input reads what the worker objects say. The
/// first encoder holds a request while the second is idle: under a ceiling
/// of one every key takes the second. Then both hold one request under a
/// ceiling of two, and the first states a limit of one on its
/// registration: every key takes the second again. A class of another form
/// reads neither over the same objects, and its keys go to both encoders.
#[test]
fn the_bound_reads_an_encoders_count_and_its_limit_off_its_worker_object() {
    let counted = host(vec![encoder(0, 1, None), encoder(1, 0, None)]);
    assert_eq!(taken(&counted, [PREPARED; 2]), [1; 8]);
    let limited = host(vec![encoder(0, 1, Some(1)), encoder(1, 1, None)]);
    assert_eq!(taken(&limited, [PREPARED; 2]), [1; 8]);
    // The second encoder states the limit, and every key takes the first.
    let other = host(vec![encoder(0, 1, None), encoder(1, 1, Some(1))]);
    assert_eq!(taken(&other, [PREPARED; 2]), [0; 8]);
    for fleet in [&counted, &limited, &other] {
        let by_ring = taken(fleet, [of(1); 2]);
        assert!(by_ring.contains(&0) && by_ring.contains(&1), "{by_ring:?}");
    }
}
