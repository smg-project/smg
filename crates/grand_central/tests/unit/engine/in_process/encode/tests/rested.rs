use std::cell::RefCell;

use super::*;

const PRESETS: [&str; 3] = ["round_robin", "random", "passthrough"];

thread_local! {
    static TURNED: RefCell<Vec<Arc<dyn Worker>>> = const { RefCell::new(Vec::new()) };
}

fn rested(preset: &str, [prefills, decodes, encoders]: [usize; 3]) -> Host {
    let spec = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    let spec = AppliedSpec::validate(&spec).expect("a valid document");
    Host::under(spec, prefills, decodes, encoders)
}

fn rests(spec: &AppliedSpec) -> bool {
    let request = RequestFacts {
        model: "model-a",
        ..RequestFacts::default()
    };
    spec.engine().rows_stand_under(&request, || true)
}

#[test]
fn an_encoder_that_turns_not_ready_inside_the_admission_takes_no_item() {
    let placed_on = PRESETS.map(|preset| {
        let mut host = rested(preset, [1, 1, 3]);
        let spec = host.engine.spec();
        assert!(rests(&spec), "{preset}: its rows rest");
        let said = (&[of(1), of(1), of(1)][..], &[1][..]);
        let keys = [Identity::plain("item-a")];
        let mut placed = EncodePlaced::new();
        // Prime the cached availability of all three lists.
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((prefill, encoders.len()), (Some(0), 1), "{preset}");
        let turned = [0, 1].map(|place| Arc::clone(host.worker(2, place)));
        TURNED.set(turned.to_vec());
        let turns = |_| {
            TURNED.with_borrow(|turned| {
                for worker in turned {
                    worker.set_status(WorkerStatus::NotReady);
                }
            });
            true
        };
        host.gates = Gates(turns, |_| true);
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(prefill, Some(0), "{preset}");
        TURNED.take();
        encoders
    });
    assert_eq!(placed_on, [[2], [2], [2]]);
}

#[test]
fn a_prefill_or_decode_that_turns_not_ready_inside_the_admission_takes_no_encode_pair() {
    let said = (&[of(1), of(1)][..], &[1, 1, 1][..]);
    let keys = [Identity::plain("item-a")];
    for preset in ["round_robin", "random", "passthrough", "power_of_two"] {
        for pre_unready in [false, true] {
            let mut host = rested(preset, [3, 3, 2]);
            let mut placed = EncodePlaced::new();
            if pre_unready {
                host.worker(1, 0).set_status(WorkerStatus::NotReady);
            } else {
                let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
                assert!(prefill.is_some(), "{preset}");
            }
            let turned = [
                Arc::clone(host.worker(0, 0)),
                Arc::clone(host.worker(0, 1)),
                Arc::clone(host.worker(1, 0)),
                Arc::clone(host.worker(1, 1)),
            ];
            TURNED.set(turned.to_vec());
            let turns = |_| {
                TURNED.with_borrow(|turned| {
                    for worker in turned {
                        worker.set_status(WorkerStatus::NotReady);
                    }
                });
                true
            };
            host.gates = Gates(turns, |_| true);
            for seed in 0..8 {
                host.seed = seed;
                for worker in &turned {
                    worker.set_status(WorkerStatus::Ready);
                }
                if pre_unready {
                    host.worker(1, 0).set_status(WorkerStatus::NotReady);
                }
                let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
                assert_eq!(
                    (prefill, decode_of(&decision), encoders.len()),
                    (Some(2), Some(2), 1),
                    "{preset}, pre_unready={pre_unready}, seed={seed}"
                );
            }
            TURNED.take();
        }
    }
}

#[test]
fn an_overloaded_decode_that_stalls_during_encode_admission_is_excluded() {
    use smg_worker::runtime::StallReason;

    let mut host = rested("least_load", [2, 2, 2]);
    host.worker(1, 0).set_overloaded(true);
    host.worker(1, 1).set_overloaded(true);
    host.worker(1, 1).increment_load();
    host.worker(1, 1).increment_load();
    TURNED.set(vec![Arc::clone(host.worker(1, 0))]);
    let stall_decode = |_| {
        TURNED.with_borrow(|turned| {
            for worker in turned {
                worker.set_stall(Some(StallReason::Unreachable));
            }
        });
        true
    };
    host.gates = Gates(|_| true, stall_decode);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a")];
    let mut placed = EncodePlaced::new();
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    TURNED.take();
    assert_eq!(
        (decode_of(&decision), encoders.len()),
        (Some(1), 1),
        "overloaded decode that stalled during has_room must be excluded when overload lifts"
    );
}

#[test]
fn an_encode_request_at_rest_leaves_a_worker_that_is_not_ready_on_each_list() {
    for preset in PRESETS {
        let mut host = rested(preset, [2, 2, 2]);
        let spec = host.engine.spec();
        assert!(rests(&spec), "{preset}: its rows rest");
        let said = (&[of(1), of(1)][..], &[1, 1][..]);
        let keys = [Identity::plain("item-a")];
        let mut placed = EncodePlaced::new();
        let mut named = |host: &Host| {
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            [prefill, decode_of(&decision), encoders.first().copied()]
        };
        assert!(named(&host).iter().all(Option::is_some), "{preset}");
        for list in 0..3 {
            for place in 0..2 {
                host.worker(list, place).set_status(WorkerStatus::NotReady);
                for _ in 0..4 {
                    let other = Some(1 - place);
                    assert_eq!(named(&host)[list], other, "{preset}: list {list}");
                }
                host.worker(list, place).set_status(WorkerStatus::Ready);
            }
        }
        for place in 0..2 {
            let other = Some(1 - place as usize);
            host.vetoes[0][0] = vec![place];
            assert_eq!(named(&host)[0], other, "{preset}: a masked prefill");
            host.vetoes[0][0].clear();
            host.vetoes[1][0] = vec![place];
            assert_eq!(named(&host)[1], other, "{preset}: a masked decode");
            host.vetoes[1][0].clear();
            host.encoder_vetoes[0] = vec![place];
            assert_eq!(named(&host)[2], other, "{preset}: a masked encoder");
            host.encoder_vetoes[0].clear();
        }
    }
}

#[test]
fn an_encode_request_and_a_pair_at_rest_keep_one_copy_of_the_pairs_rows() {
    use std::{cell::Cell, thread};

    use crate::engine::records::RECORDS_WRITTEN;

    let mut hosts = [(); 2].map(|()| rested("round_robin", [3, 3, 2]));
    let mut prepared = of(1);
    prepared.handoff = EncodeHandoff::PreparedInput;
    let said = (&[prepared; 2][..], &[1, 1, 1][..]);
    let keys = [Identity::plain("item-a")];
    let named = |host: &Host, keys: &[Identity<'_>]| {
        let mut placed = EncodePlaced::new();
        RECORDS_WRITTEN.with(|written| written.set(0));
        let (decision, prefill, encoders) = host.decide(said, keys, None, &mut placed);
        let places = (prefill, decode_of(&decision), encoders);
        (places, RECORDS_WRITTEN.with(Cell::get))
    };
    let turns: [&[Identity<'_>]; 6] = [&[], &keys, &[], &keys, &keys, &[]];
    let mut written = Vec::new();
    for (turn, keys) in turns.into_iter().enumerate() {
        let (kept, records) = named(&hosts[0], keys);
        let fresh = thread::scope(|scope| {
            let decided = scope.spawn(|| named(&hosts[1], keys));
            decided.join().expect("the thread's decision")
        });
        assert_eq!(kept, fresh.0, "turn {turn}");
        written.push((records, fresh.1));
    }
    // Only encoder rows may need rewriting. A fresh thread also copies all six pair rows.
    let (first, later) = written.split_first().expect("the first turn");
    assert_eq!(first.0, first.1, "the first decision copies each list");
    for (turn, (kept, fresh)) in later.iter().enumerate() {
        assert_eq!(fresh - kept, 6, "turn {}: the pair's rows stand", turn + 1);
    }

    hosts[0].places = [Some(vec![0]), Some(vec![0])];
    hosts[0].tried = vec![worker_id(hosts[0].worker(2, 0).as_ref())];
    hosts[0].encoder_vetoes = [vec![0], vec![0]];
    let ((_, _, encoders), written) = named(&hosts[0], &keys);
    assert_eq!(encoders, [1]);
    assert_eq!(written, 2, "a held encoder leaves the pair's rows at rest");

    // Only the refused encoder supports images. Exhaustion is not a vision mismatch.
    hosts[0].images = true;
    let (decision, ..) = hosts[0].decide(said, &keys, None, &mut EncodePlaced::new());
    assert_eq!(gap(&decision), Some("encoders"));
    hosts[0].images = false;

    hosts[0].places = [None, None];
    assert_eq!(named(&hosts[0], &keys).1, 8, "unpinned retry");
}

#[test]
fn a_multi_item_encode_decision_at_rest_reads_the_prepared_bit_not_facts() {
    use std::cell::Cell;

    use crate::engine::records::RECORDS_WRITTEN;

    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let prepared = EncoderFacts {
        class: 2,
        handoff: EncodeHandoff::PreparedInput,
        references: false,
    };
    for encoders in [2, 64] {
        let host = rested("round_robin", [3, 3, encoders]);
        let prefills = [1; 3];
        let plain = vec![of(1); encoders];
        let mut with_tail_prepared = plain.clone();
        with_tail_prepared[encoders - 1] = prepared;

        let decide = |facts: &[EncoderFacts], prepared_input: bool| {
            let mut lists = host.lists((facts, &prefills));
            lists.prepared_input = prepared_input;
            let mut request = Request {
                id: b"encode",
                facts: RequestFacts {
                    model: "model-a",
                    phase: Phase::Prefill,
                    media: MediaCounts {
                        images: 2,
                        ..MediaCounts::NONE
                    },
                    seed: 1,
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            };
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let mut placed = EncodePlaced::new();
            let first = lists.decide(
                &host.engine,
                None,
                Instant::now(),
                &mut request,
                items,
                &mut placed,
            );
            assert!(first.pick().is_some(), "encoders={encoders}: {first:?}");
            RECORDS_WRITTEN.with(|written| written.set(0));
            let second = lists.decide(
                &host.engine,
                None,
                Instant::now(),
                &mut request,
                items,
                &mut placed,
            );
            assert!(second.pick().is_some(), "encoders={encoders}: {second:?}");
            RECORDS_WRITTEN.with(Cell::get)
        };

        assert_eq!(
            decide(&plain, false),
            encoders as u32,
            "encoders={encoders}, plain with prepared_input=false"
        );
        assert_eq!(
            decide(&with_tail_prepared, false),
            encoders as u32,
            "encoders={encoders}, prepared tail with prepared_input=false"
        );
        assert_eq!(
            decide(&plain, true),
            6 + encoders as u32,
            "encoders={encoders}, plain with prepared_input=true"
        );
    }
}
