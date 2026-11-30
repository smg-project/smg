//! The cases of an encode request decided at rest: under a document none
//! of whose stages reads a count, its rows are written with no read of a
//! worker object while every worker of its three lists publishes
//! available. Each decides through the engine's own entry, over the host's
//! three lists.

use std::cell::RefCell;

use super::*;

/// The presets whose picker reads no count. A document of one of them
/// is held to the same answers whether its rows rest or each decision
/// reads its workers.
const PRESETS: [&str; 3] = ["round_robin", "random", "passthrough"];

thread_local! {
    /// The workers a case's admission turns not ready while it answers.
    static TURNED: RefCell<Vec<Arc<dyn Worker>>> = const { RefCell::new(Vec::new()) };
}

/// A host under `preset` on each of its three sides, every worker ready
/// and every gate open: `sizes` prefills, decodes and encoders, the
/// prefills' first.
fn rested(preset: &str, [prefills, decodes, encoders]: [usize; 3]) -> Host {
    let spec = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    let spec = AppliedSpec::validate(&spec).expect("a valid document");
    Host::under(spec, prefills, decodes, encoders)
}

/// A host's admission is asked between the test of the three lists'
/// published states and the write of the encoders' rows. An encoder that
/// turns not ready while the admission answers takes no item: its row is
/// read behind the admission, as a decision that is not at rest reads it
/// and as the gateway's own selection does. Every worker published
/// available where the decision began, so its pair's rows were written
/// ready.
#[test]
fn an_encoder_that_turns_not_ready_inside_the_admission_takes_no_item() {
    let placed_on = PRESETS.map(|preset| {
        let mut host = rested(preset, [1, 1, 3]);
        let spec = host.engine.spec();
        let rests = spec.engine().rows_stand_under("model-a", || true);
        assert!(rests, "{preset}: its rows rest");
        let said = (&[of(1), of(1), of(1)][..], &[1][..]);
        let keys = [Identity::plain("item-a")];
        let mut placed = EncodePlaced::new();
        // A first decision leaves each list's answer: the three stand.
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((prefill, encoders.len()), (Some(0), 1), "{preset}");
        // The admission turns every encoder but the last not ready.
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
    // The one encoder left ready, under each preset.
    assert_eq!(placed_on, [[2], [2], [2]]);
}

/// An encode request at rest is held to what its three lists publish. A
/// worker of any of them that is not ready takes no part of the request,
/// at the first decision behind the change and at each one after it, and
/// the place takes its part again once the worker is ready. A place its
/// host masks beside a list takes none either.
#[test]
fn an_encode_request_at_rest_leaves_a_worker_that_is_not_ready_on_each_list() {
    for preset in PRESETS {
        let mut host = rested(preset, [2, 2, 2]);
        let spec = host.engine.spec();
        let rests = spec.engine().rows_stand_under("model-a", || true);
        assert!(rests, "{preset}: its rows rest");
        let said = (&[of(1), of(1)][..], &[1, 1][..]);
        let keys = [Identity::plain("item-a")];
        let mut placed = EncodePlaced::new();
        // The places a decision names: its prefill's, its decode's and
        // its item's encoder's.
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
        // Every worker ready again: a mask its host states beside a list.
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
