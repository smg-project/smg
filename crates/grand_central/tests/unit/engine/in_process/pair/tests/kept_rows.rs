//! The rows a thread keeps between its pair decisions
//! ([`KeptRows`](crate::engine::records::KeptRows)). A pair decided over
//! rows that stand names, target for target, the workers a thread that
//! decides it for the first time names, at rest and read whole. Every
//! other writer of the thread's rows leaves nothing standing behind it: a
//! decode asked again, a decode its host counts the request on, and
//! another host's lists.

use super::{
    binding_rest::{decision_of, lent_ring, ring_pair},
    *,
};
use crate::engine::records::RECORDS_WRITTEN;

/// How many records the calling thread's decisions wrote since the last
/// call: one for each worker object asked about, and one for each row
/// copied at rest. A row that stands at rest counts none.
fn records_written() -> u32 {
    RECORDS_WRITTEN.with(|written| written.replace(0))
}

/// The targets `decision` names, as text.
fn named_by(decision: &Decision) -> String {
    format!("{:?}", decision.pick().expect("a pair is picked").targets)
}

/// What `decide` answers on a thread of its own, whose buffers no decision
/// wrote: every row it reads is written whole.
fn on_a_thread_of_its_own<T: Send>(decide: impl FnOnce() -> T + Send) -> T {
    thread::scope(|scope| scope.spawn(decide).join().expect("the thread's decision"))
}

/// What `round` answers once no worker of the process published a state
/// while it ran: the process's word of published states stood still across
/// it. Another case's worker moves that word at any instant, and a decode
/// asked again rests only where it stood since its pair's last first
/// decision. A round that was disturbed is run again.
fn at_rest<T>(mut round: impl FnMut() -> T) -> T {
    for _ in 0..100_000 {
        let word = smg_worker::runtime::published_word();
        let answer = round();
        if smg_worker::runtime::published_word() == word {
            return answer;
        }
    }
    panic!("the process's word of published states never stood still");
}

/// A ring pair at rest copies each list's rows once. Every later decision
/// at rest writes no record, and names the workers a thread that never
/// kept a row names. A count no stage reads moves nothing. A veto sends
/// the pair to read its workers, over the rows that stand, and the rows
/// are copied once more where it rests again.
#[test]
fn a_pair_at_rest_copies_its_rows_once_and_picks_as_a_first_decision() {
    let hosts = [(); 2].map(|()| host_of(ring_pair(None), 4, 4));
    let ring = lent_ring();
    let named_at = |host: &Host, position: u64| {
        let positions = [position];
        let stated = RequestFacts {
            ring: Some(&ring),
            ring_positions: &positions,
            ..keyed()
        };
        named_by(&decision_of(host, stated))
    };
    // One decision at a place of the ring: on this thread, whose rows may
    // stand, and by the twin host on a thread of its own.
    let step = |position: u64, records: u32, why: &str| {
        records_written();
        let kept = named_at(&hosts[0], position);
        assert_eq!(records_written(), records, "place {position}: {why}");
        let fresh = on_a_thread_of_its_own(|| named_at(&hosts[1], position));
        assert_eq!(kept, fresh, "place {position}: {why}");
    };
    step(0, 8, "the first decision copies both lists");
    (1..8).for_each(|position| step(position, 0, "the rows stand"));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    step(0, 0, "a count no stage reads");
    for host in &hosts {
        assert!(host.prefills[2].set_overloaded(true));
    }
    (0..8).for_each(|position| step(position, 8, "a veto: every object is read"));
    for host in &hosts {
        assert!(host.prefills[2].set_overloaded(false));
    }
    step(0, 8, "at rest again: one copy");
    (1..8).for_each(|position| step(position, 0, "the rows stand again"));
}

/// A pair whose stages read a count reads every worker object at every
/// decision, over the rows that stand. Each decision names the workers a
/// thread that never kept a row names, while the counts move between two
/// decisions.
#[test]
fn a_pair_read_whole_writes_over_its_rows_and_picks_as_a_first_decision() {
    let pair = || PolicySpec::pair_presets("least_load", "least_load").expect("the pair presets");
    let hosts = [(); 2].map(|()| host_of(pair(), 4, 4));
    for seed in 0..48 {
        records_written();
        let kept = hosts[0].decide(&OPEN, seed, None);
        assert_eq!(records_written(), 8, "seed {seed}: every object is read");
        let fresh = on_a_thread_of_its_own(|| named_by(&hosts[1].decide(&OPEN, seed, None)));
        assert_eq!(named_by(&kept), fresh, "seed {seed}");
        // The request is counted on the pair it was sent to, on both hosts.
        let (prefill, decode) = hosts[0].picked(&kept);
        for host in &hosts {
            host.prefills[prefill].increment_load();
            host.decodes[decode].increment_load();
        }
    }
}

/// Every other writer of the thread's rows leaves nothing standing behind
/// it. A decode asked again writes its one held prefill, so the pair's
/// next first decision copies the prefills again. A decode its host counts
/// the request on has that record written over, so the decodes are copied
/// again too. Another host's lists bring their own rows. Each decision
/// names the workers a thread that never kept a row names.
#[test]
fn another_writer_of_the_threads_rows_leaves_none_standing() {
    let hosts = [(); 3].map(|()| host_of(ring_pair(None), 4, 4));
    let ring = lent_ring();
    // One decision of `host` at the ring's first place: the pair's first,
    // or the decode's again behind `held`, which its host counts the
    // request on where `counted`.
    let named = |host: &Host, held: Option<&Target>, counted: bool| {
        let stated = RequestFacts {
            ring: Some(&ring),
            ring_positions: &[0],
            ..keyed()
        };
        let cx = Constraints {
            counted_on_decode: counted,
            ..Constraints::default()
        };
        let unmasked = [[&[][..]; 2]; 2];
        let decision = host.decide_stated(&OPEN, (stated, held), cx, [None, None], unmasked);
        (named_by(&decision), first_target(&decision))
    };
    // The decision's first target and the records it wrote, one of
    // `records`.
    let step = |held: Option<&Target>, counted: bool, records: &[u32], why: &str| {
        records_written();
        let kept = named(&hosts[0], held, counted);
        let written = records_written();
        assert!(records.contains(&written), "{why}: {written} records");
        let fresh = on_a_thread_of_its_own(|| named(&hosts[1], held, counted));
        assert_eq!(kept.0, fresh.0, "{why}");
        (kept.1, written)
    };
    let (first, _) = step(None, false, &[8], "the first decision copies both lists");
    step(None, false, &[0], "the rows stand");
    // A decode asked again asks no prefill: it rests by the prefills' kept
    // answer alone, a value of the process's word of published states,
    // which a worker of any other thread moves. Each is asked behind a
    // first decision until that word stood still across the two: the
    // decode asked again then rested.
    let alone = prefill_alone(first.id);
    let again = at_rest(|| {
        step(None, false, &[0, 4, 8], "ahead of the decode again");
        step(Some(&alone), false, &[1, 5], "the decode again").1
    });
    assert_eq!(again, 1, "the decode again: its one held prefill");
    step(None, false, &[4], "the prefills are copied again");
    // The held prefill and every decode: no decode's row stands for it.
    let counted = at_rest(|| {
        step(None, false, &[0, 8], "ahead of the counted decode");
        step(Some(&first), true, &[5], "a counted decode").1
    });
    assert_eq!(counted, 5, "the held prefill, every decode");
    step(None, false, &[8], "both lists are copied again");
    step(None, false, &[0], "the rows stand");
    records_written();
    named(&hosts[2], None, false);
    assert_eq!(records_written(), 8, "another host's lists");
    step(None, false, &[8], "the first host's rows are copied again");
}
