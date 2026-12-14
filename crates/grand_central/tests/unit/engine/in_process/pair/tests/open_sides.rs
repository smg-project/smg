//! The sides a pair's host answers whole ([`PairAdmission::open_sides`]).
//! A decision that reads its lists whole asks the word once and asks no
//! place of a side its host says is open. A side the host does not say
//! open is asked a place at a time, as under a host that says nothing.
//! The cases count what a host is asked, and hold its decisions beside
//! those of a host that says nothing.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// An admission that counts the places it is asked of, the prefills'
/// then the decodes', and says the sides of `open` open. Asked of them,
/// the prefill at `refused` has no capacity and the decode at `full` no
/// room.
#[derive(Debug, Default)]
struct Saying {
    open: (bool, bool),
    refused: Option<usize>,
    full: Option<usize>,
    asked: [AtomicU32; 2],
}

impl Saying {
    /// The capacity bits and the room bits it was asked.
    fn asked(&self) -> (u32, u32) {
        let [places, rooms] = &self.asked;
        (
            places.load(Ordering::Relaxed),
            rooms.load(Ordering::Relaxed),
        )
    }
}

impl PairAdmission for Saying {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.asked[0].fetch_add(1, Ordering::Relaxed);
        self.refused != Some(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.asked[1].fetch_add(1, Ordering::Relaxed);
        self.full != Some(decode)
    }

    fn open_sides(&self) -> (bool, bool) {
        self.open
    }
}

/// A host whose two sides take turns: its pairs are decided over the
/// whole of both lists.
fn turning(prefills: usize, decodes: usize) -> Host {
    Host::under(presets("round_robin"), prefills, decodes)
}

/// The places of the pair `decision` names first: its prefill's and its
/// decode's.
fn placed(decision: &Decision) -> (u32, u32) {
    let first = first_target(decision);
    (first.position, first.pair.expect("a pair").decode_position)
}

#[test]
fn a_host_that_says_both_sides_open_is_asked_of_no_place() {
    // A host that says nothing is asked of each place of both lists once.
    let silent = Saying::default();
    let first = placed(&turning(4, 4).decide(&silent, 7, None));
    assert_eq!(silent.asked(), (4, 4));
    // One that says both sides open is asked of none, and names the pair
    // the other names.
    let open = Saying {
        open: (true, true),
        ..Saying::default()
    };
    assert_eq!(placed(&turning(4, 4).decide(&open, 7, None)), first);
    assert_eq!(open.asked(), (0, 0));
}

#[test]
fn a_side_its_host_does_not_say_open_is_asked_a_place_at_a_time() {
    let silent = Saying::default();
    let (_, decode) = placed(&turning(4, 4).decide(&silent, 7, None));
    // The decode a host with no gate is given has no room now. The decode
    // side is asked of each place and the prefill side of none, and the
    // pair names another decode.
    let gated = Saying {
        open: (true, false),
        full: Some(decode as usize),
        ..Saying::default()
    };
    let decision = turning(4, 4).decide(&gated, 7, None);
    assert_eq!(gated.asked(), (0, 4));
    assert_ne!(placed(&decision).1, decode);
}

#[test]
fn a_prefill_side_at_its_limit_beside_an_open_decode_side_sheds_the_pair() {
    let limited = Saying {
        open: (false, true),
        refused: Some(0),
        ..Saying::default()
    };
    let decision = turning(1, 4).decide(&limited, 7, None);
    assert_eq!(limited.asked(), (1, 0));
    assert!(prefills_full(&decision), "{decision:?}");
}

#[test]
fn a_side_said_open_reads_open_behind_a_decision_that_refused_its_places() {
    // One thread's rows stand between two decisions over the same lists.
    // The first host refuses the one prefill and the one decode. The
    // second says both sides open, and each row reads open: no bit of the
    // first decision is kept, and no place is asked.
    let host = turning(1, 1);
    let shut = Saying {
        refused: Some(0),
        full: Some(0),
        ..Saying::default()
    };
    assert!(host.decide(&shut, 7, None).pick().is_none());
    let open = Saying {
        open: (true, true),
        refused: Some(0),
        full: Some(0),
        ..Saying::default()
    };
    assert_eq!(placed(&host.decide(&open, 7, None)), (0, 0));
    assert_eq!(open.asked(), (0, 0));
}
