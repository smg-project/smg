use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

#[derive(Debug, Default)]
struct Saying {
    open: (bool, bool),
    refused: Option<usize>,
    full: Option<usize>,
    asked: [AtomicU32; 2],
}

impl Saying {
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

fn turning(prefills: usize, decodes: usize) -> Host {
    Host::under(presets("round_robin"), prefills, decodes)
}

fn placed(decision: &Decision) -> (u32, u32) {
    let first = first_target(decision);
    (first.position, first.pair.expect("a pair").decode_position)
}

#[test]
fn a_host_that_says_both_sides_open_is_asked_of_no_place() {
    let silent = Saying::default();
    let first = placed(&turning(4, 4).decide(&silent, 7, None));
    assert_eq!(silent.asked(), (4, 4));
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
