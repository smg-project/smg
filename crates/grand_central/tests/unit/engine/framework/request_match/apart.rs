//! Which two matches no request holds for, whatever its estimate
//! ([`RequestMatch::apart_by_a_stated_fact`]).

use super::super::{HeaderAsked, RequestMatch, Tenant};

/// Whether `one` and `other` are apart by a stated fact, asked both ways
/// round: the answer is one.
fn apart(one: &RequestMatch, other: &RequestMatch) -> bool {
    let apart = one.apart_by_a_stated_fact(other);
    assert_eq!(other.apart_by_a_stated_fact(one), apart, "either way");
    apart
}

/// A match that asks the header at `at` with `values`.
fn carrying(at: u8, values: &[&str]) -> RequestMatch {
    let values: Vec<String> = values.iter().map(|value| (*value).to_owned()).collect();
    RequestMatch {
        header: Some(HeaderAsked::of(at, &values)),
        ..RequestMatch::default()
    }
}

/// Two matches are apart where a request states one value of a fact and
/// the two take no value of it in common: two ranges of the prompt's size
/// or of the priority band that share no value, two tenants, or one header
/// with no value named by both. A range's ends are its own: two ranges that
/// meet at one value share it.
#[test]
fn two_matches_are_apart_by_a_fact_that_no_request_states_both_ways() {
    let sized = |range| RequestMatch {
        prompt_size: Some(range),
        ..RequestMatch::default()
    };
    let banded = |range| RequestMatch {
        priority: Some(range),
        ..RequestMatch::default()
    };
    let of = |id: &str| RequestMatch {
        tenant: Some(Tenant::of(id)),
        ..RequestMatch::default()
    };
    assert!(apart(&sized((0, 9)), &sized((10, 20))));
    assert!(!apart(&sized((0, 10)), &sized((10, 20))), "one size");
    assert!(apart(&banded((-5, 0)), &banded((1, 9))));
    assert!(!apart(&banded((-5, 1)), &banded((1, 9))), "one band");
    assert!(apart(&of("acme"), &of("zenith")));
    assert!(!apart(&of("acme"), &of("acme")), "one tenant");
    assert!(apart(
        &carrying(0, &["gold"]),
        &carrying(0, &["free", "trial"])
    ));
    let shared = carrying(0, &["free", "gold"]);
    assert!(!apart(&carrying(0, &["gold"]), &shared), "one value");
}

/// Nothing else tells two matches apart. The estimate's own range does
/// not: it is the fact that two hosts read apart. Neither does a fact that
/// one of the two leaves out, two facts of two kinds, two headers, or a
/// header that one of the two asks the presence of alone.
#[test]
fn no_other_word_tells_two_matches_apart() {
    let estimated = |range| RequestMatch {
        uncached: Some(range),
        ..RequestMatch::default()
    };
    let sized = RequestMatch {
        prompt_size: Some((0, 9)),
        ..RequestMatch::default()
    };
    let banded = RequestMatch {
        priority: Some((1, 9)),
        ..RequestMatch::default()
    };
    assert!(!apart(&estimated((0, 9)), &estimated((10, 20))));
    assert!(!apart(&sized, &RequestMatch::default()), "a fact left out");
    assert!(!apart(&sized, &banded), "two kinds of fact");
    assert!(!apart(&carrying(0, &["gold"]), &carrying(1, &["free"])));
    assert!(!apart(&carrying(0, &["gold"]), &carrying(0, &[])));
}
