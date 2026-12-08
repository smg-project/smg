//! The count of spans by size that a bench reads its percentiles from
//! (`tests/common/spans.rs`): what it reads back of the spans it counted.

#[path = "common/spans.rs"]
mod spans;

use spans::Spans;

/// The size one counted span of `nanos` reads back as.
fn read_back(nanos: u64) -> u64 {
    let mut spans = Spans::new();
    spans.count(nanos);
    spans.at(0.5)
}

#[test]
fn a_span_under_32_nanoseconds_reads_back_as_itself() {
    for nanos in 0..32 {
        assert_eq!(read_back(nanos), nanos);
    }
}

#[test]
fn a_longer_span_reads_back_within_a_thirty_second_of_itself() {
    // The first span of each power of two, one inside it and its last, up
    // to the largest span.
    for power in 5..u64::BITS {
        let first = 1_u64 << power;
        for nanos in [first, first + first / 3, first + (first - 1)] {
            let read = read_back(nanos);
            assert!(
                read.abs_diff(nanos) <= nanos / 32,
                "{nanos} read back as {read}"
            );
        }
    }
}

#[test]
fn the_middle_and_the_99th_percentile_stand_at_their_ranks() {
    // A thousand spans, of 1 to 1,000 nanoseconds: half of them pass no
    // more than 500, and 99 in a hundred no more than 990.
    let mut spans = Spans::new();
    for nanos in 1..=1_000 {
        spans.count(nanos);
    }
    assert_eq!(spans.spans(), 1_000);
    let (middle, high, longest) = (spans.at(0.5), spans.at(0.99), spans.at(1.0));
    assert!(middle.abs_diff(500) <= 500 / 32, "the middle read {middle}");
    assert!(high.abs_diff(990) <= 990 / 32, "the 99th read {high}");
    assert!(
        longest.abs_diff(1_000) <= 1_000 / 32,
        "the longest read {longest}"
    );
}

#[test]
fn a_share_of_nothing_reads_the_shortest_span() {
    let mut spans = Spans::new();
    for nanos in [40, 500, 6_000] {
        spans.count(nanos);
    }
    assert!(spans.at(0.0).abs_diff(40) <= 1);
}

#[test]
fn two_counts_added_read_as_one_count_of_both() {
    let (mut one, mut other, mut both) = (Spans::new(), Spans::new(), Spans::new());
    for nanos in (0..5_000).step_by(7) {
        one.count(nanos);
        both.count(nanos);
    }
    for nanos in (100_000..200_000).step_by(11) {
        other.count(nanos);
        both.count(nanos);
    }
    one.add(&other);
    assert_eq!(one.spans(), both.spans());
    for share in [0.01, 0.25, 0.5, 0.75, 0.99, 1.0] {
        assert_eq!(one.at(share), both.at(share), "at {share}");
    }
}

#[test]
fn a_count_of_no_span_reads_zero() {
    let spans = Spans::default();
    assert_eq!((spans.spans(), spans.at(0.5), spans.at(0.99)), (0, 0, 0));
}
