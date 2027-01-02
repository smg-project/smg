use super::*;

#[test]
fn the_soft_limit_rises_to_the_hard_one_and_never_falls() {
    for (soft, hard, expected) in [
        (Some(1_024), Some(524_288), Some(524_288)),
        (Some(1_024), Some(1 << 30), Some(MOST_OPEN_FILES)),
        (Some(1_024), None, Some(MOST_OPEN_FILES)),
        (Some(524_288), Some(524_288), None),
        (Some(1 << 30), Some(1 << 30), None),
        (None, None, None),
    ] {
        let limit = Rlimit {
            current: soft,
            maximum: hard,
        };
        assert_eq!(
            raised(limit),
            expected.map(|current| Rlimit {
                current: Some(current),
                maximum: hard,
            }),
            "{limit:?}"
        );
    }
}
