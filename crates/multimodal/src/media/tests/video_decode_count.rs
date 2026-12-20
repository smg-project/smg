use futures::FutureExt;

use super::super::*;

#[tokio::test]
async fn a_decode_stopped_in_its_wait_gives_its_count_back() {
    const STOPS: usize = 1000;
    let before = ACTIVE_VIDEO_DECODES.load(Ordering::Acquire);
    for _ in 0..STOPS {
        assert!(ActiveVideoDecode::enter_async().now_or_never().is_none());
    }
    let after = ACTIVE_VIDEO_DECODES.load(Ordering::Acquire);
    assert!(
        after < before + STOPS / 2,
        "{STOPS} stopped decodes left the count at {after}, from {before}"
    );
}
