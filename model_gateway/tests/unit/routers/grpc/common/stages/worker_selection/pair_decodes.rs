//! A pair's decode under a controller, in the stage's encode mode.
//!
//! A gateway that starts again under its name gives the decodes' load limit
//! back a decode that a sessions rule kept from its profile, as it does in
//! the pair mode.

use super::*;

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_encode_modes_kept_decode() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(a_gateway_that_starts_again_gives_back_the_decode_a_sessions_rule_kept(mode)).await;
}
