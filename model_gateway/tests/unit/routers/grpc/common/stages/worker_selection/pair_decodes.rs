use super::*;

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_encode_modes_kept_decode() {
    let mode = WorkerSelectionMode::EncodePrefillDecode;
    Box::pin(a_gateway_that_starts_again_gives_back_the_decode_a_sessions_rule_kept(mode)).await;
}
