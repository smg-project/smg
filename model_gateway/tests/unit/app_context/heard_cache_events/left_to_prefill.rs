use super::*;

const ROOM: usize = 8 * BLOCK;

const MORE: usize = 4 * BLOCK;

const LONG: u32 = 4_000;

const ROUNDS: u32 = 8;

const JUDGED: &str = "smg_policy_admission_requests_total{";

const PASSED: &[&str] = &[r#"admission="batch""#, r#"result="passed""#];

const HELD_RESULT: &[&str] = &[r#"admission="batch""#, r#"result="held""#];

/// Keep sends counted across cache events by delaying report credit for a minute.
fn sizing_by_the_tokens_left() -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"score":[
                {{"least-load":{{"mean_prefill_tokens":{BLOCK}}}}},
                {{"prefix-affinity":{{"spill":{{"uncached_credit":false}}}}}}],
                "pick":"best","sent_report_delay_ms":60000}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"single":[{{"limit":{ROOM},"metrics":[{{"name":"sent.uncached_tokens"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":8,"timeout_ms":100}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

fn held_then(number: u32) -> Vec<u32> {
    let mut prompt = held_with(9, MORE);
    prompt[HELD] = 2 + number % 8;
    prompt[HELD + 1] = 2 + number / 8 % 8;
    prompt
}

impl Heard {
    async fn idle(&self) {
        let none = |rows: &[LeaseRow]| rows.is_empty().then_some(());
        leases_the_controller_holds(self.control, "the end of a round's lease", none).await;
        let empty = async {
            loop {
                let page = self.metrics().await;
                if page.lines().any(|row| {
                    row.starts_with("smg_policy_admission_load_limit_use_ratio{")
                        && row.contains(r#"admission="batch""#)
                        && row.ends_with(" 0")
                }) {
                    return;
                }
            }
        };
        tokio::time::timeout(WITHIN, empty)
            .await
            .expect("the controller released the previous send");
    }

    async fn judged(&self) -> (u64, u64) {
        let passed = self.counted(JUDGED, PASSED).await;
        (passed, self.counted(JUDGED, HELD_RESULT).await)
    }

    async fn generated_allowing_hold(&self, prompt: &[u32]) {
        let written = serde_json::json!({ "model": MODEL, "input_ids": prompt });
        let generation: GenerateRequest =
            serde_json::from_value(written).expect("a generate request");
        let tenant = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let answer = self
            .router
            .route_generate(None, &tenant, generation, MODEL)
            .await;
        let status = answer.status();
        let read = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        read.expect("the answer is read to its end");
        assert!(
            matches!(status, StatusCode::OK | StatusCode::TOO_MANY_REQUESTS),
            "unexpected status {status}"
        );
    }

    /// If the gateway decides locally, the kept generation may lack a controller lease or the next
    /// request may move neither counter; both make the round inconclusive.
    async fn judged_beside_the_kept_one(&self, number: u32) -> Option<bool> {
        let alone = |rows: &[LeaseRow]| matches!(rows, [row] if row.dispatched).then_some(());
        let what = "the kept generation's lease";
        let leased = leases_the_controller_holds(self.control, what, alone);
        let leased = tokio::time::timeout(Duration::from_secs(2), leased).await;
        leased.ok()?;
        let (passed, held) = self.judged().await;
        self.generated_allowing_hold(&held_then(number)).await;
        match self.judged().await {
            now if now == (passed + 1, held) => Some(true),
            now if now == (passed, held + 1) => Some(false),
            _ => None,
        }
    }
}

async fn judged_beside_a_kept_one(
    heard: &Heard,
    kept: impl Fn(u32) -> Vec<u32>,
    first: u32,
    passes: bool,
) {
    for round in 0..ROUNDS {
        let prompt = kept(round);
        let mut long = Box::pin(async move { heard.generated_writing(&prompt, Some(LONG)).await });
        let judged = tokio::select! {
            () = &mut long => panic!("the kept generation ended in round {round}"),
            judged = heard.judged_beside_the_kept_one(first + round) => judged,
        };
        drop(long);
        heard.idle().await;
        if judged == Some(passes) {
            return;
        }
    }
    panic!("no round read a generation beside the kept one so: passes = {passes}");
}

async fn by_the_tokens_left_to_prefill(heard: Heard) {
    let heard = &heard;
    heard.stored(&held_with(1, 0)).await;
    heard.idle().await;
    judged_beside_a_kept_one(heard, held_then, ROUNDS, true).await;
    let unheld = |round: u32| vec![2 + round % 8; HELD + MORE];
    judged_beside_a_kept_one(heard, unheld, 2 * ROUNDS, false).await;
}

#[tokio::test]
async fn a_controller_sizes_a_grpc_generation_by_the_tokens_its_worker_leaves_to_prefill() {
    let spec = sizing_by_the_tokens_left();
    Box::pin(beside_a_controller_that_hears(
        spec,
        by_the_tokens_left_to_prefill,
    ))
    .await;
}
