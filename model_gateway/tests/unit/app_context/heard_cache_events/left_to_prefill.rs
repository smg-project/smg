//! A held prefix lowers the send charged to a worker. A cold prompt fills the same worker.

use super::*;

/// The tokens that the case's load limit takes a worker: eight blocks. The
/// send of a prompt of eight blocks leaves the worker room where the
/// worker holds half of them, and brings it to its limit where nobody
/// holds a part.
const ROOM: usize = 8 * BLOCK;

/// The tokens of a prompt of the case behind the held ones: four blocks,
/// so a prompt is eight blocks, half of them held.
const MORE: usize = 4 * BLOCK;

/// The tokens of output that a kept generation asks for. The engine
/// writes one a pass, so the generation outlasts its round.
const LONG: u32 = 4_000;

/// The most rounds in which a part of the case starts its kept generation.
const ROUNDS: u32 = 8;

/// The family of the series that counts how an admission judged a request.
const JUDGED: &str = "smg_policy_admission_requests_total{";

/// The labels under which the controller's page counts a request that its
/// load limit has room for.
const PASSED: &[&str] = &[r#"admission="batch""#, r#"result="passed""#];

/// The labels under which the page counts a request that its load limit
/// would hold: the admission stands under `count-only`.
const WOULD_HOLD: &[&str] = &[r#"admission="batch""#, r#"result="would-hold""#];

/// Keep sends counted across cache events by delaying report credit for a minute.
/// The least-load floor is one block.
fn sizing_by_the_tokens_left() -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"score":[
                {{"least-load":{{"mean_prefill_tokens":{BLOCK}}}}},
                {{"prefix-affinity":{{"spill":{{"uncached_credit":false}}}}}}],
                "pick":"best","sent_report_delay_ms":60000}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"single":[{{"limit":{ROOM},"metrics":[{{"name":"sent.uncached_tokens"}}]}}]}},
                "scheduler":{{"mode":"count-only","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":8,"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The prompt of [`HELD`] tokens that the case's worker holds, with
/// [`MORE`] tokens behind them that no other prompt of the case shares:
/// the first two of them tell `number`, under 64. Each id is a token of the
/// case's tokenizer.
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

    /// The requests that the controller's page counts as passed, and as
    /// ones its load limit would hold.
    async fn judged(&self) -> (u64, u64) {
        let passed = self.counted(JUDGED, PASSED).await;
        (passed, self.counted(JUDGED, WOULD_HOLD).await)
    }

    /// How the controller judges a generation of [`held_then`] of `number`
    /// beside the one generation that a case keeps in flight: whether it
    /// passes. The controller's operator first reads that generation's
    /// lease alone, dispatched, two seconds at the most: `None` where it
    /// does not, as where the gateway's own engine decided the kept
    /// generation behind the route's wait. The page then counts one
    /// request more as passed and none more as one the limit would hold,
    /// or the one more as one the limit would hold. `None` where it counts
    /// the generation neither way: the gateway's own engine decided it.
    async fn judged_beside_the_kept_one(&self, number: u32) -> Option<bool> {
        let alone = |rows: &[LeaseRow]| matches!(rows, [row] if row.dispatched).then_some(());
        let what = "the kept generation's lease";
        let leased = leases_the_controller_holds(self.control, what, alone);
        let leased = tokio::time::timeout(Duration::from_secs(2), leased).await;
        leased.ok()?;
        let (passed, held) = self.judged().await;
        self.generated(&held_then(number)).await;
        match self.judged().await {
            now if now == (passed + 1, held) => Some(true),
            now if now == (passed, held + 1) => Some(false),
            _ => None,
        }
    }
}

/// A fresh cache entry can take a publication to reach the controller's lookup table.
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

/// The steps of the case, beside a controller that hears its worker.
///
/// The worker computes the prompt of [`HELD`] tokens and stores its four
/// blocks, and the controller's index learns them. A long generation of a
/// prompt that begins with them is then kept in flight: the limit counts
/// its send at the four blocks left, and the worker stands under [`ROOM`].
/// So the controller's page counts a generation beside it as passed: the
/// kept prompt whole would bring the worker to its limit. The controller's
/// engine reads a prompt's holders off a table that stands for a second,
/// so a round that reads the held blocks as held nowhere is let go.
///
/// A long generation of a prompt of the same size that nobody holds is
/// then kept in flight: its send counts its eight blocks, and the worker
/// stands at [`ROOM`]. The page counts a generation beside it as one the
/// limit would hold.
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
