//! A controller's load limit that reads the tokens left to prefill
//! (`sent.uncached_tokens`), for the generations of a gateway's regular gRPC
//! router. Such a limit counts a send at its prompt's tokens less what its
//! worker holds of them. The controller reads who holds a prompt in its own
//! index of cache events, under a profile that names holders. No load
//! limit sizes a request: a worker under its limit takes the next one
//! whatever its size. So the case keeps a long generation in flight and
//! reads how the controller judges a request beside it: by what the kept
//! one's send counts on the worker. A limit that names a request's own
//! measure sizes the request beside it by the same rule.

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

/// The time a round sleeps behind the end of its kept generation: a
/// second and a half. The controller's upkeep comes once a second, so one
/// whole pass of it reads that end, and the worker's load is free of the
/// round.
const BEHIND_A_ROUND: Duration = Duration::from_millis(1_500);

/// The family of the series that counts how an admission judged a request.
const JUDGED: &str = "smg_policy_admission_requests_total{";

/// The labels under which the controller's page counts a request that its
/// load limit has room for.
const PASSED: &[&str] = &[r#"admission="batch""#, r#"result="passed""#];

/// The labels under which the page counts a request that its load limit
/// would hold: the admission stands under `count-only`.
const WOULD_HOLD: &[&str] = &[r#"admission="batch""#, r#"result="would-hold""#];

/// A spec whose one admission counts under `count-only` what a load limit
/// would hold, for every band up to zero. The limit reads
/// `sent.uncached_tokens`, [`ROOM`] of them a worker. The profile names the
/// holders of a prompt (`prefix-affinity`), and its `least-load` states
/// one block as the mean prefill: a send counts no less than that, so the
/// floor stands under every part of the case.
///
/// The engine's stream of cache events carries a load record with each
/// batch, and a record sampled behind a send ends that send's count. The
/// profile's `sent_report_delay_ms` of a minute keeps a send counted
/// through the case: the limit reads a kept generation for as long as it
/// runs.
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

/// One part of the case: a long generation of the prompt that `kept`
/// makes for a round is kept in flight, and the controller judges a
/// generation beside it as `passes` says
/// ([`Heard::judged_beside_the_kept_one`]). The generation beside it is
/// [`held_then`] of `first` and the round's number. A round that the
/// controller judges otherwise, or not at all, is let go, and the next one
/// starts with prompts of its own, [`ROUNDS`] at the most. Each round ends
/// its kept generation, reads the end of its lease, and sleeps past a pass
/// of the controller's upkeep ([`BEHIND_A_ROUND`]).
async fn judged_beside_a_kept_one(
    heard: &Heard,
    kept: impl Fn(u32) -> Vec<u32>,
    first: u32,
    passes: bool,
) {
    let none = |rows: &[LeaseRow]| rows.is_empty().then_some(());
    for round in 0..ROUNDS {
        let prompt = kept(round);
        let mut long = Box::pin(async move { heard.generated_writing(&prompt, Some(LONG)).await });
        let judged = tokio::select! {
            () = &mut long => panic!("the kept generation ended in round {round}"),
            judged = heard.judged_beside_the_kept_one(first + round) => judged,
        };
        drop(long);
        leases_the_controller_holds(heard.control, "the end of a round's lease", none).await;
        tokio::time::sleep(BEHIND_A_ROUND).await;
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
    judged_beside_a_kept_one(heard, held_then, ROUNDS, true).await;
    let unheld = |round: u32| vec![2 + round % 8; HELD + MORE];
    judged_beside_a_kept_one(heard, unheld, 2 * ROUNDS, false).await;
}

/// A controller counts a gRPC generation's send on a load limit that
/// reads `sent.uncached_tokens` by the part of its prompt that its worker
/// does not hold. Its spec counts under `count-only` what such a limit of
/// eight blocks a worker would hold ([`sizing_by_the_tokens_left`]), and
/// the gateway takes that spec. The controller hears its worker's cache
/// events, and its page counts a generation beside one in flight as
/// passed or as one the limit would hold, by the tokens that the worker
/// leaves to prefill of the one in flight
/// ([`by_the_tokens_left_to_prefill`]). No load limit sizes a request. A
/// limit that names a request's own measure judges the generation beside
/// the kept one by its own tokens left as well.
#[tokio::test]
async fn a_controller_sizes_a_grpc_generation_by_the_tokens_its_worker_leaves_to_prefill() {
    let spec = sizing_by_the_tokens_left();
    Box::pin(beside_a_controller_that_hears(
        spec,
        by_the_tokens_left_to_prefill,
    ))
    .await;
}
