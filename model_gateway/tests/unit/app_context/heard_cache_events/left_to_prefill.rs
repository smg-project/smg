//! A controller's load limit that reads the tokens left to prefill
//! (`sent.uncached_tokens`), for the generations of a gateway's regular gRPC
//! router. Such a limit counts a send at its prompt's tokens less what its
//! worker holds of them, and sizes a request by the same rule. The
//! controller reads who holds a prompt in its own index of cache events,
//! under a profile that names holders. One request on a quiet limit passes
//! whatever its size, so the case keeps a long generation in flight and
//! reads how the controller judges the requests beside it.

use super::*;

/// The tokens that the case's load limit takes a worker: nine blocks. A
/// prompt of eight blocks fits it whole, and two such prompts do not.
const ROOM: usize = 9 * BLOCK;

/// The tokens of a prompt of the case behind the held ones: four blocks,
/// so a prompt is eight blocks, half of them held.
const MORE: usize = 4 * BLOCK;

/// The tokens of output that the kept generation asks for. The engine
/// writes one a pass, so the generation outlasts the case.
const LONG: u32 = 4_000;

/// The most rounds in which the case starts its kept generation.
const ROUNDS: u32 = 8;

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
/// through the case: the limit reads the kept generation for as long as it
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
                    "queues":[{{"priority":{{"max":0}},"size":8,"timeout_ms":60000}}]}}}}}},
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

    /// Whether a generation of [`held_then`] of `number` passes beside the
    /// one generation that a case keeps in flight. The controller's
    /// operator first reads that generation's lease alone, dispatched, two
    /// seconds at the most: `false` where it does not, as where the
    /// gateway's own engine decided the kept generation behind the route's
    /// wait. The page then counts one request more as passed, and none more
    /// as one the limit would hold.
    async fn passes_beside_the_kept_one(&self, number: u32) -> bool {
        let alone = |rows: &[LeaseRow]| matches!(rows, [row] if row.dispatched).then_some(());
        let what = "the kept generation's lease";
        let leased = leases_the_controller_holds(self.control, what, alone);
        if tokio::time::timeout(Duration::from_secs(2), leased)
            .await
            .is_err()
        {
            return false;
        }
        let (passed, held) = self.judged().await;
        self.generated(&held_then(number)).await;
        self.judged().await == (passed + 1, held)
    }
}

/// The steps of the case, beside a controller that hears its worker.
///
/// The worker computes the prompt of [`HELD`] tokens and stores its four
/// blocks, and the controller's index learns them. A long generation of a
/// prompt that begins with them is then kept in flight: the limit counts
/// its send at the four blocks left. A second prompt that begins with the
/// held blocks passes beside it, for its part is four blocks too, and
/// eight stand under [`ROOM`]. Each prompt whole beside the other would
/// stand over it. The controller's engine reads a prompt's holders off a
/// table that stands for a second, so a round that reads the held blocks
/// as held nowhere is let go, and the next one starts with prompts of its
/// own, [`ROUNDS`] at the most.
///
/// A prompt of the same size that nobody holds is then counted as one the
/// limit would hold: its eight blocks beside the kept four stand over
/// [`ROOM`].
async fn by_the_tokens_left_to_prefill(heard: Heard) {
    let heard = &heard;
    heard.stored(&held_with(1, 0)).await;
    let none = |rows: &[LeaseRow]| rows.is_empty().then_some(());

    let mut kept = None;
    for round in 0..ROUNDS {
        let prompt = held_then(2 * round);
        let mut long = Box::pin(async move { heard.generated_writing(&prompt, Some(LONG)).await });
        let passes = tokio::select! {
            () = &mut long => panic!("the kept generation ended in round {round}"),
            passes = heard.passes_beside_the_kept_one(2 * round + 1) => passes,
        };
        if passes {
            kept = Some(long);
            break;
        }
        drop(long);
        leases_the_controller_holds(heard.control, "the end of a round's lease", none).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    let mut kept = kept.expect("a round whose held prompts the controller read as held");

    let unheld = |try_: u32| vec![2 + try_ % 8; HELD + MORE];
    let whole = heard.decided_so(JUDGED, (WOULD_HOLD, PASSED), unheld);
    tokio::select! {
        () = &mut kept => panic!("the kept generation ended ahead of the case"),
        () = whole => {}
    }
}

/// A controller sizes a gRPC generation on a load limit that reads
/// `sent.uncached_tokens` by the part of its prompt that its worker does
/// not hold. Its spec counts under `count-only` what such a limit of nine
/// blocks a worker would hold ([`sizing_by_the_tokens_left`]), and the
/// gateway takes that spec. The controller hears its worker's cache events,
/// and its page counts a generation beside one in flight as passed or as
/// one the limit would hold, by the tokens that the worker leaves to
/// prefill ([`by_the_tokens_left_to_prefill`]).
#[tokio::test]
async fn a_controller_sizes_a_grpc_generation_by_the_tokens_its_worker_leaves_to_prefill() {
    let spec = sizing_by_the_tokens_left();
    Box::pin(beside_a_controller_that_hears(
        spec,
        by_the_tokens_left_to_prefill,
    ))
    .await;
}
