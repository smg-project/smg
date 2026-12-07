//! String-stop resolution for engines that receive token ids only.
//!
//! EngineCore (and TokenSpeed over ZMQ) never sees a stop *string*: the
//! frontend that owns the tokenizer must match strings on the decoded output.
//! These helpers are that frontend's request-side half: drop the strings from
//! the engine request, forward the ones that are a single token as
//! `stop_token_ids` (so the engine still stops early on them), and hand the
//! strings back as the caller's obligation to match and trim.

use std::{collections::HashSet, hash::Hash, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use smg_grpc_client::{tokenspeed_proto, vllm_proto as vllm};
use tracing::{debug, warn};

/// Convert single-token stop strings into `stop_token_ids` entries so the engine
/// can halt generation early for the common case (e.g. `["."]`, `["\n"]`).
///
/// The proto `stop_token_ids` field is a flat list of single token ids, so a
/// multi-token stop string cannot be represented there — pushing its sub-tokens
/// would stop far too eagerly (on any one of them). Multi-token, empty, and
/// unknown stops are therefore left to the caller's `StopSequenceDecoder`,
/// which detokenizes worker output and trims the stop text. Existing
/// `stop_token_ids` are preserved and deduped.
pub fn encode_single_token_stops(
    stops: &[String],
    stop_token_ids: &mut Vec<u32>,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) {
    // Without a tokenizer we cannot encode (not expected on paths that resolve
    // one to tokenize the prompt). Safe: the caller keeps the strings for the
    // router-side decoder, which remains the source of truth.
    let Some(tokenizer) = tokenizer else {
        if !stops.is_empty() {
            warn!(
                "No tokenizer available to encode string stop sequences; \
                 relying on router-side stop decoder only"
            );
        }
        return;
    };

    let single_token_ids = stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| {
            // add_special_tokens=false: we want the literal token(s) for the stop
            // string, not a BOS/EOS-wrapped encoding.
            match tokenizer.encode(stop, false) {
                Ok(encoding) => match encoding.token_ids() {
                    [id] => Some(*id),
                    ids => {
                        debug!(
                            stop = %stop,
                            token_count = ids.len(),
                            "string stop is not single-token; handled by router-side stop decoder"
                        );
                        None
                    }
                },
                Err(e) => {
                    warn!(
                        stop = %stop,
                        error = %e,
                        "Failed to encode string stop sequence; relying on router-side stop decoder"
                    );
                    None
                }
            }
        });
    append_new_ids(stop_token_ids, single_token_ids);
}

/// Up to this many held ids, a new id is looked up by a scan of the list,
/// which hashes and allocates nothing; past it, the held ids are taken into a
/// set once.
const SCAN_UP_TO: usize = 16;

/// Append each of `new_ids` that `ids` does not hold yet, once and in the
/// order first seen; the entries of `ids` stay as they are, a duplicate among
/// them included. While the list holds at most [`SCAN_UP_TO`] ids a new id is
/// found by a scan; past it the held ids are taken into a set once, so the
/// work is linear in the two lists together.
fn append_new_ids<T: Copy + Eq + Hash>(ids: &mut Vec<T>, new_ids: impl IntoIterator<Item = T>) {
    let mut held: Option<HashSet<T>> = None;
    for id in new_ids {
        if held.is_none() && ids.len() > SCAN_UP_TO {
            held = Some(ids.iter().copied().collect());
        }
        let new = match &mut held {
            Some(held) => held.insert(id),
            None => !ids.contains(&id),
        };
        if new {
            ids.push(id);
        }
    }
}

/// [`take_vllm_string_stops`] for a TokenSpeed request: the same split, on
/// the TokenSpeed proto's sampling params.
pub fn take_tokenspeed_string_stops(
    params: &mut tokenspeed_proto::SamplingParams,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) -> Vec<String> {
    let stops = std::mem::take(&mut params.stop);
    encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
    stops
}

/// Take the string stops off a vLLM request's sampling params: single-token
/// stops join `stop_token_ids`, and every taken string is returned for the
/// caller to match on the decoded output. Empty when the request has none.
pub fn take_vllm_string_stops(
    params: &mut vllm::SamplingParams,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) -> Vec<String> {
    let stops = std::mem::take(&mut params.stop);
    encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
    stops
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        hash::{Hash, Hasher},
    };

    use super::append_new_ids;

    thread_local! {
        static COMPARISONS: Cell<u64> = const { Cell::new(0) };
    }

    /// An id that counts every comparison and every hash taken of it.
    #[derive(Clone, Copy, Debug)]
    struct Counted(u32);

    impl PartialEq for Counted {
        fn eq(&self, other: &Self) -> bool {
            COMPARISONS.with(|count| count.set(count.get() + 1));
            self.0 == other.0
        }
    }

    impl Eq for Counted {}

    impl Hash for Counted {
        fn hash<H: Hasher>(&self, state: &mut H) {
            COMPARISONS.with(|count| count.set(count.get() + 1));
            self.0.hash(state);
        }
    }

    fn values(ids: &[Counted]) -> Vec<u32> {
        ids.iter().map(|id| id.0).collect()
    }

    #[test]
    fn a_new_id_joins_once_in_order_and_the_work_is_linear_in_both_lists() {
        // The held entries stay as they are, a duplicate among them included;
        // a new id joins once, in the order first seen.
        let mut ids = vec![Counted(5), Counted(5), Counted(9)];
        append_new_ids(&mut ids, [7, 5, 7, 3].map(Counted));
        assert_eq!(values(&ids), [5, 5, 9, 7, 3]);

        // `n` held copies of one id and `n` repeats of an id they do not
        // hold, at three sizes: every comparison and hash is counted.
        for n in [1_000_usize, 2_000, 4_000] {
            let mut ids = vec![Counted(0); n];
            COMPARISONS.with(|count| count.set(0));
            append_new_ids(&mut ids, (0..n).map(|_| Counted(1)));
            let work = COMPARISONS.with(Cell::get);
            assert_eq!(ids.len(), n + 1);
            let bound = 4 * u64::try_from(2 * n).expect("a small size");
            assert!(
                work <= bound,
                "{work} comparisons for {n} held and {n} new ids, over {bound}"
            );
        }
    }
}
