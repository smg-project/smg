//! EngineCore and TokenSpeed over ZMQ receive stop IDs only. The frontend must match
//! stop strings on decoded output with `StopSequenceDecoder`. The Router trims hidden matches.

use std::{collections::HashSet, hash::Hash, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use smg_grpc_client::{tokenspeed_proto, vllm_proto as vllm};
use tracing::{debug, warn};

/// Append new single-token stop IDs once in first-seen order so the engine can stop early.
/// Existing entries, including duplicates, stay intact. The flat list matches any one ID,
/// so adding pieces of a multi-token stop could end generation too soon.
/// Empty or unencodable strings add no IDs. Without a tokenizer no IDs are added.
pub fn encode_single_token_stops(
    stops: &[String],
    stop_token_ids: &mut Vec<u32>,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) {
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
            // Encode the literal stop without BOS/EOS wrapping.
            match tokenizer.encode(stop, false) {
                Ok(encoding) => match encoding.token_ids() {
                    [id] => Some(*id),
                    ids => {
                        // Stops are request text. Log only the token count or the encoding error.
                        debug!(
                            token_count = ids.len(),
                            "string stop is not single-token; handled by router-side stop decoder"
                        );
                        None
                    }
                },
                Err(e) => {
                    warn!(
                        error = %e,
                        "Failed to encode string stop sequence; relying on router-side stop decoder"
                    );
                    None
                }
            }
        });
    append_new_ids(stop_token_ids, single_token_ids);
}

/// A bounded scan avoids hashing and allocation for small lists. Building a set once
/// for larger lists keeps total work linear in both lists.
const SCAN_UP_TO: usize = 16;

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

/// The TokenSpeed equivalent of [`take_vllm_string_stops`].
pub fn take_tokenspeed_string_stops(
    params: &mut tokenspeed_proto::SamplingParams,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) -> Vec<String> {
    let stops = std::mem::take(&mut params.stop);
    encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
    stops
}

/// Remove and return all stop strings for the caller to match, or an empty list if absent.
/// [`encode_single_token_stops`] adds eligible IDs to the request.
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
        fmt::{self, Write as _},
        hash::{Hash, Hasher},
        sync::{Arc, Mutex},
    };

    use llm_tokenizer::{traits::Tokenizer, HuggingFaceTokenizer};
    use tracing::{
        field::{Field, Visit},
        span, Event, Metadata, Subscriber,
    };

    use super::{append_new_ids, encode_single_token_stops};

    thread_local! {
        static COMPARISONS: Cell<u64> = const { Cell::new(0) };
    }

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
        let mut ids = vec![Counted(5), Counted(5), Counted(9)];
        append_new_ids(&mut ids, [7, 5, 7, 3].map(Counted));
        assert_eq!(values(&ids), [5, 5, 9, 7, 3]);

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

    struct Capture(Arc<Mutex<Vec<String>>>);

    impl Subscriber for Capture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == "engine_zmq_adapter::stops"
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }

        fn enter(&self, _: &span::Id) {}

        fn exit(&self, _: &span::Id) {}
    }

    struct Fields(String);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            write!(self.0, " {}={value:?}", field.name()).unwrap();
        }
    }

    /// The vocabulary omits `<unk>` so an unknown word fails to encode.
    const TWO_WORDS: &str = r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "world": 1},
        "unk_token": "<unk>"}}"#;

    #[test]
    fn the_stop_events_write_the_count_and_the_error_but_not_the_stop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, TWO_WORDS).unwrap();
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let stops = ["hello world".to_owned(), "stranger".to_owned()];
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut ids = Vec::new();
        tracing::subscriber::with_default(Capture(Arc::clone(&events)), || {
            encode_single_token_stops(&stops, &mut ids, Some(&tokenizer));
        });

        assert!(ids.is_empty(), "neither stop is a single token: {ids:?}");
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 2, "{events:?}");
        assert!(events[0].contains(" token_count=2"), "{events:?}");
        assert!(events[1].contains(" error="), "{events:?}");
        for event in &*events {
            for stop in &stops {
                assert!(
                    !event.contains(stop.as_str()),
                    "an event writes the stop {stop:?}:{event}"
                );
            }
        }
    }
}
