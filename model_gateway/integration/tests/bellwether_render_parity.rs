//! Compare the gateway's chat prompt text and token IDs byte for byte with fixtures from
//! `smg-project/bellwether`, recorded with the checkpoint's template at a pinned Hugging Face
//! revision. `process_chat_messages` returns the prompt text without the deferred encoding.
//! Encoding the text flat matches the gateway's tokenize step for text renderers, but may
//! give different IDs for a segment-aware renderer.
//!
//! Point `BELLWETHER_FIXTURES` at the output of `bellwether unpack` (default `fixtures-plain/`).
//! If unset, the parity test prints a skip notice and passes. Use plain JSON Lines under
//! each model's directory alongside `manifest.toml` and `sets.toml`. Compressed sets and Git
//! LFS pointers fail the run. Render files and case counts must agree with `sets.toml`.
//!
//! Unlisted differences and stale entries in [`KNOWN_DIFFERENCES`] fail the run.
//! Tokenizer load failures do not stop comparisons of other models. See [`KNOWN_UNLOADED`].
//!
//! The same pass checks each loaded model's thinking switch ([`thinking_switch`]): one user
//! turn with the switch on, off and absent, rendered as the gateway renders it, must leave the
//! prompt where the gateway's thinking switch says the model starts. Unlisted disagreements and
//! stale entries in [`KNOWN_THINKING_DIFFERENCES`] fail the run.
//!
//! The test prints the path to `bellwether_render_parity.txt` under `BELLWETHER_REPORT_DIR`
//! (default `target/tmp`). The report includes set counts, differences with any listed reasons,
//! the summary and failures. Stdout normally shows model summaries, the first unlisted
//! differences per model, a count of models without render sets and totals.
//! Set `BELLWETHER_VERBOSE` to a nonempty value other than `0` to echo the comparisons and summary.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    num::NonZeroUsize,
    ops::Bound,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use llm_tokenizer::{
    chat_template::{ThinkingKeyName, ThinkingToggle},
    create_tokenizer,
    traits::{ChatRenderer, Tokenizer},
    MockTokenizer,
};
use openai_protocol::{chat::ChatCompletionRequest, validated::Normalizable};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use smg::routers::grpc::utils::{
    chat_reasoning_starts_in_rendered_prefill, process_chat_messages, request_as_rendered,
};
use smg_test_harness::hub_fetch::{
    answered, cached_download, fetch, rate_limit_wait, RATE_LIMITED_TRIES, RATE_LIMIT_WINDOW,
    TRANSPORT_ERROR_LONGEST_WAIT, TRANSPORT_ERROR_RETRIES, TRANSPORT_ERROR_WAIT,
};
use validator::Validate;

const FIXTURES_ENV: &str = "BELLWETHER_FIXTURES";
const CACHE_DIR: &str = ".tokenizer_cache/bellwether";
const VERBOSE_ENV: &str = "BELLWETHER_VERBOSE";
const REPORT_DIR_ENV: &str = "BELLWETHER_REPORT_DIR";
const REPORT_FILE: &str = "bellwether_render_parity.txt";
/// In nonverbose mode, limit unlisted differences per model and lines per failure after its header.
const SHOWN: usize = 20;
const KINDS: [&str; 1] = ["render"];
/// Bellwether includes this hand-written set for every model, even when sampling benchmarks.
const HAND_WRITTEN_SET: &str = "common";
const LFS_POINTER: &[u8] = b"version https://git-lfs.github.com/spec/v1";

/// Give the cause and tracking reference for each known difference. See [`Listed`] for key
/// formats and [`Report::healed`] and [`Report::gone`] for when to remove an entry.
const KNOWN_DIFFERENCES: &[(&str, &str)] = &[
    (
        "deepseek-v3.1/render/bfcl-*",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.1/render/hermes-func-calling-*",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.1/render/hermes-glaive-func-calling-*",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.1/render/swebench-*",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.1/render/tools-declared-user-asks",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.1/render/tools-schema-with-defs",
        "the checkpoint's template never reads the request's tools and the reference is \
         its own render; the gateway writes the family's tools block into the system prompt \
         as the engines' tool chat templates do (smg-project/smg#3946)",
    ),
    (
        "deepseek-v3.2-exp/render/continue-final-message",
        "the engine's copy of this checkpoint's encoder, which the gateway ports, reads no \
         `continue_final_message` (its per-message `wo_eos` route is never set from a chat \
         request): the vendor-code reference renders the final assistant message closed, with \
         the end token; the gateway continues it, the message's text after the generation \
         header, as the serving engine's prefix append does (smg-project/smg#2434, the rule \
         of smg-project/smg#4280)",
    ),
    (
        "deepseek-v3.2/render/continue-final-message",
        "the checkpoint's own prompt encoder, which the gateway ports (smg-project/smg#1373), \
         reads no `continue_final_message`: the vendor-code reference renders the final \
         assistant message closed (the thought's closer, the response, the end of the \
         message), while the gateway appends the prefill after the generation prompt as the \
         serving engine's prefill path does; the same class as kimi-k3's entry",
    ),
    (
        "deepseek-v4-flash/render/continue-final-message",
        "the engine's copy of this checkpoint's encoder, which the gateway ports, reads no \
         `continue_final_message` (its per-message `wo_eos` route is never set from a chat \
         request): the vendor-code reference renders the final assistant message closed (an \
         empty thought, the text, the end token); the gateway continues it, the message's \
         text after the generation header, as the serving engine's prefix append does \
         (smg-project/smg#2434, the rule of smg-project/smg#4280)",
    ),
    (
        "deepseek-v4.1-flash/render/continue-final-message",
        "the engine's copy of this checkpoint's encoder, which the gateway ports, reads no \
         `continue_final_message`: the vendor-code reference renders the final assistant \
         message closed, with the end token; the gateway's port continues it through the \
         encoder's own `wo_eos` route (no end token, no header; smg-project/smg#2524), the \
         shape the template-oracle record of this case rendered",
    ),
    (
        "deepseek-v4.1-flash/render/hermes-func-calling-*",
        "the checkpoint's own encoder, which this renderer follows and the engines port, \
         parses a history call's `arguments` string into one DSML parameter per key; the \
         checkpoint's Jinja template cannot read JSON text and writes the string whole as a \
         single `arguments` parameter, so the reference is the template's own rendering of \
         a call history, not the encoder's (the single-turn set under this prefix matches)",
    ),
    (
        "deepseek-v4.1-flash/render/hermes-glaive-func-calling-*",
        "the checkpoint's own encoder, which this renderer follows and the engines port, \
         parses a history call's `arguments` string into one DSML parameter per key; the \
         checkpoint's Jinja template cannot read JSON text and writes the string whole as a \
         single `arguments` parameter, so the reference is the template's own rendering of \
         a call history, not the encoder's (the cases without a call history match)",
    ),
    (
        "granite-4.1-3b-llmon-preview/render/*",
        "the checkpoint's template draws a two-character nonce after every role with Jinja's \
         `random` filter; the reference holds one unseeded draw (112 distinct nonces across \
         the 24 cases), so no render reproduces it byte for byte (the gateway's renderer \
         draws afresh too, as the reference did)",
    ),
    (
        "hermes-4-14b/render/hermes-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "hermes-4-14b/render/hermes-glaive-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "inkling-2-mini/render/thinking-kwarg-off",
        "the format has no thinking switch (its effort is a prompt line, not a toggle) and \
         the gateway's native encoder refuses a template argument it does not read, \
         `enable_thinking` here, where the reference is a render of the template the \
         checkpoint ships",
    ),
    (
        "inkling-2-mini/render/thinking-kwarg-on",
        "the format has no thinking switch (its effort is a prompt line, not a toggle) and \
         the gateway's native encoder refuses a template argument it does not read, \
         `enable_thinking` here, where the reference is a render of the template the \
         checkpoint ships",
    ),
    (
        "inkling-2-mini/render/tools-call-arguments-object",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-mini/render/tools-history-content-and-call",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-mini/render/tools-history-parallel-calls",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-mini/render/tools-history-results-reordered",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-mini/render/tools-history-single-call",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-small/render/native-parallel-calls-history",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call and an empty text message \
         before the call; the gateway's native encoder follows the model's request format \
         instead, where a call carries its name in its JSON alone (crates/tokenizer/README.md; \
         pinned by `tools_use_sorted_native_json_and_http_author_rules`), and writes no text \
         message for a turn whose content is empty beside its call",
    ),
    (
        "inkling-2-small/render/native-reasoning-effort-number",
        "the gateway's native encoder writes the effort line with two decimals, a tie going \
         to the even digit, so 0.125 reads 0.12 (pinned by \
         `effort_follows_leading_system_and_has_no_assistant_opener`); the reference, the \
         render of the template the checkpoint ships, reads 0.125",
    ),
    (
        "inkling-2-small/render/native-tool-call-and-result",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call and an empty text message \
         before the call; the gateway's native encoder follows the model's request format \
         instead, where a call carries its name in its JSON alone (crates/tokenizer/README.md; \
         pinned by `tools_use_sorted_native_json_and_http_author_rules`), and writes no text \
         message for a turn whose content is empty beside its call",
    ),
    (
        "inkling-2-small/render/thinking-kwarg-off",
        "the format has no thinking switch (its effort is a prompt line, not a toggle) and \
         the gateway's native encoder refuses a template argument it does not read, \
         `enable_thinking` here, where the reference is a render of the template the \
         checkpoint ships",
    ),
    (
        "inkling-2-small/render/thinking-kwarg-on",
        "the format has no thinking switch (its effort is a prompt line, not a toggle) and \
         the gateway's native encoder refuses a template argument it does not read, \
         `enable_thinking` here, where the reference is a render of the template the \
         checkpoint ships",
    ),
    (
        "inkling-2-small/render/tools-call-arguments-object",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-small/render/tools-history-content-and-call",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-small/render/tools-history-parallel-calls",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-small/render/tools-history-results-reordered",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling-2-small/render/tools-history-single-call",
        "the reference is the render of the template the checkpoint ships, which writes the \
         tool's name as an author in the header of a history call; the gateway's native \
         encoder follows the model's request format instead, where a call carries its name \
         in its JSON alone (crates/tokenizer/README.md; pinned by \
         `tools_use_sorted_native_json_and_http_author_rules`)",
    ),
    (
        "inkling/render/native-tool-result-name-given-wins",
        "the request names the tool result `weather_lookup` and the reference writes that \
         name as the result's author; the gateway's tool message carries no name \
         (crates/protocols/src/chat.rs), so the render falls back to the matched call's \
         name, `get_weather`",
    ),
    (
        "jais-3-32b-fp8/render/native-think-field-variants",
        "the request gives each past turn's thought under `think`, `think_fast` or \
         `think_faster`, keys the template reads; the gateway reads a turn's thought from \
         `reasoning_content` or `reasoning` alone (crates/protocols/src/chat.rs), so the \
         template refuses the turn for want of a thinking key",
    ),
    (
        "kimi-k3/render/continue-final-message",
        "the checkpoint's own encoder, which the gateway ports (smg-project/smg#1968), reads no \
         `continue_final_message`: the vendor-code reference renders the final assistant \
         message closed (an empty thought, the response, the end of the message), while the \
         gateway appends the prefill after the generation prompt as the serving engine's \
         prefix append does (smg-project/smg#2434)",
    ),
    (
        "kolibri-1/render/native-thinking-field-in-tool-loop",
        "the request gives a past turn's thought under `thinking`, the key the template \
         reads; the gateway reads a turn's thought from `reasoning_content` or `reasoning` \
         alone (crates/protocols/src/chat.rs), so the template renders the thought empty",
    ),
    (
        "llama-xlam-2-8b-fc-r/render/hermes-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "llama-xlam-2-8b-fc-r/render/hermes-glaive-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "longcat-2.5/render/native-observation-of-named-results",
        "the request names the tool result and the template writes that name in front of \
         it; the gateway's tool message carries no name (crates/protocols/src/chat.rs), so \
         the template writes none",
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-basketball/render/thinking-history-with-reasoning-content",
        "both sides hand this template the assistant turn's text as a parts list; its \
         reasoning-content branch joins the list to the thought with `~`, which Jinja2 \
         writes as Python's repr and minijinja in its own spelling, the operator the \
         gateway's Python spelling cannot hook (crates/tokenizer/src/chat_template.rs); \
         the cases that print the list through `string` match",
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-tennis/render/*",
        "the gateway hands this template the text of an assistant or system turn as a \
         parts list, which the template prints as JSON where the reference run had the \
         string",
    ),
    (
        "otel-2.0-llm-31b-it/render/native-tool-result-name-fallbacks",
        "the request names the tool result and the template writes that name; the \
         gateway's tool message carries no name (crates/protocols/src/chat.rs), so the \
         template falls back to `unknown`",
    ),
    (
        "qwen2.5-7b-instruct-1m/render/hermes-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "qwen2.5-7b-instruct-1m/render/hermes-glaive-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "qwq-32b/render/hermes-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "qwq-32b/render/hermes-glaive-func-calling-*",
        "the gateway parses tool-call arguments into objects before rendering and this \
         template writes them as the API's string, so a call in the history renders \
         differently (smg-project/smg#2783)",
    ),
    (
        "seed-oss-36b-instruct/render/native-parallel-calls",
        "the request's history call carries no `id`; the gateway's call type requires one \
         (crates/protocols/src/common.rs), so the gateway refuses the request where the \
         reference renders the turn",
    ),
    (
        "seed-oss-36b-instruct/render/native-past-call-behind-a-thought-and-text",
        "the request's history call carries no `id`; the gateway's call type requires one \
         (crates/protocols/src/common.rs), so the gateway refuses the request where the \
         reference renders the turn",
    ),
    (
        "seed-oss-36b-instruct/render/native-past-call-typed-arguments",
        "the request's history call carries no `id`; the gateway's call type requires one \
         (crates/protocols/src/common.rs), so the gateway refuses the request where the \
         reference renders the turn",
    ),
    (
        "step-5-preview/render/native-history-call-list-and-lines",
        "the request's history call carries no `id`; the gateway's call type requires one \
         (crates/protocols/src/common.rs), so the gateway refuses the request where the \
         reference renders the turn",
    ),
    (
        "step-5-preview/render/native-tool-without-parameters",
        "the request's tool declares no parameters; the gateway hands the template `null` \
         for them (crates/protocols/src/common.rs, `Function::parameters`) and the template \
         writes the key, where the reference, handed the tool as the request gives it, \
         leaves the key out",
    ),
    (
        "userlm-2.0/render/native-continue-final-user-message",
        "the request continues a final user message; the gateway continues a final \
         assistant message alone (`continues_final_assistant`, crates/protocols/src/chat.rs), \
         so it renders the user turn closed, where the reference leaves it open",
    ),
];
/// Give the cause of each thinking-switch disagreement that is intended (see
/// [`thinking_switch`]). Keys take the forms of [`Listed`] with `thinking` in the place of
/// `render`: `<slug>/thinking/<request>` names one request of one model, `<slug>/thinking/*`
/// every request of a model, and `*/thinking/<request>` one request of every model. An unlisted
/// disagreement, an entry no disagreement counts for while it covers a request that rendered,
/// and an entry of a loaded model that covers no request asked fail the run (see
/// [`Report::thinking_failures`]).
const KNOWN_THINKING_DIFFERENCES: &[(&str, &str)] = &[
    (
        "baichuan-m2-32b/thinking/*",
        "the template's `thinking_mode` takes `on` and `off` and renders MiniMax M3's `enabled` \
         and `disabled`, the words the gateway's tri-state switch writes and reads, as an absent \
         switch, so the gateway reads a switch no request it makes moves",
    ),
    (
        "k2-v2-instruct/thinking/*",
        "the template's default `medium` effort opens `<think_fast>`, a think block this \
         check's `<think>` test does not read, and the switch is on as the source's `high` \
         branch (`<think>`) reads it, so the model starts inside the block it is in",
    ),
    (
        "kanana-2-3b-instruct/thinking/*",
        "the template's `thinking_mode` takes `no_think` (its default, an empty thought) and \
         `auto`, and opens the thought for any other word, MiniMax M3's `disabled` included, \
         while the gateway's tri-state switch writes and reads M3's words",
    ),
    (
        "qwen3.8-2.4t-a95b/thinking/enable_thinking-off",
        "the template refuses `enable_thinking: false` (\"Disabling thinking is not \
         supported\"), so the gateway answers that request with the template's error",
    ),
];
/// List tokenizer load failures with their cause and tracking reference. An unlisted failure
/// or a listed model whose tokenizer loads fails the run.
const KNOWN_UNLOADED: &[(&str, &str)] = &[
    (
        "c4ai-command-a-03-2025",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "c4ai-command-r-v01",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "command-a-reasoning-08-2025",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "functiongemma-270m-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-1.1-2b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-2-2b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3-12b-it-qat-q4-0-unquantized",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3-1b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3-1b-it-qat-q4-0-unquantized",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3-270m-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3-4b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "gemma-3n-e2b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-3.2-11b-vision-instruct",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-3.2-1b-instruct",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-3.3-70b-instruct",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-4-maverick-17b-128e-instruct",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-4-scout-17b-16e",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-4-scout-17b-16e-instruct",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-guard-3-1b",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "llama-guard-4-12b",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "medgemma-27b-it",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
    (
        "skywork-or1-32b-preview",
        "a gated repository: the job runs without a Hugging Face token, so the tokenizer \
         files behind the gate are not fetched (bellwether recorded the group with its \
         own secret)",
    ),
];

/// For display, prefer the exact ID, then the first covering entry in key order.
fn known_reason<'a>(known: &BTreeMap<&'a str, &'a str>, id: &str, set: &str) -> Option<&'a str> {
    known.get(id).copied().or_else(|| {
        known
            .iter()
            .find(|(entry, _)| Listed::of(entry).covers(id, set))
            .map(|(_, reason)| *reason)
    })
}

/// A difference counts for its exact ID if listed, otherwise for the sole covering entry.
/// If several entries overlap without an exact ID, the difference keeps none of them live.
/// [`known_reason`] can pick a reason to display, but the case cannot tell which cause remains.
fn counting_entry<'a>(known: &BTreeMap<&'a str, &'a str>, id: &str, set: &str) -> Option<&'a str> {
    if let Some((entry, _)) = known.get_key_value(id) {
        return Some(*entry);
    }
    let mut covering = known
        .keys()
        .copied()
        .filter(|entry| Listed::of(entry).covers(id, set));
    let first = covering.next()?;
    covering.next().is_none().then_some(first)
}

/// Choose a key that matches the scope of one cause.
/// - `<slug>/render/<name>` names one case.
/// - A trailing `*` covers a model or family of sets by ID prefix.
/// - A leading `*` covers a hand-written case across models, e.g. `*/render/no-generation-prompt`.
/// - `<slug>/render/<set>.jsonl` covers a benchmark set whose IDs need not start with its name.
#[derive(Clone, Copy)]
enum Listed<'e> {
    Id(&'e str),
    Prefix(&'e str),
    Set(&'e str),
    Suffix(&'e str),
}

impl<'e> Listed<'e> {
    fn of(entry: &'e str) -> Self {
        if let Some(set) = entry.strip_suffix(".jsonl") {
            Self::Set(set)
        } else if let Some(prefix) = entry.strip_suffix('*') {
            Self::Prefix(prefix)
        } else if let Some(suffix) = entry.strip_prefix('*') {
            Self::Suffix(suffix)
        } else {
            Self::Id(entry)
        }
    }

    /// Pass `set` as `<slug>/<kind>/<set>`, without the file extension.
    fn covers(self, id: &str, set: &str) -> bool {
        match self {
            Self::Id(entry) => id == entry,
            Self::Prefix(prefix) => id.starts_with(prefix),
            Self::Set(entry) => set == entry,
            Self::Suffix(suffix) => id.ends_with(suffix),
        }
    }
}

/// `<slug>/manifest.toml` pins the model and revision for its fixtures.
#[derive(Deserialize)]
struct Manifest {
    model: String,
    revision: String,
}

/// One line of `<slug>/render/<set>.jsonl` per bellwether's `case.schema.json`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    id: String,
    kind: String,
    model: String,
    request: Value,
    reference: Reference,
    #[serde(default)]
    witnesses: Option<Value>,
}

#[derive(Deserialize)]
struct Reference {
    source: String,
    input_ids: Vec<u32>,
    text: String,
    #[serde(default)]
    provenance: Value,
}

/// Only the case count matters here in each `[<kind>.<set>]` table of `sets.toml`.
#[derive(Deserialize)]
struct SetTable {
    cases: usize,
}

struct Rendered {
    text: String,
    ids: Vec<u32>,
}

#[derive(Default)]
struct Tally {
    cases: usize,
    differ: usize,
    listed: usize,
    /// Model-specific entries flagged by `Report::healed` or `Report::gone`.
    stale: usize,
    witnessed: usize,
}

impl fmt::Display for Tally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} cases compared, {} match, {} differ, {} listed, {} unlisted, {} stale, {} carry \
             engine witnesses",
            self.cases,
            self.cases - self.differ,
            self.differ,
            self.listed,
            self.differ - self.listed,
            self.stale,
            self.witnessed
        )
    }
}

#[derive(Default)]
struct Shown {
    lines: String,
    unlisted: usize,
}

impl Shown {
    fn unlisted(&mut self, line: &str) {
        self.unlisted += 1;
        if self.unlisted <= SHOWN {
            self.lines.push_str(line);
        }
    }

    fn text(mut self, slug: &str) -> String {
        if self.unlisted > SHOWN {
            self.lines.push_str(&format!(
                "  ... and {} more unlisted differences of {slug}, every one in the per-case \
                 report\n",
                self.unlisted - SHOWN
            ));
        }
        self.lines
    }
}

/// Use `print!` so the test harness captures output unless run with `--nocapture`.
struct Stdout;

impl Write for Stdout {
    #[expect(
        clippy::print_stdout,
        reason = "the per-model lines are test diagnostic output"
    )]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        print!("{}", String::from_utf8_lossy(buf));
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stdout().flush()
    }
}

struct Output<'a> {
    stdout: &'a mut dyn Write,
    report: &'a mut dyn Write,
    verbose: bool,
}

impl Output<'_> {
    fn model(&mut self, compared: &Compared) -> io::Result<()> {
        self.report.write_all(compared.lines.as_bytes())?;
        if self.verbose {
            return self.stdout.write_all(compared.lines.as_bytes());
        }
        if compared.has_sets {
            writeln!(self.stdout, "{}", compared.summary)?;
            self.stdout.write_all(compared.shown.as_bytes())?;
        }
        Ok(())
    }

    fn finish(
        &mut self,
        summaries: &[String],
        without_sets: usize,
        totals: &str,
    ) -> io::Result<()> {
        let mut summary = String::from("summary:\n");
        for line in summaries {
            summary.push_str(&format!("  {line}\n"));
        }
        summary.push_str(totals);
        summary.push('\n');
        self.report.write_all(summary.as_bytes())?;
        if self.verbose {
            return self.stdout.write_all(summary.as_bytes());
        }
        if without_sets > 0 {
            writeln!(self.stdout, "{without_sets} models without render sets")?;
        }
        writeln!(self.stdout, "{totals}")
    }
}

#[derive(Default)]
struct Report {
    /// Each model whose render sets were read.
    loaded_slugs: BTreeSet<String>,
    /// `<slug>/render/<set>` of each set read.
    sets_read: BTreeSet<String>,
    set_of_difference: BTreeMap<String, String>,
    /// The id of every case compared.
    seen: BTreeSet<String>,
    differences: BTreeMap<String, String>,
    witnessed: usize,
    unloaded: Vec<(String, String)>,
    /// Each mismatch is (`<slug>/render/<set>`, count read, count listed).
    /// `None` means a missing file or a missing `sets.toml` entry, respectively.
    mismatches: Vec<(String, Option<usize>, Option<usize>)>,
    /// Keep each model's first unlisted differences separate when merging reports.
    shown: Shown,
    /// `<slug>/thinking/<request>` of every request the thinking check asked.
    thinking_asked: BTreeSet<String>,
    /// `<slug>/thinking/<request>` of every request that rendered, so was compared.
    thinking_compared: BTreeSet<String>,
    /// Each thinking request whose prompt and thinking switch disagree, with why.
    thinking_differences: BTreeMap<String, String>,
}

impl Report {
    fn record(
        &mut self,
        fixture: &Fixture,
        set: &str,
        outcome: Result<(), String>,
        tally: &mut Tally,
        known: &BTreeMap<&str, &str>,
        lines: &mut String,
    ) {
        self.seen.insert(fixture.id.clone());
        tally.cases += 1;
        if fixture.witnesses.is_some() {
            tally.witnessed += 1;
            self.witnessed += 1;
        }
        if let Err(why) = outcome {
            tally.differ += 1;
            let line = format!(
                "  differs {} (reference {}): {why}\n",
                fixture.id, fixture.reference.source
            );
            lines.push_str(&line);
            match known_reason(known, &fixture.id, set) {
                Some(reason) => {
                    tally.listed += 1;
                    lines.push_str(&format!("          known: {reason}\n"));
                }
                None => self.shown.unlisted(&line),
            }
            self.set_of_difference
                .insert(fixture.id.clone(), set.to_string());
            self.differences.insert(fixture.id.clone(), why);
        }
    }

    /// Keep one model's thinking check: its lines and disagreements in the per-case report, an
    /// unlisted disagreement among the model's first unlisted differences. Return its summary.
    fn record_thinking(
        &mut self,
        thinking: Thinking,
        known: &BTreeMap<&str, &str>,
        lines: &mut String,
    ) -> String {
        lines.push_str(&thinking.lines);
        let mut listed = 0;
        let differ = thinking.differences.len();
        for (id, why) in thinking.differences {
            let line = format!("  thinking differs {id}: {why}\n");
            lines.push_str(&line);
            match known_reason(known, &id, "") {
                Some(reason) => {
                    listed += 1;
                    lines.push_str(&format!("          known: {reason}\n"));
                }
                None => self.shown.unlisted(&line),
            }
            self.thinking_differences.insert(id, why);
        }
        let unrendered = if thinking.unrendered > 0 {
            format!(", {} not rendered", thinking.unrendered)
        } else {
            String::new()
        };
        let summary = format!(
            "{}: {} requests on {} prompts, {differ} differ, {listed} listed{unrendered}",
            thinking.switch,
            thinking.asked.len(),
            thinking.prompts
        );
        self.thinking_asked.extend(thinking.asked);
        self.thinking_compared.extend(thinking.compared);
        summary
    }

    fn set_of(&self, id: &str) -> &str {
        self.set_of_difference.get(id).map_or("", String::as_str)
    }

    fn merge(&mut self, other: Report) {
        self.loaded_slugs.extend(other.loaded_slugs);
        self.sets_read.extend(other.sets_read);
        self.set_of_difference.extend(other.set_of_difference);
        self.seen.extend(other.seen);
        self.differences.extend(other.differences);
        self.witnessed += other.witnessed;
        self.unloaded.extend(other.unloaded);
        self.mismatches.extend(other.mismatches);
        self.thinking_asked.extend(other.thinking_asked);
        self.thinking_compared.extend(other.thinking_compared);
        self.thinking_differences.extend(other.thinking_differences);
    }

    /// The thinking check's failures: a disagreement [`KNOWN_THINKING_DIFFERENCES`] does not
    /// list, an entry no disagreement counts for (under [`counting_entry`]) while it covers a
    /// request that rendered, and an entry that covers no request asked although its model loaded
    /// (a `*/thinking/<request>` entry: although any model loaded). An entry that covers only
    /// requests that did not render is left alone, a refusal saying nothing of agreement, and so
    /// is an entry of a model this run did not load, as [`Self::holds`] leaves a render entry.
    fn thinking_failures(&self, known: &BTreeMap<&str, &str>) -> Vec<String> {
        let mut failures = Vec::new();
        let unexpected: Vec<String> = self
            .thinking_differences
            .iter()
            .filter(|(id, _)| known_reason(known, id, "").is_none())
            .map(|(id, why)| format!("{id}: {why}"))
            .collect();
        if !unexpected.is_empty() {
            failures.push(format!(
                "thinking requests whose prompt and thinking switch disagree, not listed in \
                 KNOWN_THINKING_DIFFERENCES: {}:\n{}",
                unexpected.len(),
                unexpected.join("\n")
            ));
        }
        let live: BTreeSet<&str> = self
            .thinking_differences
            .keys()
            .filter_map(|id| counting_entry(known, id, ""))
            .collect();
        let covers = |ids: &BTreeSet<String>, entry: &str| {
            ids.iter().any(|id| Listed::of(entry).covers(id, ""))
        };
        let asked = |entry: &str| covers(&self.thinking_asked, entry);
        let healed: Vec<&str> = known
            .keys()
            .copied()
            .filter(|entry| covers(&self.thinking_compared, entry) && !live.contains(entry))
            .collect();
        if !healed.is_empty() {
            failures.push(format!(
                "listed in KNOWN_THINKING_DIFFERENCES but agreeing now; remove: {}",
                healed.join(", ")
            ));
        }
        let loaded = |entry: &str| match Listed::of(entry) {
            Listed::Suffix(_) => !self.loaded_slugs.is_empty(),
            _ => entry
                .split('/')
                .next()
                .is_some_and(|slug| self.loaded_slugs.contains(slug)),
        };
        let gone: Vec<&str> = known
            .keys()
            .copied()
            .filter(|entry| loaded(entry) && !asked(entry))
            .collect();
        if !gone.is_empty() {
            failures.push(format!(
                "listed in KNOWN_THINKING_DIFFERENCES but covering no thinking request asked; \
                 remove or rename: {}",
                gone.join(", ")
            ));
        }
        failures
    }

    fn failures(
        &self,
        root: &Path,
        known: &BTreeMap<&str, &str>,
        known_unloaded: &BTreeMap<&str, &str>,
    ) -> Vec<String> {
        let mut failures = Vec::new();
        let unlisted: Vec<String> = self
            .unloaded
            .iter()
            .filter(|(slug, _)| !known_unloaded.contains_key(slug.as_str()))
            .map(|(slug, why)| format!("{slug}: {why}"))
            .collect();
        if !unlisted.is_empty() {
            failures.push(format!(
                "models not compared, because their tokenizer did not load:\n{}",
                unlisted.join("\n")
            ));
        }
        let loads_now: Vec<&str> = known_unloaded
            .keys()
            .copied()
            .filter(|slug| self.loaded_slugs.contains(*slug))
            .collect();
        if !loads_now.is_empty() {
            failures.push(format!(
                "listed in KNOWN_UNLOADED but their tokenizer loads now; remove: {}",
                loads_now.join(", ")
            ));
        }
        if !self.mismatches.is_empty() {
            let sets: Vec<String> = self
                .mismatches
                .iter()
                .map(|(set, read, listed)| format!("{set}: {}", counts(*read, *listed)))
                .collect();
            failures.push(format!(
                "sets whose cases read are not the cases sets.toml lists:\n{}",
                sets.join("\n")
            ));
        }
        if self.seen.is_empty() && self.unloaded.is_empty() {
            failures.push(format!(
                "no render case under {}: every <slug>/render directory is missing or empty",
                root.display()
            ));
        }
        let unexpected: Vec<(&str, &str)> = self
            .differences
            .iter()
            .filter(|(id, _)| known_reason(known, id, self.set_of(id)).is_none())
            .map(|(id, why)| (id.as_str(), why.as_str()))
            .collect();
        if !unexpected.is_empty() {
            let mut per_model: BTreeMap<&str, usize> = BTreeMap::new();
            for (id, _) in &unexpected {
                *per_model
                    .entry(id.split('/').next().unwrap_or_default())
                    .or_default() += 1;
            }
            let models: Vec<String> = per_model
                .iter()
                .map(|(slug, count)| format!("{slug} {count}"))
                .collect();
            let cases: Vec<String> = unexpected
                .iter()
                .map(|(id, why)| format!("{id}: {why}"))
                .collect();
            failures.push(format!(
                "differences not listed in KNOWN_DIFFERENCES: {} ({}):\n{}",
                unexpected.len(),
                models.join(", "),
                cases.join("\n")
            ));
        }
        let healed = self.healed(known);
        if !healed.is_empty() {
            failures.push(format!(
                "listed in KNOWN_DIFFERENCES but matching the reference now; remove: {}",
                healed.join(", ")
            ));
        }
        let gone = self.gone(known);
        if !gone.is_empty() {
            failures.push(format!(
                "listed in KNOWN_DIFFERENCES but no longer among the loaded fixtures; remove or \
                 rename: {}",
                gone.join(", ")
            ));
        }
        failures
    }

    /// A set entry counts as seen even for an empty file. Other entries need a compared case.
    fn seen_listed(&self, listed: Listed<'_>) -> bool {
        match listed {
            Listed::Id(id) => self.seen.contains(id),
            Listed::Set(set) => self.sets_read.contains(set),
            Listed::Prefix(prefix) => self
                .seen
                .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
                .next()
                .is_some_and(|id| id.starts_with(prefix)),
            Listed::Suffix(suffix) => self.seen.iter().any(|id| id.ends_with(suffix)),
        }
    }

    /// A seen entry heals when no difference counts for it under [`counting_entry`],
    /// even if some cases it covers still differ.
    fn healed<'k>(&self, known: &BTreeMap<&'k str, &'k str>) -> Vec<&'k str> {
        let live: BTreeSet<&str> = self
            .differences
            .keys()
            .filter_map(|id| counting_entry(known, id, self.set_of(id)))
            .collect();
        known
            .keys()
            .copied()
            .filter(|entry| self.seen_listed(Listed::of(entry)) && !live.contains(entry))
            .collect()
    }

    /// An unseen entry is stale only if [`Self::holds`] puts it in scope for this run.
    fn gone<'k>(&self, known: &BTreeMap<&'k str, &'k str>) -> Vec<&'k str> {
        known
            .keys()
            .copied()
            .filter(|entry| {
                let listed = Listed::of(entry);
                self.holds(listed) && !self.seen_listed(listed)
            })
            .collect()
    }

    /// Sampling (`bellwether unpack --sample-sets`) keeps one benchmark set in N by ID.
    /// An unseen entry may belong to an omitted set. Check suffixes if any model loaded and
    /// set entries if the file was read. Within the same model and kind, check a prefix if it
    /// starts with a read set name or vice versa. Check an ID if its case name starts with a
    /// read set name or if it looks hand-written and we read `common`.
    fn holds(&self, listed: Listed<'_>) -> bool {
        let entry = match listed {
            Listed::Suffix(_) => return !self.loaded_slugs.is_empty(),
            Listed::Set(set) => return self.sets_read.contains(set),
            Listed::Id(entry) | Listed::Prefix(entry) => entry,
        };
        let (dir, rest) = entry
            .match_indices('/')
            .nth(1)
            .map_or((entry, ""), |(at, _)| entry.split_at(at + 1));
        let mut sets = self
            .sets_read
            .range::<str, _>((Bound::Included(dir), Bound::Unbounded))
            .map_while(|set| set.strip_prefix(dir));
        match listed {
            Listed::Prefix(_) => sets.any(|set| set.starts_with(rest) || rest.starts_with(set)),
            _ => {
                sets.any(|set| rest.starts_with(set))
                    || (!is_benchmark_case(rest)
                        && self.sets_read.contains(&format!("{dir}{HAND_WRITTEN_SET}")))
            }
        }
    }
}

/// Treat a case name ending in `-<n>` as a benchmark case. Hand-written names lack this
/// suffix, so a missing name can still be checked against [`HAND_WRITTEN_SET`].
fn is_benchmark_case(name: &str) -> bool {
    name.rsplit_once('-')
        .is_some_and(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

#[test]
#[expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the skip notice and the per-case report's path are test diagnostic output"
)]
fn render_fixtures_match_the_reference_byte_for_byte() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; point it at the tree `bellwether unpack` writes"
        );
        return;
    };
    let manifests = read_manifests(&root).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        !manifests.is_empty(),
        "no <slug>/manifest.toml under {}",
        root.display()
    );
    let packed = packed_sets(&root, &manifests).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        packed.is_empty(),
        "{FIXTURES_ENV}={} is not the tree `bellwether unpack` writes: {} fixture sets under it \
         are compressed or Git LFS pointers (the first is {}), and this test reads plain JSON \
         Lines only. Run `bellwether unpack --fixtures <bellwether checkout>/fixtures --out \
         <dir>` and point {FIXTURES_ENV} at <dir>",
        root.display(),
        packed.len(),
        packed[0].display()
    );

    let known: BTreeMap<&str, &str> = KNOWN_DIFFERENCES.iter().copied().collect();
    let known_thinking: BTreeMap<&str, &str> = KNOWN_THINKING_DIFFERENCES.iter().copied().collect();
    let known_unloaded: BTreeMap<&str, &str> = KNOWN_UNLOADED.iter().copied().collect();
    let verbose = verbose();
    let (path, mut file) = report_file().unwrap_or_else(|e| panic!("{e}"));
    let mut stdout = Stdout;
    let report = compare(
        &root,
        &manifests,
        &known,
        &known_thinking,
        load_tokenizer,
        &mut Output {
            stdout: &mut stdout,
            report: &mut file,
            verbose,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut failures = report.failures(&root, &known, &known_unloaded);
    failures.extend(report.thinking_failures(&known_thinking));
    for failure in &failures {
        writeln!(file, "{failure}")
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
    }
    file.flush()
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
    println!("per-case report: {}", path.display());
    let message = if verbose {
        failures.join("\n")
    } else {
        let capped: Vec<String> = failures
            .iter()
            .map(|failure| capped(failure, SHOWN, &path))
            .collect();
        capped.join("\n")
    };
    assert!(failures.is_empty(), "{message}");
}

fn verbose() -> bool {
    std::env::var(VERBOSE_ENV).is_ok_and(|value| !value.is_empty() && value != "0")
}

fn report_file() -> Result<(PathBuf, BufWriter<fs::File>), String> {
    let dir = std::env::var_os(REPORT_DIR_ENV)
        .map_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")), PathBuf::from);
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(REPORT_FILE);
    let file =
        fs::File::create(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    Ok((path, BufWriter::new(file)))
}

fn capped(failure: &str, shown: usize, report: &Path) -> String {
    let lines: Vec<&str> = failure.lines().collect();
    if lines.len() <= shown + 1 {
        return failure.to_string();
    }
    format!(
        "{}\n... and {} more lines, every one in {}",
        lines[..=shown].join("\n"),
        lines.len() - shown - 1,
        report.display()
    )
}

/// Write results in manifest order via [`in_order`] so parallel comparisons read like a serial run.
fn compare(
    root: &Path,
    manifests: &[(String, Manifest)],
    known: &BTreeMap<&str, &str>,
    known_thinking: &BTreeMap<&str, &str>,
    load: impl Fn(&str, &Manifest) -> Result<(Arc<dyn Tokenizer>, String), String> + Sync,
    out: &mut Output<'_>,
) -> Result<Report, String> {
    let mut report = Report::default();
    let mut summaries = Vec::with_capacity(manifests.len());
    let mut without_sets = 0;
    let mut not_written = None;
    in_order(
        manifests,
        |slug, manifest| compare_model(root, slug, manifest, known, known_thinking, &load),
        |compared| {
            if let Err(e) = out.model(&compared) {
                not_written.get_or_insert(e);
            }
            if !compared.has_sets {
                without_sets += 1;
            }
            report.merge(compared.report);
            summaries.push(compared.summary);
        },
    )?;
    if let Some(e) = not_written {
        return Err(format!("cannot write the report: {e}"));
    }
    let totals = format!(
        "{} cases match, {} differ, {} carry engine witnesses; {} thinking requests, {} differ",
        report.seen.len() - report.differences.len(),
        report.differences.len(),
        report.witnessed,
        report.thinking_asked.len(),
        report.thinking_differences.len()
    );
    out.finish(&summaries, without_sets, &totals)
        .map_err(|e| format!("cannot write the report: {e}"))?;
    Ok(report)
}

struct Compared {
    lines: String,
    summary: String,
    shown: String,
    has_sets: bool,
    report: Report,
}

fn compare_model<F>(
    root: &Path,
    slug: &str,
    manifest: &Manifest,
    known: &BTreeMap<&str, &str>,
    known_thinking: &BTreeMap<&str, &str>,
    load: &F,
) -> Result<Compared, String>
where
    F: Fn(&str, &Manifest) -> Result<(Arc<dyn Tokenizer>, String), String>,
{
    let mut report = Report::default();
    let mut lines = String::new();
    let model_dir = root.join(slug);
    let sets = set_files(&model_dir)?;
    let listed = read_set_table(&model_dir)?;
    if sets.is_empty() {
        let listed = listed.unwrap_or_default();
        let mismatches = set_mismatches(slug, &BTreeMap::new(), &listed);
        report.mismatches.extend(mismatches);
        return Ok(Compared {
            lines,
            summary: format!("{slug}: no render sets"),
            shown: String::new(),
            has_sets: false,
            report,
        });
    }
    let Some(listed) = listed else {
        return Err(format!(
            "{slug}: no sets.toml beside its manifest.toml to check its sets against; \
             {FIXTURES_ENV} must point at the tree `bellwether unpack` writes, which carries \
             each model's sets.toml"
        ));
    };
    let (tok, from) = match load(slug, manifest) {
        Ok(loaded) => loaded,
        Err(why) => {
            report.unloaded.push((slug.to_string(), why));
            return Ok(Compared {
                lines,
                summary: format!("{slug}: not compared, its tokenizer did not load"),
                shown: String::new(),
                has_sets: true,
                report,
            });
        }
    };
    report.loaded_slugs.insert(slug.to_string());
    lines.push_str(&format!(
        "{slug}: {} at {} from {from}\n",
        manifest.model, manifest.revision
    ));
    let mut tally = Tally::default();
    let mut read = BTreeMap::new();
    for (_, set, path) in &sets {
        let set_path = format!("{slug}/{set}");
        report.sets_read.insert(set_path.clone());
        let mut transformers = None;
        let cases = for_each_case(path, |fixture: Fixture| {
            assert_eq!(fixture.kind, "render", "{}: not a render case", fixture.id);
            assert_eq!(
                fixture.model, manifest.model,
                "{}: model differs from the manifest",
                fixture.id
            );
            transformers.get_or_insert_with(|| recorded_with(&fixture.reference.provenance));
            let outcome = match render(tok.as_ref(), &manifest.model, &fixture.request) {
                Err(e) => Err(e),
                Ok(got)
                    if got.text == fixture.reference.text
                        && got.ids == fixture.reference.input_ids =>
                {
                    Ok(())
                }
                Ok(got) => Err(describe(&got, &fixture.reference)),
            };
            report.record(&fixture, &set_path, outcome, &mut tally, known, &mut lines);
        })?;
        let transformers = transformers.map_or(String::new(), |version| {
            format!("; recorded with transformers {version}")
        });
        let counted = counts(Some(cases), listed.get(set).copied());
        lines.push_str(&format!("  {set}: {counted}{transformers}\n"));
        read.insert(set.clone(), cases);
    }
    report
        .mismatches
        .extend(set_mismatches(slug, &read, &listed));
    let thinking = thinking_switch(tok.as_ref(), slug, &manifest.model);
    let thinking = report.record_thinking(thinking, known_thinking, &mut lines);
    // Keep the full list when checking overlaps so counts agree with the merged report.
    // Count cross-model entries as stale only in the merged report.
    let own_prefix = format!("{slug}/");
    tally.stale = report
        .healed(known)
        .into_iter()
        .chain(report.gone(known))
        .filter(|entry| entry.starts_with(&own_prefix))
        .count();
    Ok(Compared {
        lines,
        summary: format!("{slug}: {tally}; {thinking}"),
        shown: std::mem::take(&mut report.shown).text(slug),
        has_sets: true,
        report,
    })
}

/// Deliver results to `then` in manifest order as soon as each and its predecessors finish.
/// An `each` error or worker panic signals the others to stop taking work. The scope waits
/// for work in flight before returning an error or propagating a panic.
fn in_order<T: Send>(
    manifests: &[(String, Manifest)],
    each: impl Fn(&str, &Manifest) -> Result<T, String> + Sync,
    then: impl FnMut(T),
) -> Result<(), String> {
    let threads = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(manifests.len())
        .max(1);
    in_order_on(
        threads,
        manifests,
        |(slug, manifest)| each(slug, manifest),
        then,
    )
}

fn in_order_on<I: Sync, T: Send>(
    threads: usize,
    items: &[I],
    each: impl Fn(&I) -> Result<T, String> + Sync,
    mut then: impl FnMut(T),
) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let tx = tx.clone();
            let (next, stop, each) = (&next, &stop, &each);
            scope.spawn(move || {
                let _raised_on_panic = StopOnPanic(stop);
                while !stop.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    let outcome = each(item);
                    if outcome.is_err() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    if tx.send((index, outcome)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut pending = BTreeMap::new();
        let mut done = 0;
        for (index, outcome) in rx {
            pending.insert(index, outcome);
            while let Some(outcome) = pending.remove(&done) {
                then(outcome?);
                done += 1;
            }
        }
        Ok(())
    })
}

struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Match `ValidatedJson` for the manifest model. Ignore unknown keys and normalize before
/// validation for provider rewrites, deprecated fields and the `tool_choice` default.
/// Count a request the gateway would reject with HTTP 400 as a difference.
/// `process_chat_messages` handles argument parsing for renderers that do not take raw arguments.
fn render(tok: &dyn Tokenizer, model: &str, request: &Value) -> Result<Rendered, String> {
    let request = chat_request(model, request)?;
    // Chat preparation keeps all tools for a named choice or `none`, as the engine's server
    // does. The engine's grammar forces a named call. An `allowed_tools` choice renders its subset.
    let request = request_as_rendered(&request);
    let processed = process_chat_messages(&request, tok, None)?;
    let ids = tok
        .encode(&processed.text, false)
        .map_err(|e| format!("encode failed: {e}"))?
        .token_ids()
        .to_vec();
    Ok(Rendered {
        text: processed.text,
        ids,
    })
}

/// The request as the gateway takes it for `model` (see [`render`]).
fn chat_request(model: &str, request: &Value) -> Result<ChatCompletionRequest, String> {
    let mut body = request.clone();
    let object = body.as_object_mut().ok_or("the request is not an object")?;
    object.insert("model".to_string(), Value::String(model.to_string()));
    let mut request: ChatCompletionRequest = serde_json::from_value(body)
        .map_err(|e| format!("the gateway does not accept this request: {e}"))?;
    request.normalize();
    request
        .validate()
        .map_err(|e| format!("the gateway rejects this request with 400: {e}"))?;
    Ok(request)
}

fn describe(got: &Rendered, want: &Reference) -> String {
    let id_at = got
        .ids
        .iter()
        .zip(&want.input_ids)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.ids.len().min(want.input_ids.len()));
    let byte_at = got
        .text
        .bytes()
        .zip(want.text.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.text.len().min(want.text.len()));
    format!(
        "ids part at index {id_at} ({} rendered, {} in the reference); text parts at byte {byte_at}: rendered {:?}, reference {:?}",
        got.ids.len(),
        want.input_ids.len(),
        window(&got.text, byte_at),
        window(&want.text, byte_at)
    )
}

/// Allow up to 40 bytes before `at` and 60 after, then round outward to UTF-8 boundaries.
fn window(text: &str, at: usize) -> &str {
    let mut start = at.saturating_sub(40);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (at + 60).min(text.len());
    while !text.is_char_boundary(end) {
        end += 1;
    }
    &text[start..end]
}

/// The one user turn of every request of the thinking check.
const THINKING_TURN: &str = "What is 2 + 2?";

/// One thinking request's prompt and whether the gateway's thinking switch is on for it, or why
/// the request did not render ([`ask_thinking`]).
type Asked = Result<(String, bool), String>;

/// What the thinking check found for one model ([`thinking_switch`]).
struct Thinking {
    /// The model's switch as its tokenizer reports it, for the summary.
    switch: String,
    /// `<slug>/thinking/<request>` of every request asked.
    asked: Vec<String>,
    /// `<slug>/thinking/<request>` of every request that rendered.
    compared: Vec<String>,
    /// The distinct prompts the rendered requests made.
    prompts: usize,
    /// Requests the gateway refused or the template did not render: DeepSeek-V4.1's templates
    /// refuse MiniMax M3's `thinking_mode` words. The request that sets no switch and the key's
    /// own requests must render: one of them that does not is a disagreement.
    unrendered: usize,
    /// For the per-case report: each prompt's last bytes and each request's prompt and switch.
    lines: String,
    /// `<slug>/thinking/<request>` of each request whose prompt and switch disagree, with why.
    differences: Vec<(String, String)>,
}

/// Ask each of the model's thinking requests ([`thinking_requests`]) as the gateway does: the
/// prompt `process_chat_messages` renders, and the gateway's thinking switch for it
/// (`chat_reasoning_starts_in_rendered_prefill`, the gateway's thinking resolution). The switch
/// is where the reasoning parser starts unless a Symphony table's replay of the prompt decides
/// (`PromptThought::or_switch`): a table that reads the think block open starts the parser in
/// reasoning, and one that reads it closed starts it outside reasoning, whatever the switch
/// says. This check does not replay.
/// The two disagree where:
/// - requests that render one prompt read the switch apart. The prompt's first request in this
///   order sets its reading: a request that sets the model's own key ([`key_requests`]), whose
///   value a template follows wherever it is given and the switch reads as given; then the one
///   that sets no switch; then the rest, in their order;
/// - a generation prompt leaves `<think>` open ([`think_after_turn`]) and the switch is off;
/// - a generation prompt closes the think block and the switch is on;
/// - a model whose switch reads no request (no default, `ThinkingToggle::None`: it follows the
///   template's prefill alone) has it on for a prompt that leaves no `<think>` open;
/// - the request that sets no switch, or one that sets the model's own key, does not render: the
///   detector read the key from such renders, so the check has nothing to compare without them.
///   Another request that does not render (a word the template refuses) is reported alone.
///
/// The switch on for a generation prompt with no think tag at all is no disagreement where it
/// reads the request: Qwen3's templates open nothing with thinking on, and the model writes
/// `<think>` itself. The tag rules apply only where the generation prompt is known: the turn's
/// text is found in the prompt, or the prompt has no think tag anywhere. A template that
/// rewrites the turn and writes a tag is held to the first rule alone.
fn thinking_switch(tok: &dyn Tokenizer, slug: &str, model: &str) -> Thinking {
    let asked: Vec<(String, Asked)> = thinking_requests(tok)
        .into_iter()
        .map(|(name, fields)| {
            let outcome = ask_thinking(tok, model, &fields);
            (name, outcome)
        })
        .collect();
    let key = key_requests(tok);
    let rank = |name: &str| {
        if key.iter().any(|request| request == name) {
            0
        } else if name == "default" {
            1
        } else {
            2
        }
    };
    let mut order: Vec<usize> = (0..asked.len()).collect();
    order.sort_by_key(|&at| (rank(&asked[at].0), at));
    let switchless = tok.thinking_toggle() == ThinkingToggle::None;
    let reads = |on: bool| if on { "on" } else { "off" };
    // Each prompt's number for the report, in the order its first request is listed.
    let mut numbers: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, outcome) in &asked {
        if let Ok((prompt, _)) = outcome {
            let next = numbers.len() + 1;
            numbers.entry(prompt.as_str()).or_insert(next);
        }
    }
    let mut first: BTreeMap<&str, (&str, bool)> = BTreeMap::new();
    let mut differences = Vec::new();
    for at in order {
        let (name, outcome) = &asked[at];
        let (prompt, reasoning) = match outcome {
            Ok(rendered) => rendered,
            Err(error) => {
                if rank(name) < 2 {
                    differences.push((
                        format!("{slug}/thinking/{name}"),
                        format!("the request does not render: {error}"),
                    ));
                }
                continue;
            }
        };
        let mut why = Vec::new();
        let (first_name, first_reasoning) = *first
            .entry(prompt.as_str())
            .or_insert((name.as_str(), *reasoning));
        if first_reasoning != *reasoning {
            why.push(format!(
                "renders the prompt of {first_name}, for which the gateway's thinking switch is \
                 {}, but is {}",
                reads(first_reasoning),
                reads(*reasoning)
            ));
        }
        match (think_after_turn(prompt), *reasoning) {
            (Some(Think::Open), false) => why.push(
                "the prompt leaves <think> open, but the gateway's thinking switch is off".into(),
            ),
            (Some(Think::Closed), true) => why.push(
                "the prompt closes the think block, but the gateway's thinking switch is on".into(),
            ),
            (Some(Think::Untagged), true) if switchless => why.push(
                "the gateway's thinking switch reads no request and is on, but the prompt leaves \
                 no <think> open"
                    .into(),
            ),
            _ => {}
        }
        if !why.is_empty() {
            differences.push((format!("{slug}/thinking/{name}"), why.join("; ")));
        }
    }
    differences.sort();
    let switch = switch_of(tok);
    let mut lines = format!("  {switch}\n");
    let mut by_number: Vec<(usize, &str)> = numbers.iter().map(|(p, n)| (*n, *p)).collect();
    by_number.sort_unstable();
    for (number, prompt) in &by_number {
        lines.push_str(&format!(
            "  thinking prompt {number} ends {:?}\n",
            tail(prompt)
        ));
    }
    let mut unrendered = 0;
    for (name, outcome) in &asked {
        match outcome {
            Ok((prompt, reasoning)) => lines.push_str(&format!(
                "  thinking {name}: prompt {}, switch {}\n",
                numbers[prompt.as_str()],
                reads(*reasoning)
            )),
            Err(why) => {
                unrendered += 1;
                lines.push_str(&format!("  thinking {name}: not rendered: {why}\n"));
            }
        }
    }
    Thinking {
        switch,
        asked: asked
            .iter()
            .map(|(name, _)| format!("{slug}/thinking/{name}"))
            .collect(),
        compared: asked
            .iter()
            .filter(|(_, outcome)| outcome.is_ok())
            .map(|(name, _)| format!("{slug}/thinking/{name}"))
            .collect(),
        prompts: numbers.len(),
        unrendered,
        lines,
        differences,
    }
}

/// The thinking check's requests for one model, named as a difference's id names them: none,
/// each boolean switch templates read (`thinking`, `enable_thinking`) on and off, the
/// `thinking_mode` words (DeepSeek-V4.1's `thinking` and `chat`, MiniMax M3's `enabled` and
/// `disabled`), the typed `thinking.type` toggle, and the renderer's first `reasoning_effort` word
/// on and off where it has words of its own (Hy4's, DeepSeek V4's). Each adds its field to one
/// user turn.
fn thinking_requests(tok: &dyn Tokenizer) -> Vec<(String, Value)> {
    let kwargs = |name: &str, value: Value| {
        let mut kwargs = serde_json::Map::new();
        kwargs.insert(name.to_string(), value);
        json!({ "chat_template_kwargs": kwargs })
    };
    let mut requests = vec![("default".to_string(), json!({}))];
    for name in ["thinking", "enable_thinking"] {
        requests.push((format!("{name}-on"), kwargs(name, Value::Bool(true))));
        requests.push((format!("{name}-off"), kwargs(name, Value::Bool(false))));
    }
    for word in ["thinking", "chat", "enabled", "disabled"] {
        requests.push((
            format!("thinking_mode-{word}"),
            kwargs("thinking_mode", json!(word)),
        ));
    }
    for kind in ["enabled", "disabled"] {
        requests.push((
            format!("thinking.type-{kind}"),
            json!({"thinking": {"type": kind}}),
        ));
    }
    let words = tok.native_reasoning_effort_values().first().into_iter();
    for word in words.chain(tok.native_reasoning_effort_off_values().first()) {
        requests.push((
            format!("reasoning_effort-{word}"),
            kwargs("reasoning_effort", json!(word)),
        ));
    }
    requests
}

/// The two requests of [`thinking_requests`] that set the model's own key on and off; none
/// where it has no key, or a `reasoning_effort` key without words.
fn key_requests(tok: &dyn Tokenizer) -> Vec<String> {
    match tok.thinking_key_name() {
        Some(ThinkingKeyName::Thinking) => vec!["thinking-on".into(), "thinking-off".into()],
        Some(ThinkingKeyName::EnableThinking) => {
            vec!["enable_thinking-on".into(), "enable_thinking-off".into()]
        }
        Some(ThinkingKeyName::ThinkingMode) => {
            vec![
                "thinking_mode-enabled".into(),
                "thinking_mode-disabled".into(),
            ]
        }
        Some(ThinkingKeyName::ReasoningEffort) => tok
            .native_reasoning_effort_values()
            .first()
            .into_iter()
            .chain(tok.native_reasoning_effort_off_values().first())
            .map(|word| format!("reasoning_effort-{word}"))
            .collect(),
        None => Vec::new(),
    }
}

/// The prompt one thinking request renders and whether the gateway's thinking switch is on for
/// it, as the gateway prepares a chat request (see [`render`]).
fn ask_thinking(tok: &dyn Tokenizer, model: &str, fields: &Value) -> Asked {
    let mut body = json!({"messages": [{"role": "user", "content": THINKING_TURN}]});
    if let (Some(body), Some(fields)) = (body.as_object_mut(), fields.as_object()) {
        body.extend(fields.clone());
    }
    let request = chat_request(model, &body)?;
    let processed = process_chat_messages(&request_as_rendered(&request), tok, None)?;
    let reasoning = chat_reasoning_starts_in_rendered_prefill(
        &request,
        processed.generation_prompt,
        processed.continued_final_message,
        tok,
    );
    Ok((processed.text, reasoning))
}

/// The model's thinking switch as its tokenizer reports it: the key, its default, and the alias
/// and mode words the gateway reads beside it.
fn switch_of(tok: &dyn Tokenizer) -> String {
    let Some(key) = tok.thinking_key_name() else {
        return "no thinking switch".to_string();
    };
    let mut traits = vec![match tok.thinking_toggle() {
        ThinkingToggle::DefaultOn => "on by default",
        ThinkingToggle::DefaultOff => "off by default",
        ThinkingToggle::None => "no default",
    }];
    let capabilities = tok.renderer_capabilities();
    if capabilities.enable_thinking_alias {
        traits.push("alias enable_thinking");
    }
    if capabilities.thinking_alias {
        traits.push("alias thinking");
    }
    if capabilities.thinking_mode_words {
        traits.push("mode words");
    }
    format!("thinking switch {} ({})", key.as_kwarg(), traits.join(", "))
}

/// Where a generation prompt leaves the think block ([`think_after_turn`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Think {
    /// Its last `<think>` after its last `</think>`: the test the tokenizer gives a generation
    /// prompt's text.
    Open,
    /// A `</think>` after its last `<think>`, or a `</think>` alone, as DeepSeek V3.1's off
    /// prompt writes it.
    Closed,
    /// No think tag at all: Qwen3's on prompt.
    Untagged,
}

/// Where the generation prompt of `prompt`, the text after its one turn ([`THINKING_TURN`]),
/// leaves the think block. Where the turn's text is not in the prompt (a template that rewrites
/// it), the generation prompt is not known: `None`, unless the prompt has no think tag anywhere
/// and so none after its turn. A system preamble that names `<think>` is not read.
fn think_after_turn(prompt: &str) -> Option<Think> {
    let generation = match prompt.rfind(THINKING_TURN) {
        Some(at) => &prompt[at + THINKING_TURN.len()..],
        // A prompt with no think tag anywhere has none after its turn, wherever that stands.
        None if !prompt.contains("<think>") && !prompt.contains("</think>") => {
            return Some(Think::Untagged)
        }
        None => return None,
    };
    Some(
        match (generation.rfind("<think>"), generation.rfind("</think>")) {
            (Some(open), Some(close)) if open > close => Think::Open,
            (Some(_), None) => Think::Open,
            (None, None) => Think::Untagged,
            _ => Think::Closed,
        },
    )
}

/// Up to the last 60 bytes of `prompt`, rounded outward to a UTF-8 boundary.
fn tail(prompt: &str) -> &str {
    let mut start = prompt.len().saturating_sub(60);
    while !prompt.is_char_boundary(start) {
        start -= 1;
    }
    &prompt[start..]
}

fn read_manifests(root: &Path) -> Result<Vec<(String, Manifest)>, String> {
    let entries = fs::read_dir(root).map_err(|e| format!("cannot read {}: {e}", root.display()))?;
    let mut manifests = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", root.display()))?;
        let path = entry.path().join("manifest.toml");
        if !path.is_file() {
            continue;
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let manifest: Manifest =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        manifests.push((entry.file_name().to_string_lossy().into_owned(), manifest));
    }
    manifests.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(manifests)
}

/// Bellwether stores compressed benchmark sets in Git LFS. Check all fixture kinds for
/// packed sets and unfetched pointers, even those outside [`KINDS`].
fn packed_sets(root: &Path, manifests: &[(String, Manifest)]) -> Result<Vec<PathBuf>, String> {
    let mut packed = Vec::new();
    for (slug, _) in manifests {
        for dir in entries(&root.join(slug))? {
            if !dir.is_dir() {
                continue;
            }
            for path in entries(&dir)? {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if name.ends_with(".jsonl.zst")
                    || (name.ends_with(".jsonl") && starts_with_lfs_pointer(&path)?)
                {
                    packed.push(path);
                }
            }
        }
    }
    Ok(packed)
}

fn starts_with_lfs_pointer(path: &Path) -> Result<bool, String> {
    let mut start = Vec::with_capacity(LFS_POINTER.len());
    fs::File::open(path)
        .and_then(|file| file.take(LFS_POINTER.len() as u64).read_to_end(&mut start))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(start == LFS_POINTER)
}

/// Return (kind, `<kind>/<set>`, file) in `KINDS` order, sorted by filename within each kind.
fn set_files(model_dir: &Path) -> Result<Vec<(&'static str, String, PathBuf)>, String> {
    let mut sets = Vec::new();
    for kind in KINDS {
        let dir = model_dir.join(kind);
        if !dir.is_dir() {
            continue;
        }
        for path in entries(&dir)? {
            let name = path.file_name().and_then(|name| name.to_str());
            if let Some(set) = name.and_then(|name| name.strip_suffix(".jsonl")) {
                let set = format!("{kind}/{set}");
                sets.push((kind, set, path));
            }
        }
    }
    Ok(sets)
}

/// Use the same `<kind>/<set>` keys as [`set_files`]. A missing table file gives `None`.
fn read_set_table(model_dir: &Path) -> Result<Option<BTreeMap<String, usize>>, String> {
    let path = model_dir.join("sets.toml");
    if !path.is_file() {
        return Ok(None);
    }
    let text =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let tables: BTreeMap<String, BTreeMap<String, SetTable>> =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let listed = tables
        .into_iter()
        .filter(|(kind, _)| KINDS.contains(&kind.as_str()))
        .flat_map(|(kind, sets)| {
            sets.into_iter()
                .map(move |(set, table)| (format!("{kind}/{set}"), table.cases))
        })
        .collect();
    Ok(Some(listed))
}

/// Check both directions so a missing file or an unlisted set fails even at zero cases.
fn set_mismatches(
    slug: &str,
    read: &BTreeMap<String, usize>,
    listed: &BTreeMap<String, usize>,
) -> Vec<(String, Option<usize>, Option<usize>)> {
    let sets: BTreeSet<&String> = read.keys().chain(listed.keys()).collect();
    sets.into_iter()
        .map(|set| (set, read.get(set).copied(), listed.get(set).copied()))
        .filter(|(_, read, listed)| read != listed)
        .map(|(set, read, listed)| (format!("{slug}/{set}"), read, listed))
        .collect()
}

fn counts(read: Option<usize>, listed: Option<usize>) -> String {
    let read = read.map_or_else(|| "no file".to_string(), |n| format!("{n} read"));
    let listed = listed.map_or_else(
        || "not in sets.toml".to_string(),
        |n| format!("sets.toml lists {n}"),
    );
    format!("{read}, {listed}")
}

fn entries(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = fs::read_dir(dir)
        .and_then(|entries| {
            entries
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    paths.sort();
    Ok(paths)
}

fn for_each_case<T: DeserializeOwned>(
    path: &Path,
    mut each: impl FnMut(T),
) -> Result<usize, String> {
    let file = fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut cases = 0;
    for (number, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let case = serde_json::from_str(&line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), number + 1))?;
        each(case);
        cases += 1;
    }
    Ok(cases)
}

fn load_tokenizer(slug: &str, manifest: &Manifest) -> Result<(Arc<dyn Tokenizer>, String), String> {
    let dir = tokenizer_dir(&manifest.model, &manifest.revision, slug)?;
    let dir = dir
        .to_str()
        .ok_or_else(|| format!("tokenizer path {} is not UTF-8", dir.display()))?
        .to_string();
    let mut tok =
        create_tokenizer(&dir).map_err(|e| format!("the tokenizer at {dir} does not load: {e}"))?;
    // A DeepSeek V4-architecture checkpoint whose own template writes
    // DeepSeek-V3's turns: the reference is the template's render, which
    // `--chat-renderer template` serves (smg-project/smg#12504); `auto` renders
    // it with the V4 encoder.
    if slug == "nanowhale-100m-base" {
        Arc::get_mut(&mut tok)
            .ok_or("a fresh load is shared")?
            .select_chat_renderer(ChatRenderer::Template)
            .map_err(|e| format!("{slug}: --chat-renderer template: {e:#}"))?;
    }
    Ok((tok, dir))
}

/// Use the first case's provenance for the set's transformers version, if recorded.
fn recorded_with(provenance: &Value) -> String {
    provenance
        .get("transformers")
        .and_then(Value::as_str)
        .unwrap_or("an unrecorded version")
        .to_string()
}

/// Keep this list and order identical to the tokenizer harness's because both share the cache.
/// Use the first complete vocabulary, including both files for the paired format.
const VOCABULARIES: [&[&str]; 3] = [
    &["tokenizer.json"],
    &["tiktoken.model"],
    &["vocab.json", "merges.txt"],
];

/// Prefer a Hugging Face snapshot at the pinned revision. Otherwise cache downloads under
/// `.tokenizer_cache/bellwether/<slug>/<revision>/`. A checkpoint may ship a chat template
/// separately from `tokenizer_config.json`. Renderer detection uses `config.json` when present.
fn tokenizer_dir(model: &str, revision: &str, slug: &str) -> Result<PathBuf, String> {
    if let Some(snapshot) = hf_cache_snapshot(model, revision) {
        return Ok(snapshot);
    }
    let dir = PathBuf::from(CACHE_DIR).join(slug).join(revision);
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let client = smg::server::blocking_http_client();
    download(
        &client,
        HUB,
        model,
        revision,
        &dir,
        "tokenizer_config.json",
        100,
    )?
    .ok_or_else(|| format!("{model} at {revision} serves no tokenizer_config.json"))?;
    for (file, min_bytes) in [
        ("chat_template.jinja", 1),
        ("chat_template.json", 1),
        ("config.json", 50),
    ] {
        download(&client, HUB, model, revision, &dir, file, min_bytes)?;
    }
    let mut vocabulary = None;
    for files in VOCABULARIES {
        let mut whole = true;
        for file in files {
            whole &= download(&client, HUB, model, revision, &dir, file, 100_000)?.is_some();
        }
        if whole {
            vocabulary = Some(files);
            break;
        }
    }
    vocabulary.ok_or_else(|| format!("{model} at {revision} serves none of {}", vocabularies()))?;
    Ok(dir)
}

fn vocabularies() -> String {
    VOCABULARIES
        .iter()
        .map(|files| files.join(" + "))
        .collect::<Vec<_>>()
        .join(", ")
}

const HUB: &str = "https://huggingface.co";

/// Trust existing files without a size check. A pinned commit makes a 404 final, so cache
/// it as `<file>.absent` and return `Ok(None)` for that marker. Other failures and newly
/// downloaded bodies shorter than `min_bytes` are errors.
fn download(
    client: &reqwest::blocking::Client,
    hub: &str,
    model: &str,
    revision: &str,
    dir: &Path,
    file: &str,
    min_bytes: usize,
) -> Result<Option<PathBuf>, String> {
    let path = dir.join(file);
    if path.is_file() {
        return Ok(Some(path));
    }
    let absent = dir.join(format!("{file}.absent"));
    if absent.is_file() {
        return Ok(None);
    }
    let url = format!("{hub}/{model}/resolve/{revision}/{file}");
    let answer = fetch(client, &url).map_err(|e| format!("GET {url}: {e}"))?;
    if answer.status == reqwest::StatusCode::NOT_FOUND {
        fs::write(&absent, b"").map_err(|e| format!("cannot write {}: {e}", absent.display()))?;
        return Ok(None);
    }
    if !answer.status.is_success() {
        return Err(format!("GET {url}: HTTP {}", answer.status));
    }
    let bytes = answer.body;
    if bytes.len() < min_bytes {
        return Err(format!(
            "{url}: {} bytes, expected at least {min_bytes}",
            bytes.len()
        ));
    }
    // Two test binaries may fetch the same file concurrently. Rename each process's complete
    // file into place so an interrupted write cannot leave a short cache entry.
    let part = dir.join(format!("{file}.{}.part", std::process::id()));
    fs::write(&part, &bytes).map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    fs::rename(&part, &path)
        .map_err(|e| format!("cannot rename {} into place: {e}", part.display()))?;
    Ok(Some(path))
}

/// Use the `huggingface_hub` cache layout (default `~/.cache/huggingface/hub`).
/// Assume the snapshot includes any separate chat template the checkpoint ships.
fn hf_cache_snapshot(model: &str, revision: &str) -> Option<PathBuf> {
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })?;
    snapshot_under(&hub, model, revision)
}

/// A usable snapshot needs `tokenizer_config.json` and one complete vocabulary.
fn snapshot_under(hub: &Path, model: &str, revision: &str) -> Option<PathBuf> {
    let dir = hub
        .join(format!("models--{}", model.replace('/', "--")))
        .join("snapshots")
        .join(revision);
    (dir.join("tokenizer_config.json").is_file()
        && VOCABULARIES
            .iter()
            .any(|files| files.iter().all(|file| dir.join(file).is_file())))
    .then_some(dir)
}

// The run's own checks, on fixture trees the tests below write.

fn tree(files: &[(&str, &str)]) -> io::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    for (path, contents) in files {
        let path = root.path().join(path);
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, contents)?;
    }
    Ok(root)
}

fn manifest(model: &str) -> String {
    format!("model = \"{model}\"\nrevision = \"0123456789abcdef0123456789abcdef01234567\"\n")
}

fn sets_toml(sets: &[(&str, usize)]) -> String {
    let mut text = String::new();
    for (set, cases) in sets {
        let (kind, name) = set.split_once('/').unwrap_or((set, ""));
        let sha256 = "0".repeat(64);
        text += &format!(
            "[{kind}.{name}]\nform = \"zstd\"\ncases = {cases}\nrejected = 0\nplain_bytes = 100\n\
             plain_sha256 = \"{sha256}\"\n\n"
        );
    }
    text
}

/// The reference text and IDs must match `MockTokenizer` for this request.
fn render_line(id: &str, model: &str) -> String {
    format!(
        "{{\"id\":\"{id}\",\"kind\":\"render\",\"model\":\"{model}\",\
         \"request\":{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}},\
         \"reference\":{{\"source\":\"hf-template\",\"input_ids\":[1],\
         \"text\":\"user: Hello\\nassistant: \"}}}}\n"
    )
}

fn differing_line(id: &str, model: &str) -> String {
    render_line(id, model).replace("\"input_ids\":[1]", "\"input_ids\":[2]")
}

/// The thinking check's summary of [`mock`], which has no switch and renders every request alike.
const NO_SWITCH: &str = "no thinking switch: 11 requests on 1 prompts, 0 differ, 0 listed";

fn mock() -> (Arc<dyn Tokenizer>, String) {
    (
        Arc::new(MockTokenizer::new()),
        "the mock tokenizer".to_string(),
    )
}

fn compare_quietly(
    root: &Path,
    manifests: &[(String, Manifest)],
    known: &BTreeMap<&str, &str>,
    load: impl Fn(&str, &Manifest) -> Result<(Arc<dyn Tokenizer>, String), String> + Sync,
) -> Result<Report, String> {
    let (mut stdout, mut report) = (Vec::new(), Vec::new());
    compare(
        root,
        manifests,
        known,
        &BTreeMap::new(),
        load,
        &mut Output {
            stdout: &mut stdout,
            report: &mut report,
            verbose: false,
        },
    )
}

#[test]
fn a_prefix_entry_heals_when_only_cases_listed_by_their_own_id_still_differ() {
    let model = "org/m";
    let listed = BTreeMap::from([
        ("m/render/*", "recorded with another pipeline"),
        ("m/render/common-0", "the template drops the role"),
    ]);
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        ("m/sets.toml", &sets_toml(&[("render/common", 3)])),
        (
            "m/render/common.jsonl",
            &(differing_line("m/render/common-0", model)
                + &render_line("m/render/common-1", model)
                + &differing_line("m/render/common-2", model)),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 2, "{:#?}", report.differences);
    assert_eq!(
        report.failures(root.path(), &listed, &BTreeMap::new()),
        Vec::<String>::new()
    );
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        ("m/sets.toml", &sets_toml(&[("render/common", 3)])),
        (
            "m/render/common.jsonl",
            &(differing_line("m/render/common-0", model)
                + &render_line("m/render/common-1", model)
                + &render_line("m/render/common-2", model)),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 1, "{:#?}", report.differences);
    let failures = report.failures(root.path(), &listed, &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("matching the reference now")
            && failures[0].ends_with("remove: m/render/*"),
        "{failures:#?}"
    );
}

/// In these tests, `m/render/*` and `*/render/common-0` overlap on `m`'s differing `common-0`.
/// Only `m_common_2` can keep the prefix live and only `n_common_0` can keep the suffix live.
fn two_models(
    m_common_2: fn(&str, &str) -> String,
    n_common_0: fn(&str, &str) -> String,
) -> io::Result<tempfile::TempDir> {
    tree(&[
        ("m/manifest.toml", &manifest("org/m")),
        ("m/sets.toml", &sets_toml(&[("render/common", 3)])),
        (
            "m/render/common.jsonl",
            &(differing_line("m/render/common-0", "org/m")
                + &render_line("m/render/common-1", "org/m")
                + &m_common_2("m/render/common-2", "org/m")),
        ),
        ("n/manifest.toml", &manifest("org/n")),
        ("n/sets.toml", &sets_toml(&[("render/common", 2)])),
        (
            "n/render/common.jsonl",
            &(n_common_0("n/render/common-0", "org/n")
                + &render_line("n/render/common-1", "org/n")),
        ),
    ])
}

#[test]
fn a_prefix_entry_heals_when_only_the_cases_a_suffix_entry_names_still_differ() {
    let listed = BTreeMap::from([
        ("*/render/common-0", "the header the gateway always appends"),
        ("m/render/*", "recorded with another pipeline"),
    ]);
    let root = two_models(differing_line, differing_line).unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 3, "{:#?}", report.differences);
    assert_eq!(
        report.failures(root.path(), &listed, &BTreeMap::new()),
        Vec::<String>::new()
    );
    let root = two_models(render_line, differing_line).unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    let failures = report.failures(root.path(), &listed, &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("matching the reference now")
            && failures[0].ends_with("remove: m/render/*"),
        "{failures:#?}"
    );
}

#[test]
fn a_suffix_entry_heals_when_its_only_differing_case_sits_under_a_whole_side_prefix() {
    let listed = BTreeMap::from([
        ("*/render/common-0", "the header the gateway always appends"),
        ("m/render/*", "recorded with another pipeline"),
    ]);
    let root = two_models(differing_line, render_line).unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 2, "{:#?}", report.differences);
    let failures = report.failures(root.path(), &listed, &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("matching the reference now")
            && failures[0].ends_with("remove: */render/common-0"),
        "{failures:#?}"
    );
}

#[test]
fn compressed_sets_and_lfs_pointers_are_found_under_the_root() {
    let pointer = "version https://git-lfs.github.com/spec/v1\n\
                   oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n\
                   size 12345\n";
    let root = tree(&[
        ("m/manifest.toml", &manifest("org/m")),
        ("m/sets.toml", &sets_toml(&[("render/common", 1)])),
        ("m/render/common.jsonl", &render_line("m/render/a", "org/m")),
        ("m/render/bfcl-simple.jsonl.zst", "a zstd frame"),
        ("m/render/bfcl-live.jsonl.zst", pointer),
        ("m/parse/bfcl-multiple.jsonl", pointer),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let found = packed_sets(root.path(), &manifests).unwrap();
    let under = |path: &str| root.path().join(path);
    assert_eq!(
        found,
        [
            under("m/parse/bfcl-multiple.jsonl"),
            under("m/render/bfcl-live.jsonl.zst"),
            under("m/render/bfcl-simple.jsonl.zst"),
        ]
    );
}

#[test]
fn the_cases_read_must_be_the_cases_sets_toml_lists() {
    let model = "org/m";
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        (
            "m/sets.toml",
            &sets_toml(&[
                ("parse/common", 1),
                ("render/bfcl-simple", 3),
                ("render/common", 2),
            ]),
        ),
        ("m/render/common.jsonl", &render_line("m/render/a", model)),
        ("m/render/extra.jsonl", &render_line("m/render/b", model)),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report =
        compare_quietly(root.path(), &manifests, &BTreeMap::new(), |_, _| Ok(mock())).unwrap();
    assert_eq!(
        report.mismatches,
        [
            ("m/render/bfcl-simple".to_string(), None, Some(3)),
            ("m/render/common".to_string(), Some(1), Some(2)),
            ("m/render/extra".to_string(), Some(1), None),
        ]
    );
    let failures = report.failures(root.path(), &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    for set in ["m/render/bfcl-simple", "m/render/common", "m/render/extra"] {
        assert!(failures[0].contains(set), "{set} is not in {failures:#?}");
    }
}

#[test]
fn sets_without_a_sets_toml_stop_the_run() {
    let root = tree(&[
        ("m/manifest.toml", &manifest("org/m")),
        ("m/render/common.jsonl", &render_line("m/render/a", "org/m")),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let error = compare_quietly(root.path(), &manifests, &BTreeMap::new(), |_, _| Ok(mock()))
        .err()
        .expect("sets with no sets.toml to check them against should stop the run");
    assert!(error.contains("sets.toml"), "{error}");
}

#[test]
fn a_cache_snapshot_with_any_whole_vocabulary_is_the_tokenizer_dir() {
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = |model: &str, files: &[&str]| -> Vec<(String, String)> {
        files
            .iter()
            .map(|file| {
                (
                    format!(
                        "models--{}/snapshots/{revision}/{file}",
                        model.replace('/', "--")
                    ),
                    String::from("{}"),
                )
            })
            .collect()
    };
    let files = [
        snapshot("org/json", &["tokenizer_config.json", "tokenizer.json"]),
        snapshot("org/tiktoken", &["tokenizer_config.json", "tiktoken.model"]),
        snapshot(
            "org/pair",
            &["tokenizer_config.json", "vocab.json", "merges.txt"],
        ),
        snapshot("org/half-pair", &["tokenizer_config.json", "vocab.json"]),
        snapshot("org/no-config", &["vocab.json", "merges.txt"]),
    ]
    .concat();
    let files: Vec<(&str, &str)> = files
        .iter()
        .map(|(path, contents)| (path.as_str(), contents.as_str()))
        .collect();
    let hub = tree(&files).unwrap();
    for (model, found) in [
        ("org/json", true),
        ("org/tiktoken", true),
        ("org/pair", true),
        ("org/half-pair", false),
        ("org/no-config", false),
        ("org/absent", false),
    ] {
        let snapshot = snapshot_under(hub.path(), model, revision);
        assert_eq!(snapshot.is_some(), found, "{model}: {snapshot:?}");
    }
}

#[test]
fn a_model_whose_tokenizer_does_not_load_fails_the_run_after_the_others() {
    let root = tree(&[
        ("a/manifest.toml", &manifest("org/a")),
        ("a/sets.toml", &sets_toml(&[("render/common", 1)])),
        ("a/render/common.jsonl", &render_line("a/render/x", "org/a")),
        ("b/manifest.toml", &manifest("org/b")),
        ("b/sets.toml", &sets_toml(&[("render/common", 1)])),
        ("b/render/common.jsonl", &render_line("b/render/x", "org/b")),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report = compare_quietly(
        root.path(),
        &manifests,
        &BTreeMap::new(),
        |slug, _| match slug {
            "a" => Err("no tokenizer.json".to_string()),
            _ => Ok(mock()),
        },
    )
    .unwrap();
    assert_eq!(
        report.unloaded,
        [("a".to_string(), "no tokenizer.json".to_string())]
    );
    assert_eq!(report.seen, BTreeSet::from(["b/render/x".to_string()]));
    let failures = report.failures(root.path(), &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("a: no tokenizer.json"),
        "{failures:#?}"
    );
    let listed = BTreeMap::from([("a", "its template uses a statement the engine lacks")]);
    assert_eq!(
        report.failures(root.path(), &BTreeMap::new(), &listed),
        Vec::<String>::new()
    );
    let stale = BTreeMap::from([("a", "does not load"), ("b", "does not load")]);
    let failures = report.failures(root.path(), &BTreeMap::new(), &stale);
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("loads now") && failures[0].ends_with("remove: b"),
        "{failures:#?}"
    );
}

#[test]
fn a_prefix_entry_covers_the_cases_under_it_and_must_cover_one() {
    let model = "org/m";
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        (
            "m/sets.toml",
            &sets_toml(&[("render/bfcl-multi-turn-base", 2), ("render/common", 1)]),
        ),
        (
            "m/render/bfcl-multi-turn-base.jsonl",
            &(differing_line("m/render/bfcl-multi-turn-base-0", model)
                + &differing_line("m/render/bfcl-multi-turn-base-1", model)),
        ),
        (
            "m/render/common.jsonl",
            &render_line("m/render/common-1", model),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let listed = BTreeMap::from([(
        "m/render/bfcl-multi-turn-*",
        "the template writes a field the typed tools drop",
    )]);
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 2, "{:#?}", report.differences);
    assert_eq!(
        report.failures(root.path(), &listed, &BTreeMap::new()),
        Vec::<String>::new()
    );
    let failures = report.failures(root.path(), &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("m/render/bfcl-multi-turn-base-0")
            && failures[0].contains("m/render/bfcl-multi-turn-base-1"),
        "{failures:#?}"
    );
    let stale = BTreeMap::from([
        (
            "m/render/bfcl-multi-turn-*",
            "the template writes a field the typed tools drop",
        ),
        ("m/render/bfcl-multi-turn-base-9*", "no such case"),
        ("m/render/common-*", "matches now"),
        ("m/render/gsm8k-*", "a set the tree omits"),
    ]);
    let failures = report.failures(root.path(), &stale, &BTreeMap::new());
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures.iter().any(|failure| {
            failure.contains("matching the reference now")
                && failure.contains("m/render/common-*")
                && !failure.contains("bfcl")
        }),
        "{failures:#?}"
    );
    assert!(
        failures.iter().any(|failure| {
            failure.contains("no longer among the loaded fixtures")
                && failure.contains("m/render/bfcl-multi-turn-base-9*")
                && !failure.contains("gsm8k")
                && !failure.contains("bfcl-multi-turn-*")
        }),
        "{failures:#?}"
    );
}

#[test]
fn an_id_entry_of_an_omitted_benchmark_case_is_left_alone_and_of_a_lost_hand_written_one_is_not() {
    let model = "org/m";
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        (
            "m/sets.toml",
            &sets_toml(&[("render/bfcl-multi-turn-base", 1), ("render/common", 1)]),
        ),
        (
            "m/render/bfcl-multi-turn-base.jsonl",
            &render_line("m/render/bfcl-multi-turn-base-0", model),
        ),
        (
            "m/render/common.jsonl",
            &render_line("m/render/text-developer-role", model),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let report =
        compare_quietly(root.path(), &manifests, &BTreeMap::new(), |_, _| Ok(mock())).unwrap();
    let stale = BTreeMap::from([
        ("m/render/bfcl-multi-turn-base-9", "no such case"),
        ("m/render/text-developer-role", "matches now"),
        ("m/render/text-develoepr-role", "a typo"),
        ("m/render/continue-final-message", "no such case"),
        ("m/render/gsm8k-17", "a case of a set the tree omits"),
    ]);
    let failures = report.failures(root.path(), &stale, &BTreeMap::new());
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures.iter().all(|failure| !failure.contains("gsm8k")),
        "{failures:#?}"
    );
    assert!(
        failures.iter().any(|failure| {
            failure.contains("matching the reference now")
                && failure.contains("m/render/text-developer-role")
        }),
        "{failures:#?}"
    );
    for gone in [
        "m/render/bfcl-multi-turn-base-9",
        "m/render/text-develoepr-role",
        "m/render/continue-final-message",
    ] {
        assert!(
            failures.iter().any(|failure| {
                failure.contains("no longer among the loaded fixtures") && failure.contains(gone)
            }),
            "{gone}: {failures:#?}"
        );
    }
}

#[test]
fn a_set_entry_covers_the_set_whole_and_must_cover_a_difference() {
    let model = "org/m";
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        (
            "m/sets.toml",
            &sets_toml(&[("render/common", 1), ("render/glaive-v2-05", 2)]),
        ),
        (
            "m/render/common.jsonl",
            &render_line("m/render/common-1", model),
        ),
        // The set's ids carry the sample's numbers, not the set's name.
        (
            "m/render/glaive-v2-05.jsonl",
            &(differing_line("m/render/glaive-v2-8174-3", model)
                + &differing_line("m/render/glaive-v2-8194-1", model)),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let listed = BTreeMap::from([(
        "m/render/glaive-v2-05.jsonl",
        "the template writes a history call's arguments as recorded",
    )]);
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 2, "{:#?}", report.differences);
    assert_eq!(
        report.failures(root.path(), &listed, &BTreeMap::new()),
        Vec::<String>::new()
    );
    let failures = report.failures(root.path(), &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("m/render/glaive-v2-8174-3")
            && failures[0].contains("m/render/glaive-v2-8194-1"),
        "{failures:#?}"
    );
    let stale = BTreeMap::from([
        ("m/render/common.jsonl", "matches now"),
        (
            "m/render/glaive-v2-05.jsonl",
            "the template writes a history call's arguments as recorded",
        ),
        ("m/render/gsm8k.jsonl", "a set the tree omits"),
    ]);
    let failures = report.failures(root.path(), &stale, &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("matching the reference now")
            && failures[0].contains("m/render/common.jsonl")
            && !failures[0].contains("glaive")
            && !failures[0].contains("gsm8k"),
        "{failures:#?}"
    );
}

#[test]
fn a_suffix_entry_covers_the_case_of_every_model_and_must_cover_one() {
    let (m, n) = ("org/m", "org/n");
    let root = tree(&[
        ("m/manifest.toml", &manifest(m)),
        ("m/sets.toml", &sets_toml(&[("render/common", 2)])),
        (
            "m/render/common.jsonl",
            &(render_line("m/render/common-1", m)
                + &differing_line("m/render/no-generation-prompt", m)),
        ),
        ("n/manifest.toml", &manifest(n)),
        ("n/sets.toml", &sets_toml(&[("render/common", 2)])),
        (
            "n/render/common.jsonl",
            &(render_line("n/render/common-1", n)
                + &differing_line("n/render/no-generation-prompt", n)),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let listed = BTreeMap::from([(
        "*/render/no-generation-prompt",
        "the header is always appended",
    )]);
    let report = compare_quietly(root.path(), &manifests, &listed, |_, _| Ok(mock())).unwrap();
    assert_eq!(report.differences.len(), 2, "{:#?}", report.differences);
    assert_eq!(
        report.failures(root.path(), &listed, &BTreeMap::new()),
        Vec::<String>::new()
    );
    let failures = report.failures(root.path(), &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("m/render/no-generation-prompt")
            && failures[0].contains("n/render/no-generation-prompt"),
        "{failures:#?}"
    );
    let stale = BTreeMap::from([
        (
            "*/render/no-generation-prompt",
            "the header is always appended",
        ),
        ("*/render/common-1", "matches now"),
        ("*/render/text-developer-role", "no such case"),
    ]);
    let failures = report.failures(root.path(), &stale, &BTreeMap::new());
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures.iter().any(|failure| {
            failure.contains("matching the reference now")
                && failure.contains("*/render/common-1")
                && !failure.contains("no-generation-prompt")
        }),
        "{failures:#?}"
    );
    assert!(
        failures.iter().any(|failure| {
            failure.contains("no longer among the loaded fixtures")
                && failure.contains("*/render/text-developer-role")
                && !failure.contains("no-generation-prompt")
        }),
        "{failures:#?}"
    );
}

#[test]
fn stdout_has_one_line_per_model_and_the_report_every_case() {
    let (m, o) = ("org/m", "org/o");
    let mut gsm8k = String::new();
    for i in 0..=SHOWN {
        gsm8k += &differing_line(&format!("m/render/gsm8k-{i}"), m);
    }
    let root = tree(&[
        ("m/manifest.toml", &manifest(m)),
        (
            "m/sets.toml",
            &sets_toml(&[("render/common", 1), ("render/gsm8k", SHOWN + 1)]),
        ),
        (
            "m/render/common.jsonl",
            &differing_line("m/render/common-0", m),
        ),
        ("m/render/gsm8k.jsonl", &gsm8k),
        ("n/manifest.toml", &manifest("org/n")),
        ("o/manifest.toml", &manifest(o)),
        ("o/sets.toml", &sets_toml(&[("render/common", 1)])),
        (
            "o/render/common.jsonl",
            &render_line("o/render/common-0", o),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    let listed = BTreeMap::from([
        ("m/render/common-0", "the reference ids are not the text's"),
        ("o/render/common-0", "matches now"),
    ]);
    let (mut stdout, mut report) = (Vec::new(), Vec::new());
    compare(
        root.path(),
        &manifests,
        &listed,
        &BTreeMap::new(),
        |_, _| Ok(mock()),
        &mut Output {
            stdout: &mut stdout,
            report: &mut report,
            verbose: false,
        },
    )
    .unwrap();
    let (stdout, report) = (
        String::from_utf8(stdout).unwrap(),
        String::from_utf8(report).unwrap(),
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines[0],
        format!(
            "m: {} cases compared, 0 match, {} differ, 1 listed, {} unlisted, 0 stale, 0 carry \
             engine witnesses; {NO_SWITCH}",
            SHOWN + 2,
            SHOWN + 2,
            SHOWN + 1
        ),
        "{stdout}"
    );
    assert!(
        lines[1..=SHOWN]
            .iter()
            .all(|line| line.starts_with("  differs m/render/gsm8k-")),
        "{stdout}"
    );
    assert_eq!(
        lines[SHOWN + 1..].join("\n"),
        format!(
            "  ... and 1 more unlisted differences of m, every one in the per-case report\n\
             o: 1 cases compared, 1 match, 0 differ, 0 listed, 0 unlisted, 1 stale, 0 carry \
             engine witnesses; {NO_SWITCH}\n\
             1 models without render sets\n\
             1 cases match, {} differ, 0 carry engine witnesses; 22 thinking requests, 0 differ",
            SHOWN + 2
        ),
        "{stdout}"
    );
    assert!(
        !stdout.contains("known:") && !stdout.contains("common"),
        "{stdout}"
    );
    assert!(
        report.contains("  differs m/render/common-0 (reference hf-template): ")
            && report.contains("\n          known: the reference ids are not the text's\n"),
        "{report}"
    );
    assert_eq!(
        report.matches("  differs m/render/gsm8k-").count(),
        SHOWN + 1,
        "{report}"
    );
    assert!(
        report.contains("\n  render/common: 1 read, sets.toml lists 1")
            && report.contains("\nsummary:\n  m: ")
            && report.contains("\n  n: no render sets\n")
            && report.ends_with(&format!(
                "\n1 cases match, {} differ, 0 carry engine witnesses; 22 thinking requests, 0 \
                 differ\n",
                SHOWN + 2
            )),
        "{report}"
    );
    let (mut stdout, mut again) = (Vec::new(), Vec::new());
    compare(
        root.path(),
        &manifests,
        &listed,
        &BTreeMap::new(),
        |_, _| Ok(mock()),
        &mut Output {
            stdout: &mut stdout,
            report: &mut again,
            verbose: true,
        },
    )
    .unwrap();
    assert_eq!(stdout, again);
    assert_eq!(String::from_utf8(again).unwrap(), report);
}

/// A tokenizer loaded from `template` the way a checkpoint's is.
fn templated(template: &str) -> Result<(tempfile::TempDir, Arc<dyn Tokenizer>), String> {
    let dir = tree(&[
        (
            "tokenizer.json",
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"q":1},"unk_token":"[UNK]"}}"#,
        ),
        (
            "tokenizer_config.json",
            &json!({ "chat_template": template }).to_string(),
        ),
    ])
    .map_err(|e| format!("cannot write the tokenizer files: {e}"))?;
    let path = dir.path().to_str().ok_or("the temp dir is not UTF-8")?;
    let tok = create_tokenizer(path).map_err(|e| format!("the tokenizer does not load: {e}"))?;
    Ok((dir, tok))
}

/// A template keyed on `enable_thinking` that follows `thinking` where its key is not given
/// agrees with the thinking switch on every request. One that opens `<think>` whatever its
/// `thinking` switch says disagrees wherever the switch is off, and one whose second boolean
/// closes the think block disagrees where the switch is on for it. A template that rewrites the
/// turn and writes a think tag is held to the same-prompt rule alone; one that writes no tag
/// anywhere is held to the tag rules too.
#[test]
fn the_thinking_check_holds_each_prompt_to_the_gateway_s_thinking_switch() {
    let turns = "{%- for m in messages -%}<U>{{ m.content }}{%- endfor -%}";
    let (_dir, alias) = templated(&format!(
        "{turns}{{%- set thinking = thinking | default(true) -%}}\
         {{%- if add_generation_prompt -%}}<A>\
         {{%- if enable_thinking | default(thinking) -%}}<think>{{%- endif -%}}{{%- endif -%}}"
    ))
    .unwrap();
    let checked = thinking_switch(alias.as_ref(), "m", "org/m");
    assert_eq!(
        checked.switch,
        "thinking switch enable_thinking (on by default, alias thinking)"
    );
    assert_eq!(checked.differences, Vec::new(), "{}", checked.lines);
    assert_eq!(
        (checked.asked.len(), checked.prompts),
        (11, 2),
        "{}",
        checked.lines
    );

    let (_dir, always_open) = templated(&format!(
        "{turns}{{%- if add_generation_prompt -%}}<A>\
         {{%- if thinking -%}}x{{%- endif -%}}<think>{{%- endif -%}}"
    ))
    .unwrap();
    let checked = thinking_switch(always_open.as_ref(), "m", "org/m");
    assert_eq!(checked.switch, "thinking switch thinking (off by default)");
    let differing: Vec<&str> = checked
        .differences
        .iter()
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(
        differing,
        [
            "m/thinking/default",
            "m/thinking/enable_thinking-off",
            "m/thinking/enable_thinking-on",
            "m/thinking/thinking-off",
            "m/thinking/thinking.type-disabled",
            "m/thinking/thinking_mode-chat",
            "m/thinking/thinking_mode-disabled",
            "m/thinking/thinking_mode-enabled",
            "m/thinking/thinking_mode-thinking",
        ],
        "{}",
        checked.lines
    );
    assert!(
        checked.differences.iter().all(|(_, why)| why
            == "the prompt leaves <think> open, but the gateway's thinking switch is off"),
        "{:?}",
        checked.differences
    );

    // An `enable_thinking` that switches the template and loses to its `thinking` key, but
    // closes the think block where the key's off prompt has no tag, is its alias all the same:
    // the switch reads it off, and the template renders the request as sent, closing the block.
    let (_dir, closes) = templated(&format!(
        "{turns}{{%- if add_generation_prompt -%}}<A>\
         {{%- if thinking is defined -%}}{{%- if thinking -%}}<think>{{%- endif -%}}\
         {{%- elif enable_thinking is defined and not enable_thinking -%}}<think></think>\
         {{%- else -%}}<think>{{%- endif -%}}{{%- endif -%}}"
    ))
    .unwrap();
    let checked = thinking_switch(closes.as_ref(), "m", "org/m");
    assert_eq!(
        checked.switch,
        "thinking switch thinking (on by default, alias enable_thinking)"
    );
    assert_eq!(checked.differences, Vec::new(), "{}", checked.lines);

    // Where the two booleans are read together, the renders name no alias, and a `thinking:
    // false` that closes the think block beside an `enable_thinking` key leaves the switch on.
    let (_dir, read_together) = templated(&format!(
        "{turns}{{%- if add_generation_prompt -%}}<A>\
         {{%- if enable_thinking is defined and not enable_thinking -%}}<think></think>\
         {{%- elif thinking is defined and not thinking -%}}<think></think>{{%- endif -%}}\
         {{%- endif -%}}"
    ))
    .unwrap();
    let checked = thinking_switch(read_together.as_ref(), "m", "org/m");
    assert_eq!(
        checked.switch,
        "thinking switch enable_thinking (on by default)"
    );
    let differing: Vec<&str> = checked
        .differences
        .iter()
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(differing, ["m/thinking/thinking-off"], "{}", checked.lines);
    assert!(
        checked.differences[0]
            .1
            .contains("the prompt closes the think block, but the gateway's thinking switch is on"),
        "{:?}",
        checked.differences
    );

    // A template that rewrites the turn (here, lowercased) leaves its generation prompt unknown,
    // so a preamble that names a closed think block is not read as the prompt's state.
    let (_dir, rewritten) = templated(
        "Write your thoughts in <think></think> first.\
         {%- for m in messages -%}<U>{{ m.content | lower }}{%- endfor -%}\
         {%- if add_generation_prompt -%}<A>\
         {%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- endif -%}\
         {%- endif -%}",
    )
    .unwrap();
    let checked = thinking_switch(rewritten.as_ref(), "m", "org/m");
    assert_eq!(
        checked.switch,
        "thinking switch enable_thinking (on by default)"
    );
    assert_eq!(checked.differences, Vec::new(), "{}", checked.lines);

    // Where such a template writes no think tag anywhere, its generation prompt has none either:
    // a template with no switch that opens `<think>` only for a request with tools is read as
    // opening it, and its tagless tool-free prompts disagree with the switch that follows.
    let (_dir, tools_only) = templated(
        "{%- for m in messages -%}<U>{{ m.content | lower }}{%- endfor -%}\
         {%- if add_generation_prompt -%}<A>{%- if tools -%}<think>{%- endif -%}{%- endif -%}",
    )
    .unwrap();
    assert!(tools_only.prefill_opens_think_block());
    let checked = thinking_switch(tools_only.as_ref(), "m", "org/m");
    assert_eq!(checked.switch, "no thinking switch");
    assert_eq!(
        checked.differences.len(),
        checked.asked.len(),
        "{}",
        checked.lines
    );
    assert!(
        checked.differences.iter().all(|(_, why)| why
            == "the gateway's thinking switch reads no request and is on, but the prompt leaves \
                no <think> open"),
        "{:?}",
        checked.differences
    );
}

/// The request that sets no switch and the key's own requests must render: one that does not is
/// a disagreement. A listed entry that covers only a request that did not render is left alone,
/// a refusal saying nothing of agreement.
#[test]
fn a_key_request_that_does_not_render_disagrees_and_a_refused_one_heals_no_entry() {
    let (_dir, refuses_off) = templated(
        "{%- if enable_thinking is defined and not enable_thinking -%}\
         {{ raise_exception('thinking cannot be switched off') }}{%- endif -%}\
         {%- for m in messages -%}<U>{{ m.content }}{%- endfor -%}\
         {%- if add_generation_prompt -%}<A>{%- endif -%}",
    )
    .unwrap();
    let checked = thinking_switch(refuses_off.as_ref(), "m", "org/m");
    assert_eq!(
        checked.switch,
        "thinking switch enable_thinking (on by default)"
    );
    let differing: Vec<&str> = checked
        .differences
        .iter()
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(
        differing,
        ["m/thinking/enable_thinking-off"],
        "{}",
        checked.lines
    );
    assert!(
        checked.differences[0]
            .1
            .starts_with("the request does not render: "),
        "{:?}",
        checked.differences
    );
    // The typed toggle switched off renders the key off too, and is refused alike, but it is
    // not one of the requests that must render.
    assert!(
        checked
            .lines
            .contains("  thinking thinking.type-disabled: not rendered: "),
        "{}",
        checked.lines
    );

    let known = BTreeMap::from([
        (
            "m/thinking/enable_thinking-off",
            "the template refuses its key off",
        ),
        (
            "m/thinking/thinking.type-disabled",
            "the template refuses its key off",
        ),
    ]);
    let mut report = Report::default();
    report.loaded_slugs.insert("m".to_string());
    report.record_thinking(checked, &known, &mut String::new());
    assert_eq!(report.thinking_failures(&known), Vec::<String>::new());
}

/// Requests that render one prompt read the gateway's thinking switch alike, the key's own
/// request setting the reading; a switch that reads no request is on only for a prompt that
/// leaves `<think>` open. A disagreement fails the run unless listed. A listed entry that covers
/// no disagreement fails it too, and so does one of a loaded model that covers no request.
#[test]
fn a_thinking_disagreement_fails_the_run_unless_listed_and_a_stale_entry_fails_it() {
    let model = "org/m";
    let root = tree(&[
        ("m/manifest.toml", &manifest(model)),
        ("m/sets.toml", &sets_toml(&[("render/common", 1)])),
        (
            "m/render/common.jsonl",
            &render_line("m/render/common-0", model),
        ),
    ])
    .unwrap();
    let manifests = read_manifests(root.path()).unwrap();
    // A switch the mock's render ignores: the key's off request renders its on prompt.
    let unmoved = || -> Result<(Arc<dyn Tokenizer>, String), String> {
        let tok = MockTokenizer::new()
            .with_thinking_key_name(ThinkingKeyName::EnableThinking)
            .with_thinking_toggle(ThinkingToggle::DefaultOn);
        Ok((Arc::new(tok), "a mock".to_string()))
    };
    let checked = |known: &BTreeMap<&str, &str>| {
        let (mut stdout, mut lines) = (Vec::new(), Vec::new());
        let report = compare(
            root.path(),
            &manifests,
            &BTreeMap::new(),
            known,
            |_, _| unmoved(),
            &mut Output {
                stdout: &mut stdout,
                report: &mut lines,
                verbose: false,
            },
        )
        .unwrap();
        (
            report.thinking_failures(known),
            String::from_utf8(stdout).unwrap(),
        )
    };

    let (failures, stdout) = checked(&BTreeMap::new());
    assert_eq!(
        failures,
        [
            "thinking requests whose prompt and thinking switch disagree, not listed in \
             KNOWN_THINKING_DIFFERENCES: 2:\n\
             m/thinking/enable_thinking-off: renders the prompt of enable_thinking-on, for which \
             the gateway's thinking switch is on, but is off\n\
             m/thinking/thinking.type-disabled: renders the prompt of enable_thinking-on, for \
             which the gateway's thinking switch is on, but is off"
        ],
        "{stdout}"
    );
    assert!(
        stdout.starts_with(
            "m: 1 cases compared, 1 match, 0 differ, 0 listed, 0 unlisted, 0 stale, 0 carry \
             engine witnesses; thinking switch enable_thinking (on by default): 11 requests on \
             1 prompts, 2 differ, 0 listed\n  thinking differs m/thinking/enable_thinking-off: "
        ),
        "{stdout}"
    );

    let listed = BTreeMap::from([("m/thinking/*", "the mock renders no switch")]);
    assert_eq!(checked(&listed).0, Vec::<String>::new());

    // A model this run did not load (`x`) keeps its entries, as a render entry is kept.
    let stale = BTreeMap::from([
        ("m/thinking/*", "the mock renders no switch"),
        ("m/thinking/thinking-off", "agrees"),
        ("m/thinking/renamed", "no such request"),
        ("x/thinking/*", "a model this run did not load"),
    ]);
    assert_eq!(
        checked(&stale).0,
        [
            "listed in KNOWN_THINKING_DIFFERENCES but agreeing now; remove: \
             m/thinking/thinking-off",
            "listed in KNOWN_THINKING_DIFFERENCES but covering no thinking request asked; \
             remove or rename: m/thinking/renamed",
        ]
    );

    // A switch that reads no request, from a tokenizer that says its prompt opens a think block
    // that the prompt does not open.
    let said_open = MockTokenizer::new().with_prefill_opens_think_block(true);
    let checked = thinking_switch(&said_open, "m", model);
    assert_eq!(
        checked.differences.len(),
        checked.asked.len(),
        "{}",
        checked.lines
    );
    assert!(
        checked.differences.iter().all(|(_, why)| why
            == "the gateway's thinking switch reads no request and is on, but the prompt leaves \
                no <think> open"),
        "{:?}",
        checked.differences
    );
}

#[test]
fn a_failure_shows_its_first_lines_and_counts_the_rest() {
    let report = Path::new("reports/render.txt");
    assert_eq!(capped("header\na\nb", 2, report), "header\na\nb");
    assert_eq!(
        capped("header\na\nb\nc\nd", 2, report),
        "header\na\nb\n... and 2 more lines, every one in reports/render.txt"
    );
}

#[test]
fn the_fan_out_hands_the_items_over_in_their_order_however_they_finish() {
    // Item 0 waits for item 1's signal. Items 2 and 3 may also finish before item 0.
    let item_1_done = AtomicBool::new(false);
    let items = [0, 1, 2, 3];
    let mut handed = Vec::new();
    let ran = in_order_on(
        2,
        &items,
        |&item| {
            if item == 0 {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !item_1_done.load(Ordering::Relaxed) {
                    assert!(Instant::now() < deadline, "item 1 never finished");
                    std::thread::yield_now();
                }
            }
            if item == 1 {
                item_1_done.store(true, Ordering::Relaxed);
            }
            Ok(item * 10)
        },
        |outcome| handed.push(outcome),
    );
    assert_eq!(ran, Ok(()));
    assert_eq!(handed, [0, 10, 20, 30]);
}

#[test]
fn an_error_in_the_fan_out_leaves_the_other_threads_their_item_in_flight_and_no_more() {
    // Item 0 signals before returning its error. The extra wait gives the failing thread
    // time to set the stop flag before the other thread checks for more work.
    let item_0_failed = AtomicBool::new(false);
    let started = AtomicUsize::new(0);
    let items: Vec<usize> = (0..8).collect();
    let ran = in_order_on(
        2,
        &items,
        |&item| {
            if item == 0 {
                item_0_failed.store(true, Ordering::Relaxed);
                return Err("item 0".to_string());
            }
            started.fetch_add(1, Ordering::Relaxed);
            let deadline = Instant::now() + Duration::from_secs(10);
            while !item_0_failed.load(Ordering::Relaxed) {
                assert!(Instant::now() < deadline, "item 0 never failed");
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(200));
            Ok(item)
        },
        |_| {},
    );
    assert_eq!(ran, Err("item 0".to_string()));
    let started = started.load(Ordering::Relaxed);
    assert!(
        started <= 1,
        "{started} items started beside the one that failed; the other thread had one in flight"
    );
}

/// `NoAnswer` drops the connection before replying (`error sending request`).
/// `CutBody` truncates the response body (`error decoding response body`).
#[derive(Clone, Copy)]
enum Reply {
    Head(&'static str),
    NoAnswer,
    CutBody,
}

/// Count requests before replying, even for a dropped connection. Serve replies in order,
/// then stop so further connections are refused. An accept or write failure stops the server
/// early and may show up as a short count or a refused connection.
fn loopback(replies: &'static [Reply]) -> io::Result<(String, Arc<AtomicUsize>)> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}", listener.local_addr()?);
    let served = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&served);
    std::thread::spawn(move || {
        for reply in replies {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") && matches!(stream.read(&mut byte), Ok(1)) {
                request.push(byte[0]);
            }
            count.fetch_add(1, Ordering::SeqCst);
            let answer = match reply {
                Reply::Head(head) => {
                    format!("{head}\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                }
                Reply::NoAnswer => continue,
                Reply::CutBody => {
                    "HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\nok"
                        .to_string()
                }
            };
            if stream.write_all(answer.as_bytes()).is_err() {
                return;
            }
        }
    });
    Ok((url, served))
}

#[test]
fn a_rate_limited_get_is_sent_again_after_the_retry_after_wait() {
    const LIMITED: Reply = Reply::Head("HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0");
    const LIMITED_EVERY_TIME: &[Reply] = &[LIMITED; RATE_LIMITED_TRIES as usize];
    let client = smg::server::blocking_http_client();
    let (url, served) = loopback(&[LIMITED, Reply::Head("HTTP/1.1 200 OK")]).unwrap();
    let answer = fetch(
        &client,
        &format!("{url}/org/m/resolve/r/tokenizer_config.json"),
    )
    .unwrap();
    assert_eq!(answer.status, reqwest::StatusCode::OK);
    assert_eq!(answer.body, b"ok");
    assert_eq!(served.load(Ordering::SeqCst), 2);
    let (url, served) = loopback(LIMITED_EVERY_TIME).unwrap();
    let answer = fetch(
        &client,
        &format!("{url}/org/m/resolve/r/tokenizer_config.json"),
    )
    .unwrap();
    assert_eq!(answer.status, reqwest::StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(served.load(Ordering::SeqCst), RATE_LIMITED_TRIES as usize);
}

/// Use `Retry-After` seconds (ignore HTTP dates), else `ratelimit` seconds left plus one
/// to clear the boundary, else 10 seconds. Cap the wait at one window.
#[test]
fn the_wait_after_a_rate_limit_is_what_the_answer_says_and_a_window_at_most() {
    let headers = |pairs: &[(&'static str, &str)]| {
        let mut map = reqwest::header::HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, value.parse().unwrap());
        }
        map
    };
    assert_eq!(rate_limit_wait(&headers(&[])), Duration::from_secs(10));
    assert_eq!(
        rate_limit_wait(&headers(&[("retry-after", "7")])),
        Duration::from_secs(7)
    );
    assert_eq!(
        rate_limit_wait(&headers(&[("ratelimit", "\"resolvers\";r=0;t=240")])),
        Duration::from_secs(241)
    );
    assert_eq!(
        rate_limit_wait(&headers(&[
            ("retry-after", "Wed, 21 Oct 2026 07:28:00 GMT"),
            ("ratelimit", "\"resolvers\";r=0;t=30"),
        ])),
        Duration::from_secs(31)
    );
    assert_eq!(
        rate_limit_wait(&headers(&[
            ("retry-after", "7"),
            ("ratelimit", "\"resolvers\";r=0;t=240")
        ])),
        Duration::from_secs(7)
    );
    assert_eq!(
        rate_limit_wait(&headers(&[("ratelimit", "\"resolvers\";r=0;t=1000")])),
        RATE_LIMIT_WINDOW
    );
}

/// Exhausting rate-limit retries under the download lock must leave the lock usable.
#[test]
fn a_cached_download_outlives_a_rate_limit_and_a_failed_download_before_it() {
    const LIMITED: Reply = Reply::Head("HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0");
    const LIMITED_EVERY_TIME: &[Reply] = &[LIMITED; RATE_LIMITED_TRIES as usize];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    let (url, served) = loopback(LIMITED_EVERY_TIME).unwrap();
    let failed = std::thread::spawn({
        let path = path.clone();
        move || cached_download(&smg::server::blocking_http_client(), &url, &path, 2)
    })
    .join();
    assert!(
        failed.is_err(),
        "limited at every try, the download must fail"
    );
    assert_eq!(served.load(Ordering::SeqCst), RATE_LIMITED_TRIES as usize);
    assert!(!path.exists(), "a failed download leaves no file");
    let (url, served) = loopback(&[LIMITED, Reply::Head("HTTP/1.1 200 OK")]).unwrap();
    cached_download(&smg::server::blocking_http_client(), &url, &path, 2);
    assert_eq!(fs::read(&path).unwrap(), b"ok");
    assert_eq!(served.load(Ordering::SeqCst), 2);
    cached_download(&smg::server::blocking_http_client(), &url, &path, 2);
    assert_eq!(
        served.load(Ordering::SeqCst),
        2,
        "a cached file is not fetched again"
    );
}

/// Keep retry and download lock fixes identical in both copies of `hub_fetch.rs`.
#[test]
fn the_hub_fetch_module_is_the_tokenizer_crate_s_copy() {
    assert_eq!(
        include_str!("../../src/routers/grpc/tokenizer_cache/hub_fetch.rs"),
        include_str!("../../../crates/tokenizer/tests/common/hub_fetch.rs"),
        "the two hub_fetch.rs copies have drifted"
    );
}

#[test]
fn a_file_the_checkpoint_does_not_serve_is_asked_for_once() {
    let client = smg::server::blocking_http_client();
    let (url, served) = loopback(&[Reply::Head("HTTP/1.1 404 Not Found")]).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for _ in 0..2 {
        let got = download(&client, &url, "org/m", "r", dir.path(), "config.json", 2).unwrap();
        assert!(got.is_none());
    }
    assert!(dir.path().join("config.json.absent").is_file());
    assert_eq!(served.load(Ordering::SeqCst), 1);
}

#[test]
#[expect(
    clippy::print_stdout,
    reason = "the requests counted and the times measured are test diagnostic output"
)]
fn a_download_whose_body_breaks_is_sent_again_and_lands_on_the_second_try() {
    let client = smg::server::blocking_http_client();
    let dir = tempfile::tempdir().unwrap();
    let (url, served) = loopback(&[Reply::CutBody, Reply::Head("HTTP/1.1 200 OK")]).unwrap();
    let started = Instant::now();
    let path = download(&client, &url, "org/m", "r", dir.path(), "tokenizer.json", 2)
        .unwrap()
        .expect("the file lands on the second try");
    let elapsed = started.elapsed();
    assert_eq!(fs::read(&path).unwrap(), b"ok");
    assert_eq!(served.load(Ordering::SeqCst), 2);
    assert!(
        elapsed >= TRANSPORT_ERROR_WAIT,
        "the wait before the second try was {elapsed:?}"
    );
    assert!(
        !dir.path()
            .join(format!("tokenizer.json.{}.part", std::process::id()))
            .exists(),
        "no part is left behind"
    );
    println!("a body broken once: 2 requests, the file landed after {elapsed:?}");
    let (url, served) = loopback(&[Reply::Head("HTTP/1.1 200 OK")]).unwrap();
    let started = Instant::now();
    download(&client, &url, "org/m", "r", dir.path(), "config.json", 2)
        .unwrap()
        .expect("the file lands on the first try");
    let elapsed = started.elapsed();
    assert_eq!(
        served.load(Ordering::SeqCst),
        1,
        "a whole first answer is one request"
    );
    println!("a whole first answer: 1 request, the file landed after {elapsed:?}");
}

/// Keep the first answered error so a later connection failure cannot make the loader skip.
#[test]
fn a_broken_body_reads_as_answered_and_no_answer_does_not() {
    const TRIES: usize = TRANSPORT_ERROR_RETRIES as usize + 1;
    const CUT_EVERY_TIME: &[Reply] = &[Reply::CutBody; TRIES];
    const NO_ANSWER_EVER: &[Reply] = &[Reply::NoAnswer; TRIES];
    const ANSWERED_THEN_NOT: &[Reply] = &{
        let mut replies = [Reply::NoAnswer; TRIES];
        replies[0] = Reply::CutBody;
        replies
    };
    let client = smg::server::blocking_http_client();
    let fetch_error = |replies: &'static [Reply]| {
        let (url, served) = loopback(replies).unwrap();
        let error = fetch(&client, &format!("{url}/org/m/resolve/r/tokenizer.json")).unwrap_err();
        assert_eq!(served.load(Ordering::SeqCst), replies.len());
        error
    };
    // Each fetch waits out every retry: the three run at once.
    let [cut, no_answer, answered_then_not] = std::thread::scope(|scope| {
        [CUT_EVERY_TIME, NO_ANSWER_EVER, ANSWERED_THEN_NOT]
            .map(|replies| scope.spawn(move || fetch_error(replies)))
            .map(|fetching| fetching.join().unwrap())
    });
    assert!(answered(&cut), "a body cut under the read is an answer");
    assert!(!answered(&no_answer), "no connection is no answer");
    assert!(
        answered(&answered_then_not),
        "the first answered error is kept past later tries that never connected"
    );
}

/// Bound retries so the loader can report the model as unloaded instead of hanging.
#[test]
#[expect(
    clippy::print_stdout,
    reason = "the requests counted and the times measured are test diagnostic output"
)]
fn a_download_that_breaks_at_every_try_fails_after_the_bounded_retries() {
    const BROKEN_EVERY_TIME: &[Reply] = &{
        let mut replies = [Reply::CutBody; TRANSPORT_ERROR_RETRIES as usize + 1];
        replies[0] = Reply::NoAnswer;
        replies
    };
    let client = smg::server::blocking_http_client();
    let dir = tempfile::tempdir().unwrap();
    let (url, served) = loopback(BROKEN_EVERY_TIME).unwrap();
    let started = Instant::now();
    let error = download(&client, &url, "org/m", "r", dir.path(), "tokenizer.json", 2).unwrap_err();
    let elapsed = started.elapsed();
    assert!(
        error.starts_with(&format!("GET {url}/org/m/resolve/r/tokenizer.json: ")),
        "{error}"
    );
    assert_eq!(
        served.load(Ordering::SeqCst),
        TRANSPORT_ERROR_RETRIES as usize + 1
    );
    let waits: Duration = (0..TRANSPORT_ERROR_RETRIES)
        .map(|retry| (TRANSPORT_ERROR_WAIT * 2u32.pow(retry)).min(TRANSPORT_ERROR_LONGEST_WAIT))
        .sum();
    assert!(
        elapsed >= waits,
        "the waits of {waits:?} in all were honoured: {elapsed:?}"
    );
    assert!(!dir.path().join("tokenizer.json").exists());
    assert!(!dir
        .path()
        .join(format!("tokenizer.json.{}.part", std::process::id()))
        .exists());
    println!(
        "broken at every try: {} requests, failed after {elapsed:?}: {error}",
        served.load(Ordering::SeqCst)
    );
}
