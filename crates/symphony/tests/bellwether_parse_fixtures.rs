//! Parity with bellwether's parse fixtures. The run is opt-in: without `BELLWETHER_FIXTURES` (a
//! bellwether `fixtures/` directory) it prints a skip notice and passes.

#[expect(
    dead_code,
    reason = "the integration tests share these helpers, and this one keeps an id by its number, not its shape"
)]
mod common;

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    num::NonZeroUsize,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use common::{bytes_of, chunkings, prompt, quoting::quoting, replay, replay_after};
use openai_protocol::common::Tool;
use serde::Deserialize;
use symphony::{
    adapt,
    formats::{deepseek_v4_1::TAG_TOKENS, for_model, groups, table_for, Table},
    grammar::Options,
    shape::CallLayout,
    Bound, CallId, Declared, DropReason, Engine, EngineFinish, Event, Events, Format, Grammar,
    Input, ParseError, Parser, Text, TokenSpan,
};

const FIXTURES_ENV: &str = "BELLWETHER_FIXTURES";
const SAMPLE_ENV: &str = "SYMPHONY_SAMPLE_EVERY";
const VERBOSE_ENV: &str = "BELLWETHER_VERBOSE";
const REPORT_DIR_ENV: &str = "BELLWETHER_REPORT_DIR";
const SHOWN: usize = 20;
const HAND_WRITTEN_SETS: &[&str] = &["common", "turns"];
const EVERY_SPLIT_UP_TO: usize = 256;
const SLUG: &str = "qwen3-8b";
const SKIPPED: &[(&str, &str)] = &[
    // bellwether re-recorded its sets without the common set, so the probes its family lists have
    // no fixture; replayed once bellwether records them.
    (
        "step-3.5-flash",
        "bellwether #149 dropped its common set, so the listed probes have no fixture to meet",
    ),
];
const MODELS: &[(&str, GenerationPrompt)] = &[
    ("qwen3-8b", GenerationPrompt::ModelWritesTheThought),
    ("qwen3-4b-saferl", GenerationPrompt::ModelWritesTheThought),
    ("qwen3-0.6b", GenerationPrompt::ModelWritesTheThought),
    ("qwen3-235b-a22b", GenerationPrompt::ModelWritesTheThought),
    ("qwen3-30b-a3b", GenerationPrompt::ModelWritesTheThought),
    (
        "qwen3-nemotron-235b-a22b-genrm",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("qwen3-4b-instruct-2507", GenerationPrompt::Plain),
    ("qwen3-30b-a3b-instruct-2507", GenerationPrompt::Plain),
    ("qwen3-235b-a22b-instruct-2507", GenerationPrompt::Plain),
    (
        "qwen3-4b-thinking-2507",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-30b-a3b-thinking-2507",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-235b-a22b-thinking-2507",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("pacore-8b", GenerationPrompt::AlwaysOpensTheThought),
    ("qwen3-next-80b-a3b-instruct", GenerationPrompt::Plain),
    (
        "qwen3-next-80b-a3b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("qwen3-vl-2b-instruct", GenerationPrompt::Plain),
    ("qwen3-vl-4b-instruct", GenerationPrompt::Plain),
    ("qwen3-vl-8b-instruct", GenerationPrompt::Plain),
    ("aescode-8b", GenerationPrompt::Plain),
    ("aescode-32b", GenerationPrompt::Plain),
    ("visual-erm", GenerationPrompt::Plain),
    ("wevisone-vl-4b", GenerationPrompt::Plain),
    ("wevisone-vl-2b", GenerationPrompt::Plain),
    ("qwen3-vl-30b-a3b-instruct", GenerationPrompt::Plain),
    ("qwen3-vl-32b-instruct", GenerationPrompt::Plain),
    ("qwen3-vl-235b-a22b-instruct", GenerationPrompt::Plain),
    (
        "qwen3-vl-2b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-vl-4b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-vl-8b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-vl-30b-a3b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-vl-32b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-vl-235b-a22b-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "qwen3-omni-30b-a3b-instruct",
        GenerationPrompt::ModelWritesTheThought,
    ),
    (
        "qwen3-omni-30b-a3b-thinking",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("qwen2.5-0.5b-instruct", GenerationPrompt::Plain),
    ("qwen2.5-1.5b-instruct", GenerationPrompt::Plain),
    ("qwen2.5-7b-instruct-1m", GenerationPrompt::Plain),
    ("qwen2.5-14b-instruct-1m", GenerationPrompt::Plain),
    ("qwen2.5-vl-3b-instruct", GenerationPrompt::Plain),
    ("qwen2.5-vl-7b-instruct", GenerationPrompt::Plain),
    ("qwen2.5-vl-32b-instruct", GenerationPrompt::Plain),
    ("qwen2.5-omni-7b", GenerationPrompt::Plain),
    ("qwen3.5-0.8b", GenerationPrompt::Plain),
    ("qwen3.5-2b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("qwen3.5-4b", GenerationPrompt::OpensTheThought),
    ("qwen3.5-9b", GenerationPrompt::OpensTheThought),
    ("userrepgen-4b", GenerationPrompt::OpensTheThought),
    ("qwen3.5-27b", GenerationPrompt::OpensTheThought),
    ("qwen3.5-35b-a3b", GenerationPrompt::OpensTheThought),
    ("qwen3.5-122b-a10b", GenerationPrompt::OpensTheThought),
    ("qwen3.6-27b", GenerationPrompt::OpensTheThought),
    ("qwen3.6-35b-a3b", GenerationPrompt::OpensTheThought),
    ("qwen3.8-27b", GenerationPrompt::OpensTheThought),
    ("qwen3.8-flash-next", GenerationPrompt::OpensTheThought),
    ("qwen3.8-2.4t-a95b", GenerationPrompt::AlwaysOpensTheThought),
    ("qwen3-coder-30b-a3b-instruct", GenerationPrompt::Plain),
    ("qwen3-coder-next", GenerationPrompt::Plain),
    ("qwen-agentworld-35b-a3b", GenerationPrompt::OpensTheThought),
    ("qwen-drive-1.0-4b", GenerationPrompt::OpensTheThought),
    ("ripple-65b-preview", GenerationPrompt::ModelDecides),
    ("ornith-1.5-122b", GenerationPrompt::OpensTheThought),
    ("zaya1-74b-preview", GenerationPrompt::OpensTheThought),
    (
        "zaya1-74b-preview-legacy",
        GenerationPrompt::OpensTheThought,
    ),
    ("zaya1-8b", GenerationPrompt::OpensTheThought),
    ("zaya1-8b-legacy", GenerationPrompt::OpensTheThought),
    ("memt-1.0-nano", GenerationPrompt::OpensTheThought),
    ("sage-a1.5", GenerationPrompt::OpensTheThought),
    ("naive-n0.5-flash", GenerationPrompt::ModelWritesTheThought),
    ("flint", GenerationPrompt::ModelDecides),
    (
        "glm5.3-flash-e192-dgx-spark",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("kolibri-1", GenerationPrompt::ModelWritesTheThought),
    ("spark-x2.6-4b", GenerationPrompt::OpensTheThought),
    ("minimax-m3.1-flash", GenerationPrompt::ModelDecides),
    (
        "qwen3.8-27b-w4a16-autoround-rtx3090",
        GenerationPrompt::OpensTheThought,
    ),
    ("ovisocr3", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("silentvision-52m", GenerationPrompt::Plain),
    ("mage-vl-cowork", GenerationPrompt::OpensTheThought),
    ("flora-rewarder", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("flora-captioner", GenerationPrompt::Plain),
    ("minimax-h3-image-pe", GenerationPrompt::OpensTheThought),
    (
        "minicpm-v-4.7-1b",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "minicpm-v-4.7-35b-a3b",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "minicpm-ocr-1.0",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "minicpm-ocr-jev",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "lightonocr-3-4b",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "lightonocr-3-0.8b",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    ("lightonocr-3-1b", GenerationPrompt::Plain),
    ("deepseek-v4.1-flash", GenerationPrompt::OpensTheThought),
    ("deepseek-v4-flash", GenerationPrompt::OpensTheThought),
    ("deepseek-v4-pro", GenerationPrompt::OpensTheThought),
    ("deepseek-v3.2", GenerationPrompt::OpensTheThoughtWhenAsked),
    (
        "deepseek-v3.2-speciale",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    (
        "deepseek-v3.2-exp",
        GenerationPrompt::OpensTheThoughtWhenAsked,
    ),
    ("kimi-k2-instruct", GenerationPrompt::Plain),
    ("kimi-k2-instruct-0905", GenerationPrompt::Plain),
    ("kimi-k2-thinking", GenerationPrompt::ModelDecides),
    ("kimi-k2.5", GenerationPrompt::OpensTheThoughtOrClosesIt),
    ("kimi-k2.6", GenerationPrompt::OpensTheThoughtOrClosesIt),
    ("kimi-k2.7-code", GenerationPrompt::AlwaysOpensTheThought),
    ("deepseek-v3.1", GenerationPrompt::Plain),
    ("deepseek-v3-0324", GenerationPrompt::Plain),
    ("deepseek-v3-0324-bf16", GenerationPrompt::Plain),
    ("deepseek-r1-0528", GenerationPrompt::Plain),
    ("deepseek-r1-0528-qwen3-8b", GenerationPrompt::Plain),
    ("deepseek-r1-bf16", GenerationPrompt::Plain),
    ("deepseek-r1-distill-llama-8b", GenerationPrompt::Plain),
    ("deepseek-r1-distill-qwen-1.5b", GenerationPrompt::Plain),
    ("kimi-k3", GenerationPrompt::OpensTheThoughtOrTheAnswer),
    ("muse-glimmer-30b", GenerationPrompt::ModelDecides),
    ("muse-spark-open-816b-a42b", GenerationPrompt::ModelDecides),
    ("webworld-32b", GenerationPrompt::ModelWritesTheThought),
    ("webworld-14b", GenerationPrompt::ModelWritesTheThought),
    ("k-exaone-236b-a23b", GenerationPrompt::OpensTheThought),
    (
        "youtu-parsing-omni",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("hermes-4-14b", GenerationPrompt::Plain),
    ("granite-4.1-3b", GenerationPrompt::Plain),
    ("granite-switch-4.1-8b", GenerationPrompt::Plain),
    ("granite-4.1-3b-llmon-preview", GenerationPrompt::Plain),
    ("ai21-jamba2-3b", GenerationPrompt::Plain),
    ("step-3.5-flash", GenerationPrompt::AlwaysOpensTheThought),
    ("step-5-preview", GenerationPrompt::AlwaysOpensTheThought),
    ("nanbeige4.2-3b", GenerationPrompt::OpensTheThought),
    ("nanbeige4.3-33b", GenerationPrompt::OpensTheThought),
    ("arete-27b", GenerationPrompt::OpensTheThought),
    ("lbs-27b", GenerationPrompt::OpensTheThought),
    ("singvl-s1-4b", GenerationPrompt::OpensTheThought),
    ("zoomgain-9b", GenerationPrompt::OpensTheThought),
    ("zwz2-27b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("zwz2-9b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("mimo-v2.5", GenerationPrompt::ModelWritesTheThought),
    (
        "mimo-v2.6-flash-rl",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("mimo-v2.6-pro-rl", GenerationPrompt::ModelWritesTheThought),
    (
        "mimo-v2.6-distill-qwen-9b",
        GenerationPrompt::ModelWritesTheThought,
    ),
    (
        "nvidia-nemotron-3-nano-30b-a3b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "seed-oss-36b-instruct",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("hy4", GenerationPrompt::AlwaysOpensTheThought),
    ("hy4-flash", GenerationPrompt::AlwaysOpensTheThought),
    ("hy4-preview", GenerationPrompt::AlwaysOpensTheThought),
    (
        "hy-memory-30b-a3b",
        GenerationPrompt::OpensTheThoughtByEffort,
    ),
    ("longcat-2.5", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("ling-3.0-flash", GenerationPrompt::OpensTheThought),
    ("ling-3.1-flash", GenerationPrompt::OpensTheThought),
    ("glm-5.3-flash", GenerationPrompt::AlwaysOpensTheThought),
    ("glm-4.6", GenerationPrompt::ModelWritesTheThought),
    ("k2-horizon-36b", GenerationPrompt::AlwaysOpensTheThought),
    ("jais-3-32b-fp8", GenerationPrompt::AlwaysOpensTheThought),
    (
        "jais-3-mova-36b-a4b-fp8",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("iquest-q1", GenerationPrompt::OpensTheThought),
    ("tinyllama-1.1b-chat-v1.0", GenerationPrompt::Plain),
    ("phi-4-mini-instruct", GenerationPrompt::Plain),
    ("phi-4-multimodal-instruct", GenerationPrompt::Plain),
    ("midashenglm-spatial", GenerationPrompt::Plain),
    ("audio-flamingo-3-hf", GenerationPrompt::Plain),
    ("bar-2x7b-base", GenerationPrompt::Plain),
    ("bitcpm-cann-3b-unquantized", GenerationPrompt::Plain),
    ("minicpm4-8b-marlin-vllm", GenerationPrompt::Plain),
    (
        "minicpm4-8b-eagle-frspec-qat-cpmcu",
        GenerationPrompt::Plain,
    ),
    ("caprl-internvl3.5-8b", GenerationPrompt::Plain),
    ("internvl3-5-8b-hf", GenerationPrompt::Plain),
    ("cogalign-llava-ov-0-5b", GenerationPrompt::Plain),
    (
        "deep-ignorance-unfiltered-instruct-test",
        GenerationPrompt::Plain,
    ),
    ("dogr", GenerationPrompt::Plain),
    ("dots.mocr", GenerationPrompt::Plain),
    ("dots.ocr.base", GenerationPrompt::Plain),
    ("olmo-3-7b-instruct", GenerationPrompt::Plain),
    ("lfm2.5-1.2b-instruct", GenerationPrompt::ModelDecides),
    ("lfm2.5-vl-450m", GenerationPrompt::Plain),
    ("lfm2.5-vl-450m-extract", GenerationPrompt::Plain),
    ("lfm2.5-2.6b-base", GenerationPrompt::Plain),
    ("lfm2.5-230m-base", GenerationPrompt::Plain),
    ("lfm2.5-8b-a1b-base", GenerationPrompt::Plain),
    ("lfm2.5-230m", GenerationPrompt::ModelDecides),
    ("lfm2.5-8b-a1b", GenerationPrompt::ModelDecides),
    ("lfm2.5-24b-a2b", GenerationPrompt::AlwaysOpensTheThought),
    ("lfm2-1.2b", GenerationPrompt::Plain),
    ("lfm2-1.2b-rag", GenerationPrompt::Plain),
    ("lfm2-2.6b", GenerationPrompt::Plain),
    ("lfm2-2.6b-exp", GenerationPrompt::Plain),
    ("lfm2-2.6b-longevity", GenerationPrompt::Plain),
    ("lfm2-350m-extract", GenerationPrompt::Plain),
    ("lfm2-350m-math", GenerationPrompt::Plain),
    ("lfm2-350m-pii-extract-jp", GenerationPrompt::Plain),
    ("lfm2-8b-a1b", GenerationPrompt::Plain),
    ("lfm2-vl-1.6b", GenerationPrompt::Plain),
    ("lfm2-vl-3b", GenerationPrompt::Plain),
    ("lfm2.5-1.2b-base", GenerationPrompt::Plain),
    ("lfm2.5-1.2b-jp", GenerationPrompt::Plain),
    ("lfm2.5-1.2b-jp-202606", GenerationPrompt::Plain),
    ("lfm2.5-350m-base", GenerationPrompt::Plain),
    ("lfm2.5-vl-1.6b", GenerationPrompt::Plain),
    ("lfm2.5-vl-1.6b-extract", GenerationPrompt::Plain),
    ("llama-4-scout-17b-16e-instruct", GenerationPrompt::Plain),
    (
        "llama-4-maverick-17b-128e-instruct",
        GenerationPrompt::Plain,
    ),
    ("llama-xlam-2-8b-fc-r", GenerationPrompt::Plain),
    ("xlam-2-1b-fc-r", GenerationPrompt::Plain),
    ("xlam-2-3b-fc-r", GenerationPrompt::Plain),
    ("xlam-2-32b-fc-r", GenerationPrompt::Plain),
    (
        "command-a-reasoning-08-2025",
        GenerationPrompt::ModelDecides,
    ),
    ("c4ai-command-r-v01", GenerationPrompt::Plain),
    ("mistral-small-24b-instruct-2501", GenerationPrompt::Plain),
    ("minimax-m3", GenerationPrompt::ModelDecides),
    ("minimax-m2", GenerationPrompt::AlwaysOpensTheThought),
    ("minimax-m2.7", GenerationPrompt::AlwaysOpensTheThought),
    ("inkling", GenerationPrompt::ModelDecides),
    ("inkling-2-small", GenerationPrompt::ModelOpensTheTurn),
    ("minicpm5-2b", GenerationPrompt::ModelWritesTheThought),
    ("minicpm5-1b", GenerationPrompt::ModelWritesTheThought),
    ("minicpm5-1b-base", GenerationPrompt::ModelWritesTheThought),
    ("minicpm5-1b-sft", GenerationPrompt::ModelWritesTheThought),
    ("colgrep-agent-2b", GenerationPrompt::ModelWritesTheThought),
    ("dots3-note-prev", GenerationPrompt::ModelWritesTheThought),
    ("laguna-xs.2", GenerationPrompt::MarkerAlone),
    ("gemma-4-e4b-it", GenerationPrompt::ModelDecides),
    ("otel-2.0-llm-31b-it", GenerationPrompt::ModelDecides),
    (
        "nvidia-nemotron-3.5-bolt-e4b-bf16",
        GenerationPrompt::ModelDecides,
    ),
    ("agentcpm-explore", GenerationPrompt::ModelWritesTheThought),
    (
        "ai21-jamba-reasoning-3b",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("astabrief-8b", GenerationPrompt::ModelWritesTheThought),
    ("baichuan-m3-235b", GenerationPrompt::AlwaysOpensTheThought),
    ("caprl-qwen3vl-4b", GenerationPrompt::Plain),
    ("caprl-video-4b", GenerationPrompt::Plain),
    ("contextpilot-14b", GenerationPrompt::ModelWritesTheThought),
    ("falcon-h1r-7b", GenerationPrompt::ModelDecides),
    (
        "nemotron-cascade-14b-thinking",
        GenerationPrompt::ModelDecides,
    ),
    (
        "nemotron-orchestrator-8b",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("falcon-h1-tiny-90m-instruct", GenerationPrompt::Plain),
    (
        "nemotron-research-goosereason-4b-instruct",
        GenerationPrompt::Plain,
    ),
    ("opencodereasoning-nemotron-7b", GenerationPrompt::Plain),
    ("arex-2", GenerationPrompt::OpensTheThought),
    ("arex-base", GenerationPrompt::OpensTheThought),
    ("arex-turbo", GenerationPrompt::OpensTheThought),
    ("cosmos3-edge", GenerationPrompt::OpensTheThought),
    (
        "cosmos3-edge-policy-droid",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nemotron-cascade-2-30b-a3b",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3-nano-4b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3-super-120b-a12b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3-ultra-550b-a55b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3.5-lightning-30b-a3b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-labs-3-elastic-30b-a3b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-labs-3-puzzle-75b-a9b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-3.5-bolt-74b-a9b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    (
        "nvidia-nemotron-labs-dory1.0-4b-bf16",
        GenerationPrompt::OpensTheThought,
    ),
    ("nld-uni", GenerationPrompt::OpensTheThought),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-basketball",
        GenerationPrompt::OpensTheThought,
    ),
    ("lfm3-1.7b", GenerationPrompt::OpensTheThought),
    ("lfm3-vl-2b", GenerationPrompt::OpensTheThought),
    ("d1-2b", GenerationPrompt::OpensTheThought),
    ("lfm3-omni-2b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("glm-4.5v", GenerationPrompt::ModelWritesTheThought),
    ("glyph", GenerationPrompt::ModelWritesTheThought),
    ("glm-4.6v", GenerationPrompt::ModelWritesTheThought),
    ("glm-4.6v-flash", GenerationPrompt::ModelWritesTheThought),
    ("atria-dawn-preview", GenerationPrompt::OpensTheThought),
    ("atria-dawn", GenerationPrompt::OpensTheThought),
    ("glm-4.7", GenerationPrompt::OpensTheThought),
    ("glm-4.7-flash", GenerationPrompt::OpensTheThought),
    ("glm-5", GenerationPrompt::OpensTheThought),
    ("glm-5.1", GenerationPrompt::OpensTheThought),
    ("glm-5.2", GenerationPrompt::OpensTheThought),
    ("glm-5.3", GenerationPrompt::AlwaysOpensTheThought),
    ("minimax-m2.5", GenerationPrompt::AlwaysOpensTheThought),
    ("d1-3b", GenerationPrompt::ModelDecides),
    ("devstral-2-123b-instruct-2512", GenerationPrompt::Plain),
    (
        "ministral-3-14b-instruct-2512-bf16",
        GenerationPrompt::Plain,
    ),
    (
        "ministral-3-14b-reasoning-2512",
        GenerationPrompt::ModelDecides,
    ),
    ("ministral-3-3b-instruct-2512", GenerationPrompt::Plain),
    ("ministral-3-3b-instruct-2512-bf16", GenerationPrompt::Plain),
    ("ministral-3-8b-instruct-2512-bf16", GenerationPrompt::Plain),
    ("mistral-medium-3.5-128b", GenerationPrompt::ModelDecides),
    ("mistral-small-4-119b-2603", GenerationPrompt::ModelDecides),
    ("mistral-large-4-1t-a52b", GenerationPrompt::ModelDecides),
    (
        "nemochonk-flash-422b-a24b-preview",
        GenerationPrompt::ModelDecides,
    ),
    (
        "dler-llama-nemotron-8b-merge-research",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3-3-nemotron-super-49b-v1-5",
        GenerationPrompt::ModelDecides,
    ),
    ("llama-3.1-nemotron-nano-8b-v1", GenerationPrompt::Plain),
    ("llama-3-1-nemotron-ultra-253b-v1", GenerationPrompt::Plain),
    ("areal-boba-2-14b", GenerationPrompt::ModelWritesTheThought),
    ("areal-boba-2-32b", GenerationPrompt::ModelWritesTheThought),
    ("areal-boba-2-8b", GenerationPrompt::ModelWritesTheThought),
    (
        "areal-sea-235b-a22b",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "areal-tau2-telecom-sft-30b",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "areal-tau2-telecom-user-sft-30b",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("exaone-4.5-33b", GenerationPrompt::OpensTheThought),
    ("a.x-3.1-light", GenerationPrompt::Plain),
    ("a.x-4.0", GenerationPrompt::Plain),
    ("a.x-4.0-light", GenerationPrompt::Plain),
    ("baichuanmed-ocr-7b", GenerationPrompt::Plain),
    (
        "bytedance-seed-oss-36b-alternate-tokenizer",
        GenerationPrompt::Plain,
    ),
    ("caller", GenerationPrompt::Plain),
    ("caprl-3b", GenerationPrompt::Plain),
    ("zerogui-osworld-7b", GenerationPrompt::Plain),
    ("videochat-r1-7b-caption", GenerationPrompt::Plain),
    ("ui-venus-navi-72b", GenerationPrompt::Plain),
    ("ui-venus-ground-72b", GenerationPrompt::Plain),
    ("ui-tars-2b-sft", GenerationPrompt::Plain),
    ("thyme-rl", GenerationPrompt::Plain),
    ("scalecua-32b", GenerationPrompt::Plain),
    ("olmocr-2-7b-1025", GenerationPrompt::Plain),
    ("jedi-7b-1080p", GenerationPrompt::Plain),
    ("evisrag-7b", GenerationPrompt::Plain),
    ("cosmos-reason1-7b", GenerationPrompt::Plain),
    ("caprl-eval-3b", GenerationPrompt::Plain),
    ("cogalign-internvl2-5-mpo-4b", GenerationPrompt::Plain),
    ("crispers-7b-v1", GenerationPrompt::Plain),
    ("ernie-image-aes", GenerationPrompt::Plain),
    ("fara1.5-27b", GenerationPrompt::OpensTheThought),
    ("fara1.5-9b", GenerationPrompt::OpensTheThought),
    ("h2o-lightning-4b", GenerationPrompt::OpensTheThought),
    ("huatuogpt-3-27b", GenerationPrompt::OpensTheThought),
    (
        "llama-3-1-nemotron-ultra-253b-cpt-v1",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-1m-instruct",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-2m-instruct",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-4m-instruct",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3.1-nemotron-safety-guard-8b-v3",
        GenerationPrompt::Plain,
    ),
    (
        "llama-3.3-nemotron-70b-reward-principle",
        GenerationPrompt::Plain,
    ),
    ("llama-3.2-1b-instruct", GenerationPrompt::Plain),
    ("llama-3.2-11b-vision-instruct", GenerationPrompt::Plain),
    ("llama-3.1-8b-instruct", GenerationPrompt::Plain),
    ("llama-3.3-70b-instruct", GenerationPrompt::Plain),
    ("functiongemma-270m-it", GenerationPrompt::Plain),
    ("beam-1.0-501b-a23b", GenerationPrompt::ModelDecides),
    ("beam-1.0-501b-a23b-fp8", GenerationPrompt::ModelDecides),
    ("beam-1.0-501b-a23b-nvfp4", GenerationPrompt::ModelDecides),
    ("ergo", GenerationPrompt::OpensTheThought),
    ("a.x-3.1", GenerationPrompt::Plain),
    ("arcee-supernova-v1", GenerationPrompt::Plain),
    ("baichuan-m2-32b", GenerationPrompt::ModelDecides),
    ("cosineverifier-tool-4b", GenerationPrompt::ModelDecides),
    ("exaone-4.0-32b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("fun-audio-chat-8b", GenerationPrompt::ModelDecides),
    ("game-rl-qwen2.5-vl-7b", GenerationPrompt::Plain),
    ("granite-4.0-3b-vision", GenerationPrompt::Plain),
    ("granite-4.0-h-1b", GenerationPrompt::Plain),
    ("granite-4.0-h-tiny", GenerationPrompt::Plain),
    ("granite-speech-4.1-2b-plus", GenerationPrompt::Plain),
    ("granite-vision-4.1-4b", GenerationPrompt::Plain),
    ("hermes-3-llama-3.1-8b", GenerationPrompt::Plain),
    ("huatuogpt-3-grader-8b", GenerationPrompt::Plain),
    ("hy-mt2-30b-a3b", GenerationPrompt::OpensTheThoughtByEffort),
    (
        "justrl-ii-base-model",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("k-exaone-2.0-750b-a37b", GenerationPrompt::OpensTheThought),
    ("kanana-2-30b-a3b-instruct", GenerationPrompt::ModelDecides),
    (
        "kanana-2-30b-a3b-instruct-2601",
        GenerationPrompt::ModelDecides,
    ),
    (
        "kanana-2-30b-a3b-thinking-2601",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("kanana-2-3b-instruct", GenerationPrompt::Plain),
    ("kimi-dev-72b", GenerationPrompt::Plain),
    ("laguna-m.1", GenerationPrompt::MarkerAlone),
    ("laguna-s-2.1", GenerationPrompt::OpensTheThought),
    ("laguna-xs-2.1", GenerationPrompt::MarkerAlone),
    ("ling-1t", GenerationPrompt::ModelDecides),
    ("ling-2.6-1t", GenerationPrompt::ModelDecides),
    ("ling-2.6-flash", GenerationPrompt::ModelDecides),
    ("ling-3.0-flash-fin", GenerationPrompt::OpensTheThought),
    ("ling-3.0-flash-vl-fp4", GenerationPrompt::OpensTheThought),
    ("ling-3.0-tiny", GenerationPrompt::OpensTheThought),
    ("ling-flash-2.0", GenerationPrompt::ModelDecides),
    ("llava-critic-r1-7b-llama32v", GenerationPrompt::Plain),
    ("marco-mini-instruct", GenerationPrompt::Plain),
    ("marco-nano-instruct", GenerationPrompt::Plain),
    ("mellum2-12b-a2.5b-instruct", GenerationPrompt::Plain),
    (
        "mellum2-12b-a2.5b-thinking",
        GenerationPrompt::ModelWritesTheThought,
    ),
    (
        "mellum2.1-12b-a2.5b-thinking",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("mimo-embodied-7b", GenerationPrompt::Plain),
    (
        "mimo-v2.5-pro-base",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("mimo-vl-7b-rl-2508", GenerationPrompt::Plain),
    ("mindlink-32b-0801", GenerationPrompt::Plain),
    ("mindlink-72b-0801", GenerationPrompt::Plain),
    ("minicpm-v-4.6", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("minicpm-v-4.6-thinking", GenerationPrompt::OpensTheThought),
    ("minimax-m2.1", GenerationPrompt::AlwaysOpensTheThought),
    ("moss-vl-realtime", GenerationPrompt::Plain),
    ("moss-vl-realtime-sglang", GenerationPrompt::Plain),
    ("nanbeige4.1-3b", GenerationPrompt::ModelDecides),
    (
        "north-mini-code-1.0",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-tennis",
        GenerationPrompt::OpensTheThought,
    ),
    ("olmo-3-7b-instruct-dpo", GenerationPrompt::Plain),
    ("olmo-3-7b-instruct-sft", GenerationPrompt::Plain),
    ("olmo-3.1-32b-instruct", GenerationPrompt::Plain),
    ("olmo-hybrid-instruct-sft-7b", GenerationPrompt::Plain),
    ("oreal-32b-sft", GenerationPrompt::Plain),
    ("oreal-7b", GenerationPrompt::Plain),
    ("oreal-7b-sft", GenerationPrompt::Plain),
    (
        "preferred-medrect-32b",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("qwen-image-bench", GenerationPrompt::OpensTheThought),
    ("qwen2.5-32b-dialoguereason", GenerationPrompt::Plain),
    ("qwen2.5-vl-7b-surg-cholect50", GenerationPrompt::Plain),
    (
        "qwen3-nemotron-32b-genrm-principle",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("qwen3-next-moe", GenerationPrompt::ModelDecides),
    ("ring-2.6-1t", GenerationPrompt::ModelDecides),
    ("rnj-1-instruct", GenerationPrompt::Plain),
    ("scijudge-30b", GenerationPrompt::Plain),
    ("scijudge-30b-2605", GenerationPrompt::Plain),
    ("sepsisagent-4b", GenerationPrompt::Plain),
    ("shieldvlm-7b-qwen", GenerationPrompt::Plain),
    ("singguard-0.8b", GenerationPrompt::OpensTheThoughtWhenAsked),
    ("singguard-2b", GenerationPrompt::Plain),
    ("singguard-4b", GenerationPrompt::Plain),
    (
        "stage2-umt-qwen2-5-7b-1m-tome16-mlp",
        GenerationPrompt::Plain,
    ),
    ("tcandon-router", GenerationPrompt::Plain),
    ("tiny-qwen3-moe-2.8b-0.7b", GenerationPrompt::Plain),
    ("tiny-qwen35-1.8b-a0.8b", GenerationPrompt::OpensTheThought),
    ("tmax-4b", GenerationPrompt::OpensTheThought),
    ("tmax-8b", GenerationPrompt::ModelWritesTheThought),
    ("tmax-9b", GenerationPrompt::OpensTheThought),
    ("tmax-sft-8b", GenerationPrompt::ModelWritesTheThought),
    ("trinity-large-preview", GenerationPrompt::Plain),
    (
        "trinity-large-thinking",
        GenerationPrompt::AlwaysOpensTheThought,
    ),
    ("trinity-nano-preview", GenerationPrompt::Plain),
    ("ui-venus-2-9b", GenerationPrompt::OpensTheThought),
    (
        "ultravox-v0-7-glm-4-6",
        GenerationPrompt::ModelWritesTheThought,
    ),
    ("virtuoso-large", GenerationPrompt::Plain),
    ("virtuoso-medium-v2", GenerationPrompt::Plain),
    ("virtuoso-small-v2", GenerationPrompt::Plain),
];

const TABLES_WITHOUT_A_SLUG: &[(Table, &str)] = &[
    (
        Table::Steptml,
        "bellwether has render fixtures for step3 and no parse sets",
    ),
    (
        Table::GptOss,
        "no group in the registry and no parse sets in bellwether",
    ),
    (
        Table::Kimi,
        "no group in the registry and no parse sets in bellwether",
    ),
    (
        Table::Sarashina,
        "no group in the registry and no parse sets in bellwether",
    ),
];

trait Recorded: Copy {
    fn think_markers(self) -> (&'static str, &'static str);
    fn respells_arguments(self) -> bool;
    fn quotes_values(self) -> bool;
    fn holds_a_list_after_content(self) -> bool;
    fn known_differences(self, slug: &str, prompt: GenerationPrompt) -> Vec<KnownDifference>;
    fn allowances(self, slug: &str, prompt: GenerationPrompt) -> Vec<Allowance>;
}

impl Recorded for Table {
    fn think_markers(self) -> (&'static str, &'static str) {
        match self {
            Self::SeedOss => ("<seed:think>", "</seed:think>"),
            Self::Hy4 => ("<think:opensource>", "</think:opensource>"),
            Self::MinimaxM3 => ("<mm:think>", "</mm:think>"),
            Self::KimiK3 => ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
            Self::MuseSpark => (" to=self<|message|>", "<|eom|>"),
            Self::Inkling | Self::Inkling2 => ("<|content_thinking|>", "<|end_message|>"),
            Self::Gemma4 => ("<|channel>thought\n", "<channel|>"),
            Self::K2Horizon => ("<ifm|think>", "</ifm|think>"),
            Self::LongCat => ("<longcat_think>", "</longcat_think>"),
            Self::Command => ("<|START_THINKING|>", "<|END_THINKING|>"),
            Self::MistralV13 => ("[THINK]", "[/THINK]"),
            Self::Beam => ("<|channel|>analysis<|message|>", "<|end|>"),
            Self::Ergo => ("<ctrl1>", "<ctrl2>"),
            _ => ("<think>", "</think>"),
        }
    }

    fn respells_arguments(self) -> bool {
        matches!(
            self,
            Self::Inkling | Self::Inkling2 | Self::Gemma4 | Self::FunctionGemma | Self::Ergo
        )
    }

    fn quotes_values(self) -> bool {
        matches!(self, Self::Llama4 | Self::Lfm2_5Quoted)
    }

    fn holds_a_list_after_content(self) -> bool {
        matches!(self, Self::Llama4)
    }

    fn known_differences(self, slug: &str, prompt: GenerationPrompt) -> Vec<KnownDifference> {
        let list = match self {
            Self::Qwen3 | Self::Qwen2_5 | Self::Ripple => KNOWN_DIFFERENCES,
            Self::Qwen3Tagged | Self::Qwen3TaggedDirect | Self::Step5 => KNOWN_TAGGED_DIFFERENCES,
            Self::SeedOss
            | Self::Hy4
            | Self::Olmo3
            | Self::Llama4
            | Self::Xlam
            | Self::Json
            | Self::KimiK3
            | Self::MuseSpark
            | Self::K2Horizon
            | Self::Inkling
            | Self::Inkling2
            | Self::Gemma4
            | Self::FunctionGemma
            | Self::Command
            | Self::Mistral
            | Self::MistralV13
            | Self::LongCat
            | Self::GptOss
            | Self::Ergo
            | Self::Beam
            | Self::Sarashina
            | Self::Plain => &[],
            Self::Ling | Self::Glm | Self::Glm4 => KNOWN_TAGGED_DIFFERENCES,
            Self::IQuest
            | Self::HyV3
            | Self::DeepSeekV3_2
            | Self::DeepSeekV3
            | Self::DeepSeekV3_1
            | Self::DeepSeekV4
            | Self::DeepSeekV4_1
            | Self::KimiK2
            | Self::Kimi
            | Self::Lfm2_5
            | Self::Lfm2_5Quoted
            | Self::Lfm2_5SingleQuoted
            | Self::MinimaxM2
            | Self::Steptml
            | Self::MiniCpm5
            | Self::Dots3
            | Self::LlamaNemotron
            | Self::Zaya => KNOWN_REASONING_PROBE,
            Self::MinimaxM3 => KNOWN_M3_DIFFERENCES,
        };
        list.iter()
            .copied()
            .filter(|known| !prompt.writes_no_thought_unasked() || known.id != REASONING_PROBE.id)
            .filter(|known| !REFUSED_PROBES.contains(&(slug, known.id)))
            .collect()
    }

    fn allowances(self, slug: &str, prompt: GenerationPrompt) -> Vec<Allowance> {
        if !corpus_allowances_on() {
            return Vec::new();
        }
        let mut allowed = Vec::new();
        if matches!(
            self,
            Self::Qwen3Tagged
                | Self::Qwen3TaggedDirect
                | Self::SeedOss
                | Self::Hy4
                | Self::HyV3
                | Self::Ling
                | Self::IQuest
                | Self::Glm
                | Self::LongCat
        ) {
            allowed.push(Allowance::DeclaredTypeConflict);
        }
        if prompt == GenerationPrompt::Plain {
            allowed.push(Allowance::ReasoningNotWritten);
        }
        if CONTENT_OR_CALLS.contains(&slug) {
            allowed.push(Allowance::CallsNotWritten);
        }
        if self == Self::Xlam {
            allowed.push(Allowance::ContentNotWritten);
        }
        if self == Self::MinimaxM3 {
            allowed.push(Allowance::DeclaredTypeConflict);
            allowed.push(Allowance::NullNotWritten);
        }
        if matches!(self, Self::Qwen3Tagged | Self::Qwen3TaggedDirect) {
            allowed.push(Allowance::ContentTrimmed);
        }
        allowed
    }
}

const K3_ANSWER_OPEN: &str = "<|open|>response<|sep|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenerationPrompt {
    OpensTheThought,
    AlwaysOpensTheThought,
    OpensTheThoughtOrTheAnswer,
    OpensTheThoughtOrClosesIt,
    OpensTheThoughtWhenAsked,
    OpensTheThoughtByEffort,
    ModelWritesTheThought,
    Plain,
    ModelDecides,
    MarkerAlone,
    ModelOpensTheTurn,
}

impl GenerationPrompt {
    fn text(self, fixture: &Fixture, format: &Format, table: Table) -> String {
        self.text_for(&fixture.request, format, table)
    }

    fn text_for(self, request: &Request, format: &Format, table: Table) -> String {
        let mut text = match self {
            Self::ModelOpensTheTurn => String::new(),
            _ => format.turn_opener().unwrap_or_default().to_string(),
        };
        text.push_str(&self.tail_for(request, table));
        text
    }

    fn tail_for(self, request: &Request, table: Table) -> String {
        let (open, close) = table.think_markers();
        let opened = format!("{open}\n");
        let closed = format!("{open}\n\n{close}\n\n");
        match (self, request.thinking_off()) {
            (Self::ModelOpensTheTurn, _) => close.to_string(),
            (Self::Plain | Self::ModelDecides, _) | (Self::ModelWritesTheThought, false) => {
                String::new()
            }
            (Self::OpensTheThought | Self::ModelWritesTheThought, true) => closed,
            (Self::OpensTheThought, false) | (Self::AlwaysOpensTheThought, _) => opened,
            (Self::OpensTheThoughtOrTheAnswer, true) => K3_ANSWER_OPEN.to_string(),
            (Self::OpensTheThoughtOrClosesIt, _) if request.thinking_kwarg_off() => {
                format!("{open}{close}")
            }
            (Self::OpensTheThoughtOrClosesIt, _) => opened,
            (Self::OpensTheThoughtOrTheAnswer, false) => opened,
            (Self::OpensTheThoughtByEffort, _) if request.effort_asks_for_a_thought() => {
                open.to_string()
            }
            (Self::OpensTheThoughtByEffort, _) => format!("{open}{close}"),
            (Self::OpensTheThoughtWhenAsked, _) if request.thinking_on() => opened,
            (Self::OpensTheThoughtWhenAsked, _) => closed,
            (Self::MarkerAlone, _) if request.thinking_on() => open.to_string(),
            (Self::MarkerAlone, _) => close.to_string(),
        }
    }

    fn writes_no_thought_unasked(self) -> bool {
        matches!(
            self,
            Self::Plain
                | Self::OpensTheThoughtWhenAsked
                | Self::OpensTheThoughtByEffort
                | Self::MarkerAlone
        )
    }
}

#[test]
fn every_recorded_model_is_in_the_registry() {
    for (slug, _) in MODELS {
        let model = model_of(slug);
        assert!(for_model(&model).is_some(), "{slug}: not in the registry");
    }
}

#[test]
#[expect(
    clippy::print_stdout,
    reason = "prints the reached-table count as test diagnostic output"
)]
fn every_table_has_a_slug_or_the_reason_it_has_none() {
    let mut reached = [false; Table::ALL.len()];
    for (slug, _) in MODELS {
        if SKIPPED.iter().any(|(skipped, _)| skipped == slug) {
            continue;
        }
        let table =
            table_for(&model_of(slug)).unwrap_or_else(|| panic!("{slug}: not in the registry"));
        reached[table as usize] = true;
    }
    let mut problems = Vec::new();
    for table in Table::ALL {
        let is_reached = reached[table as usize];
        let is_listed = TABLES_WITHOUT_A_SLUG.iter().any(|(t, _)| *t == table);
        if !is_reached && !is_listed {
            problems.push(format!(
                "{}: reached by no unskipped slug in MODELS and not listed in \
                 TABLES_WITHOUT_A_SLUG",
                table.name()
            ));
        } else if is_reached && is_listed {
            problems.push(format!(
                "{}: listed in TABLES_WITHOUT_A_SLUG but reached by MODELS; remove it",
                table.name()
            ));
        }
    }
    let count = reached.iter().filter(|&&hit| hit).count();
    println!("{count} of {} tables reached by a slug", Table::ALL.len());
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

const MEASURED_OPENERS: &[(&str, &str)] = &[
    ("k-exaone-236b-a23b", "<|assistant|>"),
    (
        "granite-4.1-3b",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    (
        "granite-switch-4.1-8b",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    // The template writes two characters it draws anew at every render before the role
    // header's close mark, so the replay starts at that mark, the last text every render shares.
    ("granite-4.1-3b-llmon-preview", "<|close|>"),
    ("laguna-xs.2", "<assistant>"),
    ("spark-x2.6-4b", "<｜start▁of▁sentence｜><|Bot|>"),
    ("a.x-3.1-light", "<|im_start|><|assistant|>"),
    ("a.x-4.0", "<|im_start|><|assistant|>"),
    ("a.x-4.0-light", "<|im_start|><|assistant|>"),
    (
        "bytedance-seed-oss-36b-alternate-tokenizer",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.2-1b-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.2-11b-vision-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.1-8b-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.3-70b-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    ("exaone-4.5-33b", "<|assistant|>"),
    (
        "llama-3-1-nemotron-ultra-253b-cpt-v1",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-1m-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-2m-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.1-nemotron-8b-ultralong-4m-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.1-nemotron-safety-guard-8b-v3",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "llama-3.3-nemotron-70b-reward-principle",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    ("youtu-parsing-omni", "<|begin_of_text|>assistant\n"),
    ("a.x-3.1", "<|im_start|><|assistant|>"),
    (
        "arcee-supernova-v1",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    ("exaone-4.0-32b", "[|assistant|]"),
    (
        "granite-4.0-3b-vision",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    (
        "granite-4.0-h-1b",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    (
        "granite-4.0-h-tiny",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    (
        "granite-speech-4.1-2b-plus",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    (
        "granite-vision-4.1-4b",
        "<|start_of_role|>assistant<|end_of_role|>",
    ),
    ("k-exaone-2.0-750b-a37b", "<|assistant|>"),
    ("laguna-m.1", "<assistant>"),
    ("laguna-s-2.1", "<assistant>"),
    ("laguna-xs-2.1", "<assistant>"),
    ("ling-1t", "<role>ASSISTANT</role>"),
    ("ling-2.6-1t", "<role>ASSISTANT</role>"),
    ("ling-2.6-flash", "<role>ASSISTANT</role>"),
    ("ling-flash-2.0", "<role>ASSISTANT</role>"),
    (
        "llava-critic-r1-7b-llama32v",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
    (
        "rnj-1-instruct",
        "<|start_header_id|>assistant<|end_header_id|>",
    ),
];

const MEASURED_AFTER: &[(&str, &str)] = &[
    ("cosmos3-edge", "\n"),
    ("cosmos3-edge-policy-droid", "\n"),
    ("nemotron-cascade-2-30b-a3b", "\n"),
    ("nvidia-nemotron-3-nano-30b-a3b-bf16", "\n"),
    ("nvidia-nemotron-3-nano-4b-bf16", "\n"),
    ("nvidia-nemotron-3-super-120b-a12b-bf16", "\n"),
    ("nvidia-nemotron-3-ultra-550b-a55b-bf16", "\n"),
    ("nvidia-nemotron-3.5-lightning-30b-a3b-bf16", "\n"),
    ("nvidia-nemotron-labs-3-elastic-30b-a3b-bf16", "\n"),
    ("nvidia-nemotron-labs-3-puzzle-75b-a9b-bf16", "\n"),
    ("nvidia-nemotron-3.5-super-vl-120b-a12b-bf16", "\n"),
    ("nvidia-nemotron-3.5-bolt-74b-a9b-bf16", "\n"),
    ("nvidia-nemotron-labs-dory1.0-4b-bf16", "\n"),
    ("nld-uni", "\n"),
    ("nvidia-nemotronlabs-ai-for-media-sports-basketball", "\n"),
    ("step-3.5-flash", "\n"),
    ("lfm3-1.7b", ""),
    ("lfm3-vl-2b", ""),
    ("lfm3-omni-2b", ""),
    ("d1-2b", ""),
    ("nvidia-nemotronlabs-ai-for-media-sports-tennis", "\n"),
    ("trinity-large-thinking", "\n"),
];

#[test]
fn every_measured_opener_and_text_after_the_close_is_the_registrys() {
    for (slug, _) in MEASURED_OPENERS.iter().chain(MEASURED_AFTER) {
        assert!(
            MODELS.iter().any(|(recorded, _)| recorded == slug),
            "{slug}: measured but not recorded"
        );
    }
    for (slug, _) in MODELS {
        let model = model_of(slug);
        let table = table_for(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
        let mut expected = table.format();
        if let Some((_, opener)) = MEASURED_OPENERS
            .iter()
            .find(|(measured, _)| measured == slug)
        {
            expected = expected.opens_turn(opener);
        }
        if let Some((_, after)) = MEASURED_AFTER.iter().find(|(measured, _)| measured == slug) {
            expected = expected.with_thought_after(after);
        }
        assert_eq!(
            for_model(&model),
            Some(expected),
            "{slug}: the registry's opener and text after the thought's close"
        );
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the skip notice and the count are test diagnostic output"
)]
fn every_recorded_models_text_after_the_thoughts_close_is_the_registrys() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let mut read = Vec::new();
    let mut wrong = Vec::new();
    for (slug, _) in MODELS {
        let measured = MEASURED_AFTER.iter().any(|(measured, _)| measured == slug);
        let mut unread = |why: String| {
            if measured {
                wrong.push(format!("{slug}: {why}"));
            }
        };
        let format =
            for_model(&model_of(slug)).unwrap_or_else(|| panic!("{slug}: not in the registry"));
        let Some(thought) = format.layout().and_then(|layout| layout.thought.as_ref()) else {
            continue;
        };
        let Some(close) = thought.close.as_deref() else {
            continue;
        };
        if format.name() == "dots3" {
            continue;
        }
        let (render, parse) = (
            sets_of(&root, slug, "render").unwrap_or_else(|e| panic!("{e}")),
            sets_of(&root, slug, "parse").unwrap_or_else(|e| panic!("{e}")),
        );
        if render.is_none() && parse.is_none() {
            continue;
        }
        let sources = [
            (
                "the rendered call turn",
                render,
                "/render/tools-call-arguments-object",
            ),
            (
                "the recorded thinking-on call",
                parse,
                "/parse/call-single-thinking-on",
            ),
        ];
        let texts: Vec<(&str, String)> = sources
            .into_iter()
            .filter_map(|(source, sets, suffix)| Some((source, sets?, suffix)))
            .filter_map(|(source, sets, suffix)| {
                let text = fs::read_to_string(sets.dir.join("common.jsonl")).ok()?;
                text.lines()
                    .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                    .find(|case| case["id"].as_str().is_some_and(|id| id.ends_with(suffix)))
                    .and_then(|case| case["reference"]["text"].as_str().map(str::to_string))
                    .map(|text| (source, text))
            })
            .collect();
        if texts.is_empty() {
            unread(
                "no rendered tools-call-arguments-object nor recorded call-single-thinking-on \
                 with a reference text"
                    .to_string(),
            );
            continue;
        }
        let opener = Table::named(format.name()).map_or("<think>", |table| table.think_markers().0);
        let Some((source, rendered, at)) = texts.iter().find_map(|(source, text)| {
            let from = text
                .find(opener)
                .filter(|&open| text.find(close).is_some_and(|first| first < open))
                .unwrap_or(0);
            text[from..]
                .find(close)
                .map(|at| from + at)
                .filter(|at| text[at + close.len()..].contains('<'))
                .map(|at| (*source, text, at))
        }) else {
            unread(format!(
                "no {close:?} followed by a call in the rendered call turn or the recorded \
                 thinking-on call"
            ));
            continue;
        };
        let rest = &rendered[at + close.len()..];
        let after = &*thought.after;
        if after.starts_with('<') {
            if !rest.starts_with(after) {
                wrong.push(format!(
                    "{slug} ({}): the template writes {:?} after {close:?} before the call in {source}, the registry {after:?}",
                    format.name(),
                    rest.get(..after.len()).unwrap_or(rest)
                ));
            }
            read.push(*slug);
            continue;
        }
        let between = &rest[..rest.find('<').unwrap_or(rest.len())];
        if !between.chars().all(|c| c == '\n' || c == ' ') {
            unread(format!(
                "{between:?} between {close:?} and the call is message text"
            ));
            continue;
        }
        if between != after {
            wrong.push(format!(
                "{slug} ({}): the template writes {between:?} after {close:?} before the call in {source}, the registry {after:?}",
                format.name()
            ));
        }
        read.push(*slug);
    }
    eprintln!(
        "{} recorded models' text after the close read: {}",
        read.len(),
        read.join(", ")
    );
    assert!(
        !read.is_empty(),
        "no text after the close read under {}: is it the fixtures/ directory?",
        root.display()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const CALL_TAGS: (&str, &str) = ("<tool_call>", "</tool_call>");

fn call_tags(format: &Format) -> Option<(String, String)> {
    if format
        .layout()
        .is_some_and(|layout| layout.call != CallLayout::default())
    {
        return None;
    }
    let tool: Tool = serde_json::from_value(serde_json::json!({
        "type": "function",
        "function": {"name": "f"},
    }))
    .ok()?;
    let mut tag = format.grammar_for(&[tool], Options::default())?;
    while let Grammar::Sequence(parts) = tag {
        tag = parts.into_iter().next_back()?;
    }
    let Grammar::TriggeredTags { triggers, tags, .. } = tag else {
        return None;
    };
    let end = match &tags.first()?.end {
        Bound::Text(text) => text,
        Bound::Texts(texts) => texts.first()?,
    };
    let close = format
        .terminal_texts()
        .filter(|terminal| !terminal.is_empty() && end.ends_with(terminal))
        .max_by_key(|terminal| terminal.len())?;
    Some((triggers.into_iter().next()?, close.to_string()))
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the skip notice and the count are test diagnostic output"
)]
fn every_recorded_models_text_between_two_calls_is_one_its_tag_takes() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let (mut read, mut none, mut twice, mut wrong) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (slug, _) in MODELS {
        let model = model_of(slug);
        let format = for_model(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
        let Some(expected) = format
            .layout()
            .and_then(|layout| layout.between_calls.as_deref())
        else {
            continue;
        };
        let Some((open, close)) = call_tags(&format) else {
            continue;
        };
        let (open, close) = (open.as_str(), close.as_str());
        let sets = [
            ("parse", "/parse/calls-parallel-two"),
            ("render", "/render/tools-history-parallel-calls"),
        ]
        .map(|(kind, suffix)| {
            let sets = sets_of(&root, slug, kind).unwrap_or_else(|e| panic!("{e}"));
            (sets, suffix)
        });
        if sets.iter().all(|(sets, _)| sets.is_none()) {
            continue;
        }
        let [recorded, rendered] = sets.map(|(sets, suffix)| {
            let text = fs::read_to_string(sets?.dir.join("common.jsonl")).ok()?;
            text.lines()
                .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                .find(|case| case["id"].as_str().is_some_and(|id| id.ends_with(suffix)))
                .and_then(|case| case["reference"]["text"].as_str().map(str::to_string))
        });
        let between = between_two_calls_of(recorded.as_deref(), rendered.as_deref(), open, close);
        let Some((source, between)) = between else {
            if MEASURED_AFTER.iter().any(|(measured, _)| measured == slug) {
                wrong.push(format!(
                    "{slug}: no two calls between {open:?} and {close:?} in the recorded \
                     calls-parallel-two nor in the rendered tools-history-parallel-calls"
                ));
            }
            continue;
        };
        if between.is_empty() {
            none.push(*slug);
        } else if between == expected.repeat(2) {
            twice.push(*slug);
        } else if between != expected {
            wrong.push(format!(
                "{slug} ({}): the template writes {:?} between two calls in {source}, the registry {expected:?}",
                format.name(),
                between.chars().take(80).collect::<String>()
            ));
        }
        read.push(*slug);
    }
    eprintln!(
        "{} recorded models' text between two calls read: {}; {} of them write nothing there: {}; \
         {} write the registry's text twice: {}",
        read.len(),
        read.join(", "),
        none.len(),
        none.join(", "),
        twice.len(),
        twice.join(", ")
    );
    assert!(
        !read.is_empty(),
        "no text between two calls read under {}: is it the fixtures/ directory?",
        root.display()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn between_the_last_two_calls<'a>(text: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let second = text.rfind(open)?;
    let first = text[..second].rfind(close)?;
    text[..first]
        .contains(open)
        .then(|| &text[first + close.len()..second])
}

fn between_two_calls_of<'a>(
    recorded: Option<&'a str>,
    rendered: Option<&'a str>,
    open: &str,
    close: &str,
) -> Option<(&'static str, &'a str)> {
    let (source, text) = recorded
        .map(|text| ("the recorded two calls", text))
        .or_else(|| rendered.map(|text| ("the rendered history of two calls", text)))?;
    Some((source, between_the_last_two_calls(text, open, close)?))
}

#[test]
fn a_recorded_turn_of_one_block_is_not_read_in_the_prompt_instead() {
    let (open, close) = ("<calls>", "</calls>");
    let recorded = "<calls>\n<call>a</call>\n<call>b</call>\n</calls>";
    let rendered = format!("Print <calls> first and </calls> last.<user>hi<assistant>{recorded}");
    assert_eq!(
        between_the_last_two_calls(&rendered, open, close),
        Some(" last.<user>hi<assistant>"),
        "the prompt alone reads as two calls"
    );
    assert_eq!(
        between_two_calls_of(Some(recorded), Some(&rendered), open, close),
        None
    );
    let (open, close) = CALL_TAGS;
    let recorded = "<tool_call>a</tool_call>\n<tool_call>b</tool_call>";
    let rendered = format!("<assistant>{recorded}<user>hi<assistant>");
    assert_eq!(
        between_two_calls_of(None, Some(&rendered), open, close),
        Some(("the rendered history of two calls", "\n"))
    );
    assert_eq!(
        between_two_calls_of(Some(recorded), Some(&rendered), open, close),
        Some(("the recorded two calls", "\n"))
    );
    assert_eq!(between_two_calls_of(None, None, open, close), None);
}

#[test]
fn the_text_between_two_calls_is_read_between_the_last_calls_tags() {
    let (open, close) = CALL_TAGS;
    for table in [Table::Qwen3, Table::Qwen3Tagged] {
        assert_eq!(
            call_tags(&table.format()),
            Some((open.to_string(), close.to_string())),
            "{}",
            table.name()
        );
    }
    for table in [Table::MuseSpark, Table::KimiK2] {
        assert_eq!(call_tags(&table.format()), None, "{}", table.name());
    }
    for table in Table::ALL {
        let format = table.format();
        let says = format.layout().is_some_and(|layout| {
            layout.between_calls.is_some() && layout.call == CallLayout::default()
        });
        if says && !matches!(table, Table::MistralV13) {
            assert!(call_tags(&format).is_some(), "{}", table.name());
        }
    }
    let between = |text| between_the_last_two_calls(text, open, close);
    assert_eq!(
        between("<tool_call>\n{\"name\": \"a\"}\n</tool_call>\n<tool_call>\n{\"name\": \"b\"}\n</tool_call>"),
        Some("\n")
    );
    assert_eq!(
        between("<tool_call>\n{\"name\": \"a\"}\n</tool_call><tool_call>\n{\"name\": \"b\"}\n</tool_call>"),
        Some(""),
        "a template that writes nothing between two calls"
    );
    assert_eq!(
        between(
            "within <tool_call></tool_call> XML tags:\n<tool_call>\n{}\n</tool_call><|im_end|>\n\
             <|im_start|>assistant\n<tool_call>\n{\"name\": \"a\"}\n</tool_call>\n\n<tool_call>\n\
             {\"name\": \"b\"}\n</tool_call><|im_end|>\n"
        ),
        Some("\n\n")
    );
    assert_eq!(
        between("<tool_call>\n{\"name\": \"a\"}\n</tool_call>"),
        None,
        "one call"
    );
    assert_eq!(
        between("</tool_call>\n<tool_call>\n{}"),
        None,
        "a close no call opened"
    );
}

#[derive(Debug)]
struct Sets {
    dir: PathBuf,
    primary: Option<String>,
}

fn sets_of(root: &std::path::Path, slug: &str, kind: &str) -> Result<Option<Sets>, String> {
    let own = root.join(slug).join(kind);
    if own.is_dir() {
        return Ok(Some(Sets {
            dir: own,
            primary: None,
        }));
    }
    let Some(primary) = group_of(&root.join(slug).join("manifest.toml"))? else {
        return Ok(None);
    };
    let dir = root.join(&primary).join(kind);
    Ok(dir.is_dir().then_some(Sets {
        dir,
        primary: Some(primary),
    }))
}

/// An unreadable `group` is an error, not None, because a None would read as an unrecorded slug and
/// skip the member instead of failing the run.
fn group_of(manifest: &std::path::Path) -> Result<Option<String>, String> {
    let text = match fs::read_to_string(manifest) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read {}: {e}", manifest.display())),
    };
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "group" {
            continue;
        }
        let value = value.trim();
        let slug = value
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .filter(|slug| !slug.is_empty() && !slug.contains(['/', '\\', '"']));
        return match slug {
            Some(slug) => Ok(Some(slug.to_string())),
            None => Err(format!(
                "{}: `group = {value}` is not a double-quoted slug; a member's manifest names \
                 its group's primary as `group = \"<slug>\"`",
                manifest.display()
            )),
        };
    }
    Ok(None)
}

struct TempTree(PathBuf);

impl TempTree {
    fn new(name: &str) -> std::io::Result<Self> {
        let pid = std::process::id();
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("symphony-bellwether-{name}-{pid}"));
        fs::create_dir_all(&root)?;
        Ok(Self(root))
    }
}

impl Drop for TempTree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_recorded_slugs_sets_are_its_own() {
    let tree = TempTree::new("own").expect("a temporary tree");
    fs::create_dir_all(tree.0.join("primary/parse")).expect("the primary's sets");
    let sets = sets_of(&tree.0, "primary", "parse")
        .expect("a readable tree")
        .expect("recorded");
    assert_eq!(sets.dir, tree.0.join("primary/parse"));
    assert!(sets.primary.is_none());
}

#[test]
fn a_members_sets_are_its_groups_primarys() {
    let tree = TempTree::new("member").expect("a temporary tree");
    fs::create_dir_all(tree.0.join("primary/parse")).expect("the primary's sets");
    fs::create_dir_all(tree.0.join("member")).expect("the member's directory");
    fs::write(
        tree.0.join("member/manifest.toml"),
        "model    = \"org/Member\"\nrevision = \"0123abcd\"\ntier     = 3\n\
         # group = \"not-this-one\"\ngroup    = \"primary\"\n\n\
         [inputs]  # sha256 of each oracle input\n\"tokenizer.json\" = \"group\"\n",
    )
    .expect("the member's manifest");
    let sets = sets_of(&tree.0, "member", "parse")
        .expect("a readable tree")
        .expect("the group is recorded");
    assert_eq!(sets.dir, tree.0.join("primary/parse"));
    assert_eq!(sets.primary.as_deref(), Some("primary"));
    assert!(
        sets_of(&tree.0, "member", "render")
            .expect("a readable tree")
            .is_none(),
        "the group has no render sets"
    );
}

#[test]
fn a_slug_without_sets_or_a_recorded_group_is_not_recorded() {
    let tree = TempTree::new("unrecorded").expect("a temporary tree");
    fs::create_dir_all(tree.0.join("lonely")).expect("a member's directory");
    fs::write(
        tree.0.join("lonely/manifest.toml"),
        "model = \"org/Lonely\"\ngroup = \"absent\"\n",
    )
    .expect("a manifest naming a group the tree lacks");
    fs::create_dir_all(tree.0.join("primary")).expect("a primary's directory");
    fs::write(
        tree.0.join("primary/manifest.toml"),
        "model = \"org/Primary\"\n",
    )
    .expect("a primary's manifest before its sets");
    for slug in ["lonely", "primary", "missing"] {
        assert!(
            sets_of(&tree.0, slug, "parse")
                .expect("a readable tree")
                .is_none(),
            "{slug}"
        );
    }
}

#[test]
fn a_group_value_this_reader_cannot_read_ends_the_run() {
    let tree = TempTree::new("malformed").expect("a temporary tree");
    fs::create_dir_all(tree.0.join("primary/parse")).expect("the primary's sets");
    for (slug, line) in [
        ("literal", "group = 'primary'"),
        ("comment", "group = \"primary\"  # the group"),
        ("escape", "group = \"pri\\\"mary\""),
        ("separator", "group = \"../primary\""),
        ("empty", "group = \"\""),
    ] {
        fs::create_dir_all(tree.0.join(slug)).expect("the member's directory");
        fs::write(
            tree.0.join(slug).join("manifest.toml"),
            format!("model = \"org/{slug}\"\n{line}\n"),
        )
        .expect("the member's manifest");
        let error = sets_of(&tree.0, slug, "parse")
            .expect_err("a group value this reader cannot read is an error, not a skip");
        assert!(
            error.contains(slug) && error.contains("double-quoted slug"),
            "{slug}: {error}"
        );
    }
}

/// A name with an underscore (AstaBrief_8B) is found through the registry's own groups, not by the
/// case-insensitive match.
fn model_of(slug: &str) -> String {
    let slug_of = |id: &str| {
        id.rsplit('/')
            .next()
            .unwrap_or(id)
            .to_ascii_lowercase()
            .replace('_', "-")
    };
    groups()
        .flat_map(|(model, also, _)| std::iter::once(model).chain(also.iter().copied()))
        .find(|id| slug_of(id) == slug)
        .map_or_else(|| slug.to_string(), str::to_string)
}

const CORPUS_ALLOWANCES_ENV: &str = "SYMPHONY_CORPUS_ALLOWANCES";

fn corpus_allowances_on() -> bool {
    std::env::var(CORPUS_ALLOWANCES_ENV).is_ok_and(|value| !value.is_empty() && value != "0")
}

const CONTENT_OR_CALLS: &[&str] = &[
    "qwen2.5-vl-3b-instruct",
    "qwen2.5-vl-7b-instruct",
    "qwen2.5-vl-32b-instruct",
    "qwen2.5-omni-7b",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Allowance {
    DeclaredTypeConflict,
    ReasoningNotWritten,
    CallsNotWritten,
    ContentNotWritten,
    NullNotWritten,
    ContentTrimmed,
}

#[derive(Clone, Copy)]
struct KnownDifference {
    id: &'static str,
    reason: &'static str,
    calls: usize,
    finish: &'static str,
}

const KNOWN_DIFFERENCES: &[KnownDifference] = &[
    REASONING_PROBE,
    KnownDifference {
        id: "parse/content-with-marker-in-code-fence",
        reason: "the content holds a complete `<tool_call>` block inside a code fence; the parser makes \
                 a call of it, as every marker parser does, and the reference keeps it as content \
                 (bellwether #16)",
        calls: 1,
        finish: "tool_calls",
    },
];

const REFUSED_PROBES: &[(&str, &str)] = &[
    ("laguna-xs.2", "parse/reasoning-with-marker-text"),
    (
        "qwen3.8-2.4t-a95b",
        "parse/content-with-marker-in-code-fence",
    ),
    ("glm-4.6", "parse/reasoning-with-marker-text"),
    (
        "ai21-jamba-reasoning-3b",
        "parse/content-with-marker-in-code-fence",
    ),
    ("glm-4.5v", "parse/reasoning-with-marker-text"),
    ("glm-4.6v", "parse/reasoning-with-marker-text"),
    ("glm-4.6v-flash", "parse/reasoning-with-marker-text"),
    ("glm-4.7", "parse/reasoning-with-marker-text"),
    ("glm-4.7-flash", "parse/reasoning-with-marker-text"),
    ("glm-5", "parse/reasoning-with-marker-text"),
    ("glm-5.1", "parse/reasoning-with-marker-text"),
    ("glm-5.2", "parse/reasoning-with-marker-text"),
    ("glyph", "parse/reasoning-with-marker-text"),
    (
        "llama-3-3-nemotron-super-49b-v1-5",
        "parse/reasoning-with-marker-text",
    ),
    ("kimi-k2-thinking", "parse/reasoning-with-marker-text"),
    ("kimi-k2.5", "parse/reasoning-with-marker-text"),
    ("kimi-k2.6", "parse/reasoning-with-marker-text"),
    ("d1-2b", "parse/content-with-marker-in-code-fence"),
    ("lfm2.5-24b-a2b", "parse/content-with-marker-in-code-fence"),
    ("youtu-parsing-omni", "parse/reasoning-with-marker-text"),
    (
        "youtu-parsing-omni",
        "parse/content-with-marker-in-code-fence",
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-basketball",
        "parse/reasoning-with-marker-text",
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-basketball",
        "parse/content-with-marker-in-code-fence",
    ),
    (
        "kanana-2-30b-a3b-thinking-2601",
        "parse/content-with-marker-in-code-fence",
    ),
    (
        "mellum2.1-12b-a2.5b-thinking",
        "parse/content-with-marker-in-code-fence",
    ),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-tennis",
        "parse/content-with-marker-in-code-fence",
    ),
    ("tmax-4b", "parse/content-with-marker-in-code-fence"),
    ("tmax-8b", "parse/content-with-marker-in-code-fence"),
    ("tmax-9b", "parse/content-with-marker-in-code-fence"),
    ("tmax-sft-8b", "parse/content-with-marker-in-code-fence"),
    (
        "trinity-large-thinking",
        "parse/content-with-marker-in-code-fence",
    ),
    ("ui-venus-2-9b", "parse/content-with-marker-in-code-fence"),
    (
        "nvidia-nemotronlabs-ai-for-media-sports-tennis",
        "parse/reasoning-with-marker-text",
    ),
    ("ultravox-v0-7-glm-4-6", "parse/reasoning-with-marker-text"),
];

const REASONING_PROBE: KnownDifference = KnownDifference {
    id: "parse/reasoning-with-marker-text",
    reason: "the reasoning holds a `</think>`; the parser ends the reasoning there, as every \
             marker parser does, and the reference keeps the marker as reasoning text \
             (bellwether #16)",
    calls: 0,
    finish: "stop",
};

const FENCE_PROBE: KnownDifference = KnownDifference {
    id: "parse/content-with-marker-in-code-fence",
    reason: "the content holds a complete `<tool_call>` block inside a code fence; the parser \
             reads the block, as every marker parser does, and the reference keeps it as \
             content (bellwether #16)",
    calls: 0,
    finish: "stop",
};

const KNOWN_TAGGED_DIFFERENCES: &[KnownDifference] = &[REASONING_PROBE, FENCE_PROBE];

const KNOWN_REASONING_PROBE: &[KnownDifference] = &[REASONING_PROBE];

const KNOWN_M3_DIFFERENCES: &[KnownDifference] = &[FENCE_PROBE];

struct LibraryDefect {
    library: &'static str,
    id: &'static str,
    reason: &'static str,
}

const LIBRARY_DEFECTS: &[LibraryDefect] = &[LibraryDefect {
    library: "deepseek-recipe",
    id: "deepseek-v4.1-flash/parse/tau2-o4-mini-2025-04-16-telecom-workflow-default-150-10",
    reason: "the library cuts a quoted parameter name at its first space and hands arguments that \
             are no longer JSON; the parser and the reference keep the whole name (bellwether \
             waivers/library_defects.toml, deepseek-recipe 0.2.0)",
}];

fn library_defect(library: &str, id: &str) -> Option<&'static LibraryDefect> {
    LIBRARY_DEFECTS
        .iter()
        .find(|defect| defect.library == library && defect.id == id)
}

fn after_slug(id: &str) -> &str {
    id.split_once('/').map_or(id, |(_, rest)| rest)
}

#[derive(Deserialize)]
struct Fixture {
    id: String,
    #[serde(default)]
    request: Request,
    reference: Reference,
    #[serde(default)]
    output_ids: Vec<u32>,
    output_pieces: Option<Vec<String>>,
    #[serde(default)]
    chunk_plans: BTreeMap<String, Option<Vec<usize>>>,
    #[serde(default)]
    witnesses: BTreeMap<String, Witness>,
}

#[derive(Default, Deserialize)]
struct Request {
    #[serde(default)]
    tools: Vec<Tool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    response_format: Option<ResponseFormat>,
}

impl Request {
    fn json_answer(&self) -> bool {
        self.response_format
            .as_ref()
            .is_some_and(|format| matches!(format.kind.as_str(), "json_object" | "json_schema"))
    }

    fn thinking_off(&self) -> bool {
        self.enable_thinking() == Some(false)
    }

    fn thinking_on(&self) -> bool {
        self.enable_thinking() == Some(true)
    }

    fn thinking_kwarg_off(&self) -> bool {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.thinking)
            == Some(false)
    }

    fn effort_asks_for_a_thought(&self) -> bool {
        matches!(
            self.chat_template_kwargs
                .as_ref()
                .and_then(|kwargs| kwargs.reasoning_effort.as_deref()),
            Some("low" | "high")
        )
    }

    fn enable_thinking(&self) -> Option<bool> {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.enable_thinking)
    }
}

#[derive(Deserialize)]
struct ChatTemplateKwargs {
    enable_thinking: Option<bool>,
    thinking: Option<bool>,
    reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct Reference {
    text: String,
    message: ReferenceMessage,
    finish_reason: String,
}

#[derive(Deserialize)]
struct ReferenceMessage {
    content: Option<String>,
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ReferenceCall>,
}

#[derive(Deserialize)]
struct ReferenceCall {
    id: Option<String>,
    function: ReferenceFunction,
}

#[derive(Deserialize)]
struct ReferenceFunction {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct Witness {
    message: Option<ReferenceMessage>,
    finish_reason: Option<String>,
    rejected: Option<String>,
}

impl Witness {
    fn said(&self) -> Option<Said> {
        let said = Said::of_message(self.message.as_ref()?, self.finish_reason.as_deref()?);
        Some(Said {
            reasoning: said.reasoning.filter(|reasoning| !reasoning.is_empty()),
            ..said
        })
    }
}

#[derive(Default)]
struct Witnessed {
    as_the_parser: usize,
    differently: usize,
    refused: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Said {
    content: Option<String>,
    reasoning: Option<String>,
    calls: Vec<(String, String)>,
    finish: String,
}

impl Said {
    fn of(events: &[Event]) -> Self {
        let choice = adapt::chat::message(0, events);
        Self {
            content: choice.message.content,
            reasoning: choice.message.reasoning_content,
            calls: choice
                .message
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|call| {
                    (
                        call.function.name,
                        call.function.arguments.unwrap_or_default(),
                    )
                })
                .collect(),
            finish: choice.finish_reason.unwrap_or_default(),
        }
    }

    fn of_reference(reference: &Reference) -> Self {
        Self::of_message(&reference.message, &reference.finish_reason)
    }

    fn of_message(message: &ReferenceMessage, finish_reason: &str) -> Self {
        Self {
            content: message.content.clone().filter(|c| !c.is_empty()),
            reasoning: message.reasoning_content.clone(),
            calls: message
                .tool_calls
                .iter()
                .map(|call| (call.function.name.clone(), call.function.arguments.clone()))
                .collect(),
            finish: finish_reason.to_string(),
        }
    }

    fn holds_a_quote_in_a_string(&self) -> bool {
        fn quoted(value: &serde_json::Value, nested: bool) -> bool {
            let unreadable =
                |text: &str, nested: bool| text.contains('"') || (nested && text.contains('\''));
            match value {
                serde_json::Value::String(text) => unreadable(text, nested),
                serde_json::Value::Array(items) => items.iter().any(|item| quoted(item, true)),
                serde_json::Value::Object(members) => members
                    .iter()
                    .any(|(key, member)| unreadable(key, true) || quoted(member, true)),
                _ => false,
            }
        }
        self.calls.iter().any(|(_, arguments)| {
            serde_json::from_str::<serde_json::Value>(arguments).is_ok_and(|value| {
                value
                    .as_object()
                    .is_some_and(|arguments| arguments.values().any(|v| quoted(v, false)))
            })
        })
    }

    fn same_values(&self, other: &Self) -> bool {
        let value = |text: &str| serde_json::from_str::<serde_json::Value>(text).ok();
        self.content == other.content
            && self.reasoning == other.reasoning
            && self.finish == other.finish
            && self.calls.len() == other.calls.len()
            && self.calls.iter().zip(&other.calls).all(
                |((name, args), (other_name, other_args))| {
                    name == other_name && value(args).is_some() && value(args) == value(other_args)
                },
            )
    }

    fn trimmed(&self) -> Self {
        let trim = |part: &Option<String>| {
            part.as_deref()
                .map(|text| text.trim_matches('\n'))
                .filter(|t| !t.is_empty())
                .map(str::to_string)
        };
        Self {
            content: trim(&self.content),
            reasoning: trim(&self.reasoning),
            calls: self.calls.clone(),
            finish: self.finish.clone(),
        }
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the skip notice and the per-case report are test diagnostic output"
)]
fn qwen3_parse_fixtures_match_the_reference() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let Cases { fixtures, ids } =
        read_fixtures(&root.join(SLUG).join("parse")).unwrap_or_else(|e| panic!("{e}"));
    let format = for_model(&model_of(SLUG)).expect("the registry knows the slug");
    assert!(
        !fixtures.is_empty(),
        "no parse fixtures under {}",
        root.display()
    );
    let Parity {
        report,
        summary,
        failures,
    } = parity(
        &fixtures,
        &ids,
        &|fixture| engine_for(&format, fixture),
        &|_| String::new(),
        Rules {
            known_differences: KNOWN_DIFFERENCES,
            allowed: &[],
            think_markers: Table::Qwen3.think_markers(),
            respells_arguments: false,
            quotes_values: false,
            holds_a_list_after_content: false,
            call_id: format.call_id_source(),
        },
    );
    let verbose = verbose();
    let mut file = ReportFile::create("bellwether_parse_fixtures-qwen3-8b.txt")
        .unwrap_or_else(|e| panic!("{e}"));
    file.write(&report);
    print!("{}", if verbose { &report } else { &summary });
    let path = file.finish(&failures).unwrap_or_else(|e| panic!("{e}"));
    println!("per-case report: {}", path.display());
    assert!(
        failures.is_empty(),
        "\n{}",
        message(&failures, verbose, &path)
    );
}

fn verbose() -> bool {
    std::env::var(VERBOSE_ENV).is_ok_and(|value| !value.is_empty() && value != "0")
}

struct ReportFile {
    path: PathBuf,
    file: BufWriter<fs::File>,
    error: Option<std::io::Error>,
}

impl ReportFile {
    fn create(name: &str) -> Result<Self, String> {
        let dir = std::env::var_os(REPORT_DIR_ENV)
            .map_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")), PathBuf::from);
        fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let path = dir.join(name);
        let file = fs::File::create(&path)
            .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        Ok(Self {
            path,
            file: BufWriter::new(file),
            error: None,
        })
    }

    fn write(&mut self, text: &str) {
        if let Err(e) = self.file.write_all(text.as_bytes()) {
            self.error.get_or_insert(e);
        }
    }

    fn finish(mut self, failures: &[String]) -> Result<PathBuf, String> {
        for failure in failures {
            self.write(failure);
            self.write("\n");
        }
        if let Err(e) = self.file.flush() {
            self.error.get_or_insert(e);
        }
        match self.error {
            Some(e) => Err(format!("cannot write {}: {e}", self.path.display())),
            None => Ok(self.path),
        }
    }
}

fn message(failures: &[String], verbose: bool, report: &std::path::Path) -> String {
    if verbose {
        failures.join("\n")
    } else {
        capped(failures, report)
    }
}

fn capped(failures: &[String], report: &std::path::Path) -> String {
    if failures.len() <= SHOWN {
        return failures.join("\n");
    }
    format!(
        "{}\n... and {} more, every one in {}",
        failures[..SHOWN].join("\n"),
        failures.len() - SHOWN,
        report.display()
    )
}

#[test]
#[expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the skip notices and the per-case reports are test diagnostic output"
)]
fn every_recorded_qwen_model_parses_like_its_reference() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let mut failures = Vec::new();
    let mut recorded = 0;
    let verbose = verbose();
    let mut file = ReportFile::create("bellwether_parse_fixtures-models.txt")
        .unwrap_or_else(|e| panic!("{e}"));
    in_order(
        MODELS,
        |&(slug, prompt)| replay_model(&root, slug, prompt),
        |replayed| match replayed {
            Replayed::Skipped(notice) => eprintln!("{notice}"),
            Replayed::Compared {
                report,
                summary,
                failures: of_model,
            } => {
                file.write(&report);
                print!("{}", if verbose { &report } else { &summary });
                failures.extend(of_model);
                recorded += 1;
            }
        },
    );
    if recorded == 0 {
        eprintln!(
            "skipping: none of the table's slugs is recorded under {}",
            root.display()
        );
    }
    let path = file.finish(&failures).unwrap_or_else(|e| panic!("{e}"));
    println!("per-case report: {}", path.display());
    assert!(
        failures.is_empty(),
        "\n{}",
        message(&failures, verbose, &path)
    );
}

enum Replayed {
    Skipped(String),
    Compared {
        report: String,
        summary: String,
        failures: Vec<String>,
    },
}

#[expect(
    clippy::panic,
    reason = "a set that cannot be read ends the test with its path"
)]
fn replay_model(root: &std::path::Path, slug: &str, prompt: GenerationPrompt) -> Replayed {
    let Some(Sets { dir, primary }) =
        sets_of(root, slug, "parse").unwrap_or_else(|e| panic!("{e}"))
    else {
        return Replayed::Skipped(format!(
            "skipping {slug}: bellwether has not recorded its parse sets yet"
        ));
    };
    let recorded = primary.as_deref().unwrap_or(slug);
    if let Some((_, reason)) = SKIPPED
        .iter()
        .find(|(skipped, _)| *skipped == slug || *skipped == recorded)
    {
        return Replayed::Skipped(format!("skipping {slug}: {reason}"));
    }
    let Cases { fixtures, ids } = read_fixtures(&dir).unwrap_or_else(|e| panic!("{e}"));
    let model = model_of(slug);
    let table = table_for(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
    let format = for_model(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
    if table == Table::DeepSeekV4_1 {
        for fixture in &fixtures {
            let pieces = fixture.output_pieces.iter().flatten();
            let pieces: Vec<&str> = pieces.map(String::as_str).collect();
            let (by_token, ..) = quoting(TAG_TOKENS, &pieces, |_| true);
            let same = pieces.is_empty() || by_token == *fixture.reference.text;
            let why = "quotes a tag, so its replay must read it by token";
            assert!(same, "{}: {why}: {by_token:?}", fixture.id);
        }
    }
    let known_differences = table.known_differences(recorded, prompt);
    let allowed = table.allowances(recorded, prompt);
    let Parity {
        report,
        summary,
        failures,
    } = parity(
        &fixtures,
        &ids,
        &|fixture| engine_for(&format, fixture),
        &|fixture| prompt.text(fixture, &format, table),
        Rules {
            known_differences: &known_differences,
            allowed: &allowed,
            think_markers: table.think_markers(),
            respells_arguments: table.respells_arguments(),
            quotes_values: table.quotes_values(),
            holds_a_list_after_content: table.holds_a_list_after_content(),
            call_id: format.call_id_source(),
        },
    );
    let heading = match &primary {
        Some(primary) => format!(
            "{slug} ({}, {prompt:?}), the sets of {primary}:",
            table.name()
        ),
        None => format!("{slug} ({}, {prompt:?}):", table.name()),
    };
    Replayed::Compared {
        report: format!("{heading}\n{report}"),
        summary: format!("{heading}\n{summary}"),
        failures,
    }
}

fn in_order<I: Sync, T: Send>(items: &[I], each: impl Fn(&I) -> T + Sync, then: impl FnMut(T)) {
    let threads = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(items.len())
        .max(1);
    in_order_on(threads, &AtomicBool::new(false), items, each, then);
}

fn in_order_on<I: Sync, T: Send>(
    threads: usize,
    stop: &AtomicBool,
    items: &[I],
    each: impl Fn(&I) -> T + Sync,
    mut then: impl FnMut(T),
) {
    let next = AtomicUsize::new(0);
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let tx = tx.clone();
            let (next, each) = (&next, &each);
            scope.spawn(move || {
                let _raised_on_panic = StopOnPanic(stop);
                while !stop.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    if tx.send((index, each(item))).is_err() {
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
                then(outcome);
                done += 1;
            }
        }
    });
}

struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

struct Parity {
    report: String,
    summary: String,
    failures: Vec<String>,
}

#[derive(Default)]
struct Shown {
    lines: String,
    differing: usize,
}

impl Shown {
    fn differs(&mut self, line: &str) {
        self.differing += 1;
        if self.differing <= SHOWN {
            self.lines.push_str(line);
        }
    }

    fn text(mut self) -> String {
        if self.differing > SHOWN {
            self.lines.push_str(&format!(
                "  ... and {} more differing cases, every one in the per-case report\n",
                self.differing - SHOWN
            ));
        }
        self.lines
    }
}

#[derive(Clone, Copy)]
struct Rules<'a> {
    known_differences: &'a [KnownDifference],
    allowed: &'a [Allowance],
    think_markers: (&'a str, &'a str),
    respells_arguments: bool,
    quotes_values: bool,
    holds_a_list_after_content: bool,
    call_id: CallId,
}

#[expect(
    clippy::panic,
    reason = "a fixture that cannot be replayed ends the test with its id"
)]
fn parity(
    fixtures: &[Fixture],
    every_id: &[String],
    new_parser: &dyn Fn(&Fixture) -> Engine,
    prompt_text: &dyn Fn(&Fixture) -> String,
    rules: Rules<'_>,
) -> Parity {
    let Rules {
        known_differences,
        allowed,
        think_markers,
        respells_arguments,
        quotes_values,
        holds_a_list_after_content,
        call_id,
    } = rules;
    let known = |id: &str| {
        known_differences
            .iter()
            .find(|known| known.id == after_slug(id))
    };
    let mut failures = Vec::new();
    let mut out = String::new();
    let mut shown = Shown::default();
    let (mut bitwise, mut separators_only, mut respelled, mut listed, mut allowed_count) =
        (0, 0, 0, 0, 0);
    let (mut unreadable, mut undeclared_after_content) = (0, 0);
    let (mut token_plans_run, mut without_pieces, mut content_off_whole) = (0, 0, 0);
    let mut by_library: BTreeMap<&str, Witnessed> = BTreeMap::new();
    for fixture in fixtures {
        let text = &*fixture.reference.text;
        let expected = Said::of_reference(&fixture.reference);
        let finish = engine_finish(&fixture.reference.finish_reason);
        let plans = chunkings(text, EVERY_SPLIT_UP_TO);
        let replay_text = |cuts: &[usize], plan: &str| {
            replay_after(
                &mut new_parser(fixture),
                &prompt_text(fixture),
                text,
                cuts,
                &finish,
                false,
            )
            .unwrap_or_else(|e| panic!("{}: {plan} replay: {e}", fixture.id))
        };
        let said = checked(
            fixture,
            "whole",
            &replay_text(&plans[0].1, "whole"),
            call_id,
            &mut failures,
        );
        let whole_content = said.content.clone().unwrap_or_default();
        let mut off_whole: Option<String> = None;
        let mut streamed = |plan: &str, events: &[Event], failures: &mut Vec<String>| {
            if checked(fixture, plan, events, call_id, failures) != said {
                failures.push(format!(
                    "{}: the {plan} replay disagrees with the whole one",
                    fixture.id
                ));
            }
            if off_whole.is_none() && delivered_content(events) != whole_content {
                off_whole = Some(plan.to_string());
            }
        };
        for (plan, cuts) in plans.iter().skip(1) {
            streamed(plan, &replay_text(cuts, plan), &mut failures);
        }
        let pieces = match fixture.output_pieces.as_deref() {
            None => {
                without_pieces += 1;
                None
            }
            Some(pieces) if pieces.len() != fixture.output_ids.len() => {
                failures.push(format!(
                    "{}: {} output_pieces for {} output_ids",
                    fixture.id,
                    pieces.len(),
                    fixture.output_ids.len()
                ));
                None
            }
            Some(pieces) if pieces.concat() != text => {
                failures.push(format!(
                    "{}: the output_pieces do not give back the text",
                    fixture.id
                ));
                None
            }
            Some(pieces) => Some(pieces),
        };
        if let Some(pieces) = pieces {
            for (name, sizes) in token_plans(fixture) {
                token_plans_run += 1;
                let plan = format!("token plan {name}");
                let events = replay_tokens(
                    &mut new_parser(fixture),
                    Input::Prompt {
                        token_ids: &[],
                        text: &prompt_text(fixture),
                    },
                    &fixture.output_ids,
                    pieces,
                    &sizes,
                    &finish,
                )
                .unwrap_or_else(|e| panic!("{}: {plan} replay: {e}", fixture.id));
                streamed(&plan, &events, &mut failures);
            }
        }
        if let Some(plan) = off_whole {
            content_off_whole += 1;
            failures.push(format!(
                "{}: the {plan} replay's content deltas differ from the whole answer's content",
                fixture.id
            ));
        }
        let verdict = if said == expected {
            bitwise += 1;
            "bitwise"
        } else if said.trimmed() == expected.trimmed() {
            separators_only += 1;
            "separators only (bellwether #17)"
        } else if respells_arguments && said.trimmed().same_values(&expected.trimmed()) {
            respelled += 1;
            "respelled arguments (the template re-serializes them)"
        } else if quotes_values && expected.holds_a_quote_in_a_string() {
            unreadable += 1;
            "unreadable: a quote inside a quoted value"
        } else if holds_a_list_after_content
            && said.calls.is_empty()
            && expected.content.is_some()
            && expected.calls.iter().any(|(name, _)| {
                !fixture
                    .request
                    .tools
                    .iter()
                    .any(|tool| tool.function.name == *name)
            })
        {
            undeclared_after_content += 1;
            "undeclared call after content (read as content)"
        } else if let Some(listed_case) = known(&fixture.id) {
            if said.calls.len() != listed_case.calls || said.finish != listed_case.finish {
                failures.push(format!(
                    "{}: listed in KNOWN_DIFFERENCES for {} call(s) and `{}`, but the parser says {} \
                     call(s) and `{}`",
                    fixture.id,
                    listed_case.calls,
                    listed_case.finish,
                    said.calls.len(),
                    said.finish
                ));
            }
            listed += 1;
            "listed (bellwether #16)"
        } else if let Some(allowance) =
            allowance_for(&said, &expected, text, allowed, think_markers)
        {
            allowed_count += 1;
            match allowance {
                Allowance::DeclaredTypeConflict => "allowed: declared-type conflict (corpus)",
                Allowance::ReasoningNotWritten => "allowed: reasoning not written (corpus)",
                Allowance::CallsNotWritten => "allowed: calls not written (corpus)",
                Allowance::ContentNotWritten => "allowed: content not written (corpus)",
                Allowance::NullNotWritten => "allowed: null not written (corpus)",
                Allowance::ContentTrimmed => "allowed: content trimmed (corpus)",
            }
        } else {
            failures.push(format!(
                "{}: differs from the reference\n    said:      {said:?}\n    reference: {expected:?}",
                fixture.id
            ));
            "DIFFERS"
        };
        if known(&fixture.id).is_some() && said.trimmed() == expected.trimmed() {
            failures.push(format!(
                "{}: listed in KNOWN_DIFFERENCES but matching the reference now; remove it",
                fixture.id
            ));
        }
        let line = format!("  {verdict:34} {}\n", fixture.id);
        if verdict == "DIFFERS" {
            shown.differs(&line);
        }
        out.push_str(&line);
        if let Some(listed_case) = known(&fixture.id) {
            out.push_str(&format!("  {:34} {}\n", "", listed_case.reason));
        }
        for (library, witness) in &fixture.witnesses {
            let tally = by_library.entry(library).or_default();
            match witness.said() {
                Some(read) if read == said => {
                    tally.as_the_parser += 1;
                    if known(&fixture.id).is_some() {
                        out.push_str(&format!(
                            "  {:34} {library} reads it as the parser does\n",
                            ""
                        ));
                    }
                    if library_defect(library, &fixture.id).is_some() {
                        failures.push(format!(
                            "{}: recorded as a wrong reading of {library} but read as the parser \
                             now; remove it from LIBRARY_DEFECTS and from bellwether's \
                             waivers/library_defects.toml",
                            fixture.id
                        ));
                    }
                }
                Some(read) => {
                    tally.differently += 1;
                    if let Some(defect) = library_defect(library, &fixture.id) {
                        out.push_str(&format!(
                            "  {:34} {library} reads it wrongly, as recorded: {}; it read: \
                             {read:?}\n",
                            "", defect.reason
                        ));
                        continue;
                    }
                    out.push_str(&format!(
                        "  {:34} {library} reads it differently: {read:?}\n",
                        ""
                    ));
                    if known(&fixture.id).is_none() {
                        failures.push(format!(
                            "{}: differs from the reading of {library}\n    said:    {said:?}\n    \
                             library: {read:?}",
                            fixture.id
                        ));
                    }
                }
                None => {
                    if let Some(reason) = &witness.rejected {
                        tally.refused += 1;
                        let reason: Vec<&str> = reason.split_whitespace().collect();
                        out.push_str(&format!(
                            "  {:34} {library} refused the request: {}\n",
                            "",
                            reason.join(" ")
                        ));
                    }
                }
            }
        }
    }
    for listed_case in known_differences {
        if !every_id.iter().any(|id| after_slug(id) == listed_case.id) {
            failures.push(format!(
                "{}: listed in KNOWN_DIFFERENCES but not among the fixtures; remove it",
                listed_case.id
            ));
        }
    }
    let sample = sample_note(sample_every());
    let unreadable = if quotes_values {
        format!(", {unreadable} unreadable (a quote inside a quoted value)")
    } else {
        String::new()
    };
    let undeclared = if holds_a_list_after_content {
        format!(
            ", {undeclared_after_content} undeclared calls after content (read as content, as the \
             family's reader does)"
        )
    } else {
        String::new()
    };
    let mut totals = format!(
        "{} cases{sample}: {bitwise} bitwise, {separators_only} separators only, {respelled} \
         respelled, {listed} listed, {allowed_count} allowed for the corpus{unreadable}{undeclared}; \
         {token_plans_run} token plans replayed, {without_pieces} cases without output_pieces, \
         {content_off_whole} cases whose streamed content differs from the whole answer's\n",
        fixtures.len()
    );
    for (library, witnessed) in &by_library {
        if witnessed.as_the_parser + witnessed.differently + witnessed.refused > 0 {
            totals.push_str(&format!(
                "{library} read {} cases as the parser did and {} differently, and refused {} \
                 requests\n",
                witnessed.as_the_parser, witnessed.differently, witnessed.refused
            ));
        }
    }
    out.push_str(&totals);
    Parity {
        report: out,
        summary: shown.text() + &totals,
        failures,
    }
}

fn allowance_for(
    said: &Said,
    expected: &Said,
    text: &str,
    allowed: &[Allowance],
    think_markers: (&str, &str),
) -> Option<Allowance> {
    let (said, expected) = (said.trimmed(), expected.trimmed());
    allowed.iter().copied().find(|allowance| match allowance {
        Allowance::ReasoningNotWritten => {
            said.reasoning.is_none()
                && expected.reasoning.is_some()
                && !text.contains(think_markers.0)
                && !text.contains(think_markers.1)
                && Said {
                    reasoning: None,
                    ..expected.clone()
                } == said
        }
        Allowance::CallsNotWritten => {
            said.calls.is_empty()
                && !expected.calls.is_empty()
                && !text.contains("<tool_call>")
                && Said {
                    calls: Vec::new(),
                    finish: "stop".to_string(),
                    ..expected.clone()
                } == said
        }
        Allowance::ContentNotWritten => {
            said.content.is_none()
                && expected.content.is_some()
                && text.trim_start().starts_with('[')
                && Said {
                    content: None,
                    ..expected.clone()
                } == said
        }
        Allowance::DeclaredTypeConflict => {
            said.content == expected.content
                && said.reasoning == expected.reasoning
                && said.finish == expected.finish
                && said.calls.len() == expected.calls.len()
                && said.calls.iter().zip(&expected.calls).all(
                    |((name, arguments), (expected_name, expected_arguments))| {
                        name == expected_name
                            && differs_at_most_in_declared_type(arguments, expected_arguments)
                    },
                )
        }
        Allowance::ContentTrimmed => {
            let trimmed = expected.content.as_deref().map(str::trim);
            let template_trimmed = expected
                .content
                .as_deref()
                .is_some_and(|content| !text.contains(content));
            said.content != expected.content
                && said.content.as_deref() == trimmed
                && template_trimmed
                && Said {
                    content: said.content.clone(),
                    ..expected.clone()
                } == said
        }
        Allowance::NullNotWritten => {
            let types_too = allowed.contains(&Allowance::DeclaredTypeConflict);
            said.content == expected.content
                && said.reasoning == expected.reasoning
                && said.finish == expected.finish
                && said.calls.len() == expected.calls.len()
                && said.calls.iter().zip(&expected.calls).all(
                    |((name, arguments), (expected_name, expected_arguments))| {
                        name == expected_name
                            && differs_at_most_in_null_members(
                                arguments,
                                expected_arguments,
                                text,
                                types_too,
                            )
                    },
                )
        }
    })
}

#[test]
fn a_content_the_template_trimmed_is_allowed_and_nothing_else_is() {
    let markers = ("<think>", "</think>");
    let allowed = [Allowance::ContentTrimmed];
    let expected = Said {
        content: Some("Done. ".to_string()),
        reasoning: None,
        calls: Vec::new(),
        finish: "stop".to_string(),
    };
    let trimmed = Said {
        content: Some("Done.".to_string()),
        ..expected.clone()
    };
    assert!(
        allowance_for(&trimmed, &expected, "Done.", &allowed, markers)
            == Some(Allowance::ContentTrimmed)
    );
    let lost = Said {
        content: Some("Done".to_string()),
        ..expected.clone()
    };
    assert!(allowance_for(&lost, &expected, "Done", &allowed, markers).is_none());
    let with_call = Said {
        calls: vec![("f".to_string(), "{}".to_string())],
        ..trimmed.clone()
    };
    assert!(allowance_for(&with_call, &expected, "Done.", &allowed, markers).is_none());
    assert!(allowance_for(&trimmed, &expected, "Done. ", &allowed, markers).is_none());
    assert!(allowance_for(&trimmed, &expected, "Done.", &[], markers).is_none());
}

fn differs_at_most_in_null_members(
    said: &str,
    expected: &str,
    text: &str,
    types_too: bool,
) -> bool {
    let (Ok(said), Ok(expected)) = (
        serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(said),
        serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(expected),
    ) else {
        return false;
    };
    if !said.keys().all(|key| expected.contains_key(key)) {
        return false;
    }
    for (key, reference) in &expected {
        match said.get(key) {
            Some(value) if value == reference => {}
            Some(serde_json::Value::String(spelled)) if types_too && !reference.is_string() => {
                if ![reference.to_string(), python_spelling(reference)].contains(spelled) {
                    return false;
                }
            }
            Some(_) => return false,
            None => {
                if !reference.is_null() || text.contains(&format!("<{key}>")) {
                    return false;
                }
            }
        }
    }
    true
}

fn differs_at_most_in_declared_type(said: &str, expected: &str) -> bool {
    let (Ok(said), Ok(expected)) = (
        serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(said),
        serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(expected),
    ) else {
        return false;
    };
    if said.len() != expected.len() || said.keys().ne(expected.keys()) {
        return false;
    }
    for (key, value) in &said {
        let reference = &expected[key];
        if value == reference {
            continue;
        }
        let spelled_the_same = match (value, reference) {
            (serde_json::Value::String(text), reference) if !reference.is_string() => {
                [reference.to_string(), python_spelling(reference)].contains(text)
            }
            _ => false,
        };
        if !spelled_the_same {
            return false;
        }
    }
    true
}

fn python_spelling(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Bool(true) => "True".to_string(),
        serde_json::Value::Bool(false) => "False".to_string(),
        serde_json::Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

fn engine_for(format: &Format, fixture: &Fixture) -> Engine {
    let engine = Engine::new(format.clone(), Declared::of(&fixture.request.tools));
    if fixture.request.json_answer() {
        engine.reads_json_answer()
    } else {
        engine
    }
}

fn engine_finish(reference: &str) -> EngineFinish {
    match reference {
        "length" => EngineFinish::Length,
        _ => EngineFinish::Stop,
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the skip notice and the summary are test diagnostic output"
)]
fn qwen3_token_plans_count_every_token_where_its_first_byte_lands() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let Cases { fixtures, .. } =
        read_fixtures(&root.join(SLUG).join("parse")).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        !fixtures.is_empty(),
        "no parse fixtures under {}",
        root.display()
    );
    let (mut plans_run, mut tokens_counted, mut reasoning_counted) = (0, 0, 0);
    for fixture in &fixtures {
        let pieces = fixture.output_pieces.as_deref().unwrap_or_else(|| {
            panic!(
                "{}: no output_pieces; these fixtures predate bellwether 95f079b",
                fixture.id
            )
        });
        let text = &*fixture.reference.text;
        assert_eq!(
            pieces.len(),
            fixture.output_ids.len(),
            "{}: one piece per id",
            fixture.id
        );
        assert_eq!(
            pieces.concat(),
            text,
            "{}: the pieces give back the text",
            fixture.id
        );
        let starts = token_starts(pieces);
        let expected_reasoning = reasoning_oracle(text, &starts);
        let finish = engine_finish(&fixture.reference.finish_reason);
        let by_text = Said::of(
            &replay(
                &mut Engine::new(Table::Qwen3.format(), Declared::default()),
                text,
                &[],
                &finish,
                false,
            )
            .unwrap_or_else(|e| panic!("{}: {e}", fixture.id)),
        );
        for (name, sizes) in token_plans(fixture) {
            let place = format!("{} plan {name}", fixture.id);
            let events = replay_tokens(
                &mut Engine::new(Table::Qwen3.format(), Declared::default()),
                prompt(),
                &fixture.output_ids,
                pieces,
                &sizes,
                &finish,
            )
            .unwrap_or_else(|e| panic!("{place}: {e}"));
            let conserved: String = events.iter().map(bytes_of).collect();
            assert_eq!(conserved, text, "{place}: bytes conserved");
            let mut at = 0;
            let mut total = 0;
            for event in &events {
                if matches!(
                    event,
                    Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. }
                ) {
                    continue;
                }
                let tokens = tokens_of(event)
                    .unwrap_or_else(|| panic!("{place}: uncounted {event:?}"))
                    as usize;
                let length = bytes_of(event).len();
                let expected = match event {
                    Event::Dropped {
                        why: DropReason::ControlToken,
                        ..
                    } if length == 0 => starts.iter().filter(|&&start| start >= text.len()).count(),
                    _ => starts
                        .iter()
                        .filter(|&&start| start >= at && start < at + length)
                        .count(),
                };
                assert_eq!(tokens, expected, "{place}: {event:?} at byte {at}");
                at += length;
                total += tokens;
            }
            assert_eq!(
                total,
                fixture.output_ids.len(),
                "{place}: every token counted once"
            );
            let Some(Event::Finish {
                reasoning_tokens, ..
            }) = events.last()
            else {
                panic!("{place}: Finish is last");
            };
            assert_eq!(
                *reasoning_tokens as usize, expected_reasoning,
                "{place}: the reasoning tokens"
            );
            assert_eq!(
                Said::of(&events),
                by_text,
                "{place}: says what the text replay says"
            );
            plans_run += 1;
            tokens_counted += total;
            reasoning_counted += expected_reasoning;
        }
    }
    println!(
        "{} cases{}, {plans_run} token plans, {tokens_counted} tokens counted, \
         {reasoning_counted} of them reasoning",
        fixtures.len(),
        sample_note(sample_every())
    );
}

fn token_plans(fixture: &Fixture) -> Vec<(String, Vec<usize>)> {
    let count = fixture.output_ids.len();
    fixture
        .chunk_plans
        .iter()
        .map(|(name, sizes)| {
            let sizes = match (name.as_str(), sizes) {
                (_, Some(sizes)) => sizes.clone(),
                ("per_token", None) => vec![1; count],
                (_, None) => vec![count],
            };
            (name.clone(), sizes)
        })
        .collect()
}

fn token_starts(pieces: &[String]) -> Vec<usize> {
    let mut at = 0;
    pieces
        .iter()
        .map(|piece| {
            let start = at;
            at += piece.len();
            start
        })
        .collect()
}

fn reasoning_oracle(text: &str, starts: &[usize]) -> usize {
    let Some(open) = text.find("<think>") else {
        return 0;
    };
    let from = open + "<think>".len();
    let to = text[from..]
        .find("</think>")
        .map_or(text.len(), |at| from + at);
    starts
        .iter()
        .filter(|&&start| start >= from && start < to)
        .count()
}

fn checked(
    fixture: &Fixture,
    plan: &str,
    events: &[Event],
    call_id: CallId,
    failures: &mut Vec<String>,
) -> Said {
    let conserved: String = events.iter().map(bytes_of).collect();
    if conserved != fixture.reference.text {
        failures.push(format!(
            "{}: bytes not conserved on the {plan} replay",
            fixture.id
        ));
    }
    let mut index = 0;
    let mut nonce = None;
    let mut given = HashSet::new();
    for event in events {
        if let Event::ToolCallStart { index: i, id, .. } = event {
            let as_the_source_gives = match call_id {
                CallId::Minted => counts_from_the_nonce(id, index, &mut nonce),
                // A header whose id repeats one the replay gave already takes a minted id, as the
                // table does (`CallId::Header`), so a response's ids stay distinct.
                CallId::Header => match recorded_id(&fixture.reference.message.tool_calls, index) {
                    Some(recorded) if !given.contains(recorded) => id == recorded,
                    Some(_) => counts_from_the_nonce(id, index, &mut nonce),
                    None => false,
                },
            };
            if *i != index || !as_the_source_gives {
                failures.push(format!(
                    "{}: call index {i} / id {id} on the {plan} replay",
                    fixture.id
                ));
            }
            given.insert(id.as_str());
            index += 1;
        }
    }
    Said::of(events)
}

fn counts_from_the_nonce(id: &str, index: u32, nonce: &mut Option<Option<u128>>) -> bool {
    let number = common::minted_id(id);
    let start = *nonce.get_or_insert(number.and_then(|n| n.checked_sub(u128::from(index))));
    number.is_some() && number == start.and_then(|s| s.checked_add(u128::from(index)))
}

fn recorded_id(calls: &[ReferenceCall], index: u32) -> Option<&str> {
    calls.get(usize::try_from(index).ok()?)?.id.as_deref()
}

fn delivered_content(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
            _ => None,
        })
        .collect()
}

fn replay_tokens(
    parser: &mut dyn Parser,
    prompt: Input<'_>,
    ids: &[u32],
    pieces: &[String],
    sizes: &[usize],
    finish: &EngineFinish,
) -> Result<Vec<Event<'static>>, ParseError> {
    // Each step's text and spans are built first: a step's events borrow its text for as long as
    // the buffer they are read into lives, here the whole output.
    let mut steps: Vec<(usize, usize, String, Vec<TokenSpan>)> = Vec::with_capacity(sizes.len());
    let mut first = 0;
    for &size in sizes {
        let last = (first + size).min(ids.len());
        let mut text = String::new();
        let mut spans = Vec::with_capacity(last - first);
        for (offset, piece) in pieces[first..last].iter().enumerate() {
            spans.push(TokenSpan {
                token_id: ids[first + offset],
                start: text.len(),
                end: text.len() + piece.len(),
                continued: false,
            });
            text.push_str(piece);
        }
        steps.push((first, last, text, spans));
        first = last;
    }
    let mut out = Events::new();
    parser.feed(prompt, &mut out)?;
    for (first, last, text, spans) in &steps {
        parser.feed(
            Input::Delta {
                token_ids: &ids[*first..*last],
                text,
                spans,
            },
            &mut out,
        )?;
    }
    parser.feed(
        Input::End {
            finish: finish.clone(),
        },
        &mut out,
    )?;
    Ok(out.into_owned().drain())
}

fn tokens_of(event: &Event) -> Option<u32> {
    match event {
        Event::Content(t) | Event::Reasoning(t) => t.tokens,
        Event::Dropped { text, .. } | Event::Malformed { text, .. } => text.tokens,
        Event::ToolCallStart { source, .. }
        | Event::ToolCallArguments { source, .. }
        | Event::ToolCallEnd { source, .. } => source.tokens,
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => None,
    }
}

fn sample_every() -> usize {
    sample_step(std::env::var(SAMPLE_ENV).ok().as_deref())
}

fn sample_step(value: Option<&str>) -> usize {
    let Some(value) = value.filter(|value| !value.is_empty()) else {
        return 1;
    };
    let every: usize = value.parse().unwrap_or(0);
    assert!(
        every > 0,
        "{SAMPLE_ENV}={value:?} is not a positive integer"
    );
    every
}

fn sample_note(every: usize) -> String {
    match every {
        1 => String::new(),
        every => {
            format!(
                " (1 in {every} cases of each recorded set, the hand-written sets whole, {SAMPLE_ENV})"
            )
        }
    }
}

fn step_for(file: &std::path::Path, every: usize) -> usize {
    if file
        .file_stem()
        .is_some_and(|stem| HAND_WRITTEN_SETS.iter().any(|set| stem == *set))
    {
        1
    } else {
        every
    }
}

fn kept(index: usize, every: usize) -> bool {
    index.is_multiple_of(every.max(1))
}

struct Cases {
    fixtures: Vec<Fixture>,
    ids: Vec<String>,
}

fn read_fixtures(dir: &std::path::Path) -> Result<Cases, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    let every = sample_every();
    let mut fixtures = Vec::new();
    let mut ids = Vec::new();
    for file in files {
        let step = step_for(&file, every);
        let reader = BufReader::new(
            fs::File::open(&file).map_err(|e| format!("cannot read {}: {e}", file.display()))?,
        );
        let mut index = 0;
        for (number, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("cannot read {}: {e}", file.display()))?;
            if line.trim().is_empty() {
                continue;
            }
            let fixture: Fixture = serde_json::from_str(&line)
                .map_err(|e| format!("{}:{}: {e}", file.display(), number + 1))?;
            ids.push(fixture.id.clone());
            if kept(index, step) {
                fixtures.push(fixture);
            }
            index += 1;
        }
    }
    Ok(Cases { fixtures, ids })
}

struct Scramble(u64);

impl Scramble {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
}

fn corruption_seed(id: &str, round: u64) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^ round.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn markers_of(format: &Format) -> Vec<String> {
    let mut markers: Vec<String> = format.terminal_texts().map(str::to_string).collect();
    if let Some(syntax) = format.call_syntax() {
        markers.extend(syntax.tag_texts().into_iter().map(str::to_string));
    }
    let mut pieces = markers.clone();
    for marker in &markers {
        let chars: Vec<char> = marker.chars().collect();
        if chars.len() >= 2 {
            pieces.push(chars[..chars.len() / 2].iter().collect());
            pieces.push(chars[..chars.len() - 1].iter().collect());
            pieces.push(chars[1..].iter().collect());
        }
    }
    pieces.extend(
        [
            "{", "}", "[", "]", "\"", "\\", ",", ":", "<", ">", "/", "\n", " ",
        ]
        .iter()
        .map(|piece| piece.to_string()),
    );
    pieces
}

fn corrupted(random: &mut Scramble, recorded: &str, pieces: &[String]) -> String {
    let mut text = recorded.to_string();
    for _ in 0..1 + random.below(3) {
        let before = std::mem::take(&mut text);
        text = (0..8)
            .map(|_| corrupted_once(random, &before, pieces))
            .find(|after| *after != before && after != recorded)
            .unwrap_or_else(|| inserted(random, &before, 0, pieces));
    }
    if text == recorded {
        text = inserted(random, &text, 0, pieces);
    }
    text
}

fn inserted(random: &mut Scramble, text: &str, at: usize, pieces: &[String]) -> String {
    format!(
        "{}{}{}",
        &text[..at],
        pieces[random.below(pieces.len())],
        &text[at..]
    )
}

fn corrupted_once(random: &mut Scramble, text: &str, pieces: &[String]) -> String {
    if text.is_empty() {
        return inserted(random, text, 0, pieces);
    }
    let bounds: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .chain(std::iter::once(text.len()))
        .collect();
    let (a, b) = (
        bounds[random.below(bounds.len())],
        bounds[random.below(bounds.len())],
    );
    let (from, to) = (a.min(b), a.max(b));
    match random.below(5) {
        0 => format!("{}{}", &text[..from], &text[to..]),
        1 => format!("{}{}{}", &text[..to], &text[from..to], &text[to..]),
        2 => inserted(random, text, from, pieces),
        3 => text[..to].to_string(),
        _ => {
            let swapped = ['<', '>', '"', '\n', ' ', 'x', '}', ']', 'é', '🌧'];
            format!(
                "{}{}{}",
                &text[..from],
                swapped[random.below(swapped.len())],
                &text[to..]
            )
        }
    }
}

fn seeded_cuts(random: &mut Scramble, text: &str) -> Vec<usize> {
    let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let mut cuts = Vec::new();
    let mut at = 0;
    while at < starts.len() {
        at += 1 + random.below(8);
        if at < starts.len() {
            cuts.push(starts[at]);
        }
    }
    cuts
}

fn conserved(text: &str, events: &[Event]) -> Result<(), String> {
    let carried: String = events.iter().map(bytes_of).collect();
    if carried != text {
        return Err(format!("the events carry {carried:?}"));
    }
    let finishes = events
        .iter()
        .filter(|event| matches!(event, Event::Finish { .. }))
        .count();
    if finishes != 1 || !matches!(events.last(), Some(Event::Finish { .. })) {
        return Err(format!(
            "{finishes} Finish events, where one must come last"
        ));
    }
    Ok(())
}

fn replay_plan(
    name: &str,
    new_engine: &dyn Fn() -> Engine,
    prompt_text: &str,
    text: &str,
    cuts: &[usize],
    finish: &EngineFinish,
) -> Result<Vec<Event<'static>>, String> {
    let replayed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        replay_after(&mut new_engine(), prompt_text, text, cuts, finish, false)
    }));
    match replayed {
        Ok(Ok(events)) => Ok(events),
        Ok(Err(e)) => Err(format!("{name}: {e}")),
        Err(payload) => Err(format!("{name}: PANIC: {}", panic_message(payload))),
    }
}

fn check_corrupted(
    new_engine: &dyn Fn() -> Engine,
    prompt_text: &str,
    text: &str,
    finish: &EngineFinish,
    random: &mut Scramble,
) -> Result<(), String> {
    let whole = replay_plan("whole", new_engine, prompt_text, text, &[], finish)?;
    conserved(text, &whole).map_err(|e| format!("whole: {e}"))?;
    let expected = Said::of(&whole);
    let mut plans = vec![
        ("seeded plan 1", seeded_cuts(random, text)),
        ("seeded plan 2", seeded_cuts(random, text)),
    ];
    if text.len() <= 512 {
        plans.push((
            "character by character",
            text.char_indices().map(|(at, _)| at).skip(1).collect(),
        ));
    }
    for (name, cuts) in plans {
        let events = replay_plan(name, new_engine, prompt_text, text, &cuts, finish)?;
        conserved(text, &events).map_err(|e| format!("{name}: {e}"))?;
        let said = Said::of(&events);
        if said != expected {
            return Err(format!(
                "{name} says something else:\n    whole: {expected:?}\n    cut:   {said:?}"
            ));
        }
    }
    Ok(())
}

fn window(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((at, _)) => format!(
            "{}... ({} bytes in all; the report file has it whole)",
            &text[..at],
            text.len()
        ),
        None => text.to_string(),
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "a panic without a message".to_string())
}

enum Corrupted {
    Skipped(String),
    Done {
        slug: &'static str,
        cases: usize,
        outputs: usize,
        failures: Vec<String>,
    },
}

#[expect(
    clippy::panic,
    reason = "a set that cannot be read ends the test with its path"
)]
fn corrupt_model(
    root: &std::path::Path,
    slug: &'static str,
    prompt: GenerationPrompt,
) -> Corrupted {
    let Some(Sets { dir, .. }) = sets_of(root, slug, "parse").unwrap_or_else(|e| panic!("{e}"))
    else {
        return Corrupted::Skipped(format!(
            "skipping {slug}: bellwether has not recorded its parse sets yet"
        ));
    };
    let Cases { fixtures, .. } = read_fixtures(&dir).unwrap_or_else(|e| panic!("{e}"));
    let model = model_of(slug);
    let table = table_for(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
    let format = for_model(&model).unwrap_or_else(|| panic!("{slug}: not in the registry"));
    let pieces = markers_of(&format);
    let mut failures = Vec::new();
    let mut outputs = 0;
    for fixture in &fixtures {
        let prompt_text = prompt.text(fixture, &format, table);
        let finish = engine_finish(&fixture.reference.finish_reason);
        for round in 0..3u64 {
            let mut random = Scramble::new(corruption_seed(&fixture.id, round));
            let text = corrupted(&mut random, &fixture.reference.text, &pieces);
            outputs += 1;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                check_corrupted(
                    &|| engine_for(&format, fixture),
                    &prompt_text,
                    &text,
                    &finish,
                    &mut random,
                )
            }));
            let failure = match outcome {
                Ok(Ok(())) => continue,
                Ok(Err(breach)) => breach,
                Err(payload) => format!("PANIC: {}", panic_message(payload)),
            };
            failures.push(format!(
                "{} round {round} ({}, prompt {prompt_text:?}, finish {finish:?}):\n  \
                 {failure}\n  corrupted output {text:?}",
                fixture.id,
                table.name()
            ));
        }
    }
    Corrupted::Done {
        slug,
        cases: fixtures.len(),
        outputs,
        failures,
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the skip notices and the per-model counts are test diagnostic output"
)]
fn corrupted_recorded_outputs_never_panic_and_keep_the_contract() {
    let Some(root) = std::env::var_os(FIXTURES_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping: {FIXTURES_ENV} is not set; \
             point it at the fixtures/ directory of a bellwether checkout"
        );
        return;
    };
    let (mut cases, mut outputs, mut recorded) = (0, 0, 0);
    let mut failures = Vec::new();
    let mut file = ReportFile::create("bellwether_parse_fixtures-corrupted.txt")
        .unwrap_or_else(|e| panic!("{e}"));
    in_order(
        MODELS,
        |&(slug, prompt)| corrupt_model(&root, slug, prompt),
        |outcome| match outcome {
            Corrupted::Skipped(notice) => eprintln!("{notice}"),
            Corrupted::Done {
                slug,
                cases: of_model,
                outputs: of_outputs,
                failures: of_model_failures,
            } => {
                let line = format!(
                    "{slug}: {of_outputs} corrupted outputs of {of_model} cases, {} breaches\n",
                    of_model_failures.len()
                );
                print!("{line}");
                file.write(&line);
                cases += of_model;
                outputs += of_outputs;
                recorded += 1;
                failures.extend(of_model_failures);
            }
        },
    );
    if recorded == 0 {
        eprintln!(
            "skipping: none of the table's slugs is recorded under {}",
            root.display()
        );
    }
    println!(
        "{outputs} corrupted outputs of {cases} recorded cases of {recorded} models replayed{}",
        sample_note(sample_every())
    );
    let path = file.finish(&failures).unwrap_or_else(|e| panic!("{e}"));
    println!("per-model report and every breach: {}", path.display());
    assert!(
        failures.is_empty(),
        "{} corrupted outputs broke the contract or panicked; the first {} (every one in {}):\n{}",
        failures.len(),
        failures.len().min(SHOWN),
        path.display(),
        failures
            .iter()
            .take(SHOWN)
            .map(|failure| window(failure, 2_048))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn a_template_that_opens_the_thought_only_when_asked_closes_it_otherwise() {
    let request = |kwargs: &str| -> Request {
        serde_json::from_str(&format!("{{\"chat_template_kwargs\": {kwargs}}}")).expect("a request")
    };
    let when_asked = GenerationPrompt::OpensTheThoughtWhenAsked;
    assert_eq!(
        when_asked.tail_for(&request("{\"enable_thinking\": true}"), Table::Qwen3Tagged),
        "<think>\n"
    );
    for unasked in ["{\"enable_thinking\": false}", "{}", "null"] {
        assert_eq!(
            when_asked.tail_for(&request(unasked), Table::Qwen3Tagged),
            "<think>\n\n</think>\n\n",
            "{unasked}"
        );
    }
    assert_eq!(
        GenerationPrompt::OpensTheThought.tail_for(&request("null"), Table::Qwen3Tagged),
        "<think>\n"
    );
    let listed: Vec<&str> = Table::Qwen3Tagged
        .known_differences("qwen3.8-2.4t-a95b", GenerationPrompt::AlwaysOpensTheThought)
        .iter()
        .map(|known| known.id)
        .collect();
    assert_eq!(listed, [REASONING_PROBE.id]);
    assert!(Table::Qwen3Tagged
        .known_differences("qwen3.5-2b", when_asked)
        .iter()
        .all(|known| known.id != REASONING_PROBE.id));
}

#[test]
fn the_prompt_fed_before_the_output_is_the_turn_opener_and_the_tail() {
    let request = |kwargs: &str| -> Request {
        serde_json::from_str(&format!("{{\"chat_template_kwargs\": {kwargs}}}")).expect("a request")
    };
    let (off, on) = (request("{\"enable_thinking\": false}"), request("null"));
    let opens = GenerationPrompt::OpensTheThought;
    let v4 = model_of("deepseek-v4-flash");
    let format = for_model(&v4).expect("in the registry");
    let table = table_for(&v4).expect("in the registry");
    let (chat, thinking) = (
        opens.text_for(&off, &format, table),
        opens.text_for(&on, &format, table),
    );
    assert_eq!(chat, "<｜Assistant｜><think>\n\n</think>\n\n");
    assert_eq!(thinking, "<｜Assistant｜><think>\n");
    let said = |prompt_text: &str, output: &str| {
        let events = replay_after(
            &mut Engine::new(format.clone(), Declared::default()),
            prompt_text,
            output,
            &[],
            &EngineFinish::Stop,
            false,
        )
        .expect("replays");
        let said = Said::of(&events);
        (said.content, said.reasoning, said.calls)
    };
    assert_eq!(
        said(&chat, "Hello!"),
        (Some("Hello!".to_string()), None, Vec::new())
    );
    let block = concat!(
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n",
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    );
    assert_eq!(
        said(&chat, &format!("Let me check.\n\n{block}")),
        (
            Some("Let me check.".to_string()),
            None,
            vec![(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        )
    );
    assert_eq!(
        said(&thinking, "</think>Hello!"),
        (Some("Hello!".to_string()), None, Vec::new())
    );
    assert_eq!(
        said(&thinking, "A thought.</think>Hi"),
        (
            Some("Hi".to_string()),
            Some("A thought.".to_string()),
            Vec::new()
        )
    );
    let tail = opens.tail_for(&off, table);
    assert_eq!(
        said(&tail, "Hello!"),
        (None, Some("Hello!".to_string()), Vec::new())
    );
    let v3_2 = model_of("deepseek-v3.2");
    let v3_2_format = for_model(&v3_2).expect("in the registry");
    assert_eq!(
        opens.text_for(
            &off,
            &v3_2_format,
            table_for(&v3_2).expect("in the registry")
        ),
        tail
    );
    let qwen3 = model_of("qwen3-8b");
    let qwen3_format = for_model(&qwen3).expect("in the registry");
    assert_eq!(
        GenerationPrompt::ModelWritesTheThought.text_for(
            &off,
            &qwen3_format,
            table_for(&qwen3).expect("in the registry")
        ),
        "<|im_start|>assistant<think>\n\n</think>\n\n"
    );
}

#[test]
fn the_corpus_replay_reads_a_thinking_off_turn_of_the_unopened_row_table_as_content() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("unopened-row-replay-{}", std::process::id()));
    let dir = root.join("deepseek-v4-flash").join("parse");
    fs::create_dir_all(&dir).expect("the set's directory");
    let block = concat!(
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n",
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    );
    let off = serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}});
    let on = serde_json::json!({});
    let call = serde_json::json!([
        {"function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
    ]);
    let cases = [
        (
            "content-thinking-off",
            &off,
            "Hello!".to_string(),
            serde_json::json!({"content": "Hello!"}),
            "stop",
        ),
        (
            "call-with-content",
            &off,
            format!("Let me check.\n\n{block}"),
            serde_json::json!({"content": "Let me check.", "tool_calls": call}),
            "tool_calls",
        ),
        (
            "content-thinking-on",
            &on,
            "</think>Hello!".to_string(),
            serde_json::json!({"content": "Hello!"}),
            "stop",
        ),
        (
            "reasoning-then-content",
            &on,
            "A thought.</think>Hi".to_string(),
            serde_json::json!({"content": "Hi", "reasoning_content": "A thought."}),
            "stop",
        ),
        (
            "reasoning-with-marker-text",
            &on,
            "A </think> in the text.</think>Hi".to_string(),
            serde_json::json!({"content": "Hi", "reasoning_content": "A </think> in the text."}),
            "stop",
        ),
    ];
    let lines: Vec<String> = cases
        .iter()
        .map(|(name, request, text, message, finish)| {
            serde_json::json!({
                "id": format!("deepseek-v4-flash/parse/{name}"),
                "request": request,
                "reference": {"text": text, "message": message, "finish_reason": finish},
            })
            .to_string()
        })
        .collect();
    fs::write(dir.join("common.jsonl"), lines.join("\n") + "\n").expect("the set");
    let replayed = replay_model(
        &root,
        "deepseek-v4-flash",
        GenerationPrompt::OpensTheThought,
    );
    fs::remove_dir_all(&root).expect("the tree removed");
    let (report, failures) = match replayed {
        Replayed::Compared {
            report, failures, ..
        } => (report, failures),
        Replayed::Skipped(why) => (why, vec!["the slug was skipped".to_string()]),
    };
    assert!(failures.is_empty(), "{failures:#?}\n{report}");
    let verdict = |name: &str| -> String {
        report
            .lines()
            .find(|line| line.ends_with(&format!("parse/{name}")))
            .map_or("not in the report", str::trim_start)
            .to_string()
    };
    for name in [
        "content-thinking-off",
        "call-with-content",
        "content-thinking-on",
        "reasoning-then-content",
    ] {
        assert!(
            verdict(name).starts_with("bitwise"),
            "{name}: {}\n{report}",
            verdict(name)
        );
    }
    assert!(
        verdict("reasoning-with-marker-text").starts_with("listed"),
        "{report}"
    );
}

#[test]
fn a_v3_2_rows_generation_prompt_closes_the_thought_unless_the_request_turns_thinking_on() {
    let request = |text: &str| -> Request { serde_json::from_str(text).expect("a request") };
    let rows: Vec<(&str, GenerationPrompt)> = MODELS
        .iter()
        .copied()
        .filter(|(slug, _)| table_for(&model_of(slug)) == Some(Table::DeepSeekV3_2))
        .collect();
    assert!(
        !rows.is_empty(),
        "no recorded slug reads with the V3.2 table"
    );
    let table = Table::DeepSeekV3_2;
    let (open, close) = table.think_markers();
    let (opened, closed) = (format!("{open}\n"), format!("{open}\n\n{close}\n\n"));
    for (slug, prompt) in rows {
        for unasked in [
            "{}",
            "{\"chat_template_kwargs\": null}",
            "{\"chat_template_kwargs\": {\"enable_thinking\": false}}",
        ] {
            assert_eq!(
                prompt.tail_for(&request(unasked), table),
                closed,
                "{slug} ({prompt:?}): the prompt's tail for the request {unasked}"
            );
        }
        assert_eq!(
            prompt.tail_for(
                &request("{\"chat_template_kwargs\": {\"enable_thinking\": true}}"),
                table
            ),
            opened,
            "{slug} ({prompt:?}): the prompt's tail for a request that turns thinking on"
        );
        assert!(
            table
                .known_differences(slug, prompt)
                .iter()
                .all(|known| known.id != REASONING_PROBE.id),
            "{slug} ({prompt:?}): the reasoning probe is among the listed differences"
        );
    }
}

#[test]
fn the_corpus_replay_reads_a_v3_2_set_recorded_in_chat_mode_without_the_reasoning_probe() {
    let rows: Vec<(&str, GenerationPrompt)> = MODELS
        .iter()
        .copied()
        .filter(|(slug, _)| table_for(&model_of(slug)) == Some(Table::DeepSeekV3_2))
        .collect();
    assert!(
        !rows.is_empty(),
        "no recorded slug reads with the V3.2 table"
    );
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("v3-2-chat-mode-replay-{}", std::process::id()));
    let block = concat!(
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n",
        "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜function_calls>"
    );
    let off = serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}});
    let unasked = serde_json::json!({});
    let call = serde_json::json!([
        {"function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
    ]);
    let cases = [
        (
            "content-thinking-off",
            &off,
            "Hello!".to_string(),
            serde_json::json!({"content": "Hello!"}),
            "stop",
        ),
        (
            "call-with-content",
            &off,
            format!("Let me check.\n\n{block}"),
            serde_json::json!({"content": "Let me check.", "tool_calls": call}),
            "tool_calls",
        ),
        (
            "content-unasked",
            &unasked,
            "Hello!".to_string(),
            serde_json::json!({"content": "Hello!"}),
            "stop",
        ),
    ];
    let replayed: Vec<(&str, GenerationPrompt, Replayed)> = rows
        .iter()
        .map(|&(slug, prompt)| {
            let dir = root.join(slug).join("parse");
            fs::create_dir_all(&dir).expect("the set's directory");
            let lines: Vec<String> = cases
                .iter()
                .map(|(name, request, text, message, finish)| {
                    serde_json::json!({
                        "id": format!("{slug}/parse/{name}"),
                        "request": request,
                        "reference": {"text": text, "message": message, "finish_reason": finish},
                    })
                    .to_string()
                })
                .collect();
            fs::write(dir.join("common.jsonl"), lines.join("\n") + "\n").expect("the set");
            (slug, prompt, replay_model(&root, slug, prompt))
        })
        .collect();
    fs::remove_dir_all(&root).expect("the tree removed");
    for (slug, prompt, replayed) in replayed {
        let (report, failures) = match replayed {
            Replayed::Compared {
                report, failures, ..
            } => (report, failures),
            Replayed::Skipped(why) => (why, vec!["the slug was skipped".to_string()]),
        };
        assert!(
            failures.is_empty(),
            "{slug} ({prompt:?}): {failures:#?}\n{report}"
        );
        for (name, ..) in &cases {
            let verdict = report
                .lines()
                .find(|line| line.ends_with(&format!("parse/{name}")))
                .map_or("not in the report", str::trim_start);
            assert!(
                verdict.starts_with("bitwise"),
                "{slug}/{name}: {verdict}\n{report}"
            );
        }
    }
}

#[test]
fn a_recorded_library_defect_is_reported_and_fails_once_the_library_reads_as_the_parser() {
    let defect = LIBRARY_DEFECTS
        .iter()
        .find(|defect| {
            defect.library == "deepseek-recipe" && defect.id.starts_with("deepseek-v4.1-flash/")
        })
        .expect(
            "no deepseek-recipe defect on deepseek-v4.1-flash is recorded; give this test a \
             synthetic entry",
        );
    let (slug, _) = defect
        .id
        .split_once('/')
        .expect("the recorded id carries its slug");
    assert!(
        MODELS.iter().any(|(recorded, _)| *recorded == slug),
        "{slug}: not among the recorded models"
    );
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("library-defect-replay-{}", std::process::id()));
    let dir = root.join(slug).join("parse");
    fs::create_dir_all(&dir).expect("the set's directory");
    let block = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n",
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let message = |arguments: &str| {
        serde_json::json!({
            "content": "Checking now.",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": arguments}}]
        })
    };
    let replay = |witness_arguments: &str| {
        let case = serde_json::json!({
            "id": defect.id,
            "request": {"chat_template_kwargs": {"enable_thinking": false}},
            "reference": {
                "text": format!("Checking now.\n\n{block}"),
                "message": message("{\"city\": \"Paris\"}"),
                "finish_reason": "tool_calls",
            },
            "witnesses": {
                defect.library: {
                    "message": message(witness_arguments),
                    "finish_reason": "tool_calls",
                }
            },
        });
        fs::write(dir.join("common.jsonl"), case.to_string() + "\n").expect("the set");
        match replay_model(&root, slug, GenerationPrompt::OpensTheThoughtWhenAsked) {
            Replayed::Compared {
                report, failures, ..
            } => (report, failures),
            Replayed::Skipped(why) => (why, vec!["the slug was skipped".to_string()]),
        }
    };
    let (report, failures) = replay("{\"cit\": \"Paris\"}");
    let (stale_report, stale_failures) = replay("{\"city\": \"Paris\"}");
    fs::remove_dir_all(&root).expect("the tree removed");
    assert!(
        failures.is_empty(),
        "the recorded wrong reading failed the run: {failures:#?}\n{report}"
    );
    let verdict = report
        .lines()
        .find(|line| line.ends_with(defect.id))
        .map_or("not in the report", str::trim_start);
    assert!(verdict.starts_with("bitwise"), "{verdict}\n{report}");
    let recorded = format!(
        "{} reads it wrongly, as recorded: {}; it read: ",
        defect.library, defect.reason
    );
    assert!(
        report.contains(&recorded) && report.contains("\\\"cit\\\""),
        "the recorded line with the library's reading is not in the report:\n{report}"
    );
    let stale = format!(
        "{}: recorded as a wrong reading of {} but read as the parser now",
        defect.id, defect.library
    );
    assert!(
        stale_failures.len() == 1 && stale_failures[0].starts_with(&stale),
        "{stale_failures:#?}\n{stale_report}"
    );
}

fn wait_until(ready: impl Fn() -> bool, never: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < deadline, "{never}");
        std::thread::yield_now();
    }
}

#[test]
fn stdout_shows_the_first_differing_cases_and_counts_the_rest() {
    let mut shown = Shown::default();
    for i in 0..SHOWN + 3 {
        shown.differs(&format!("  DIFFERS  m/parse/common-{i}\n"));
    }
    let text = shown.text();
    assert_eq!(text.lines().count(), SHOWN + 1, "{text}");
    assert!(
        text.starts_with("  DIFFERS  m/parse/common-0\n")
            && text
                .ends_with("  ... and 3 more differing cases, every one in the per-case report\n"),
        "{text}"
    );
    let mut few = Shown::default();
    few.differs("  DIFFERS  m/parse/common-0\n");
    assert_eq!(few.text(), "  DIFFERS  m/parse/common-0\n");
    let failures: Vec<String> = (0..SHOWN + 2)
        .map(|i| format!("m/parse/common-{i}: differs from the reference"))
        .collect();
    let report = std::path::Path::new("reports/parse.txt");
    let listed = capped(&failures, report);
    assert_eq!(listed.lines().count(), SHOWN + 1, "{listed}");
    assert!(
        listed.starts_with(&failures[0])
            && listed.ends_with("\n... and 2 more, every one in reports/parse.txt"),
        "{listed}"
    );
    assert_eq!(capped(&failures[..2], report), failures[..2].join("\n"));
    assert_eq!(message(&failures, true, report), failures.join("\n"));
    assert_eq!(message(&failures, false, report), listed);
}

#[test]
fn the_fan_out_hands_the_items_over_in_their_order_however_they_finish() {
    let item_1_done = AtomicBool::new(false);
    let items = [0, 1, 2, 3];
    let mut handed = Vec::new();
    in_order_on(
        2,
        &AtomicBool::new(false),
        &items,
        |&item| {
            if item == 0 {
                wait_until(
                    || item_1_done.load(Ordering::Relaxed),
                    "item 1 never finished",
                );
            }
            if item == 1 {
                item_1_done.store(true, Ordering::Relaxed);
            }
            item * 10
        },
        |outcome| handed.push(outcome),
    );
    assert_eq!(handed, [0, 10, 20, 30]);
}

#[test]
fn a_panic_in_the_fan_out_leaves_the_other_threads_their_item_in_flight_and_no_more() {
    let stop = AtomicBool::new(false);
    let started = AtomicUsize::new(0);
    let items: Vec<usize> = (0..8).collect();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        in_order_on(
            2,
            &stop,
            &items,
            |&item| {
                if item == 0 {
                    wait_until(
                        || started.load(Ordering::Relaxed) >= 1,
                        "the other thread never started an item",
                    );
                    panic!("item 0");
                }
                started.fetch_add(1, Ordering::Relaxed);
                wait_until(
                    || stop.load(Ordering::Relaxed),
                    "item 0's panic never raised the flag",
                );
                item
            },
            |_| {},
        );
    }));
    assert!(outcome.is_err(), "the panic reaches the caller");
    assert!(stop.load(Ordering::Relaxed), "the panic raised the flag");
    assert_eq!(
        started.load(Ordering::Relaxed),
        1,
        "the other thread finishes the item it had in flight and takes no more"
    );
}

#[test]
fn a_sample_keeps_every_nth_case_of_a_set_from_its_first() {
    let sampled = |cases: usize, every| (0..cases).filter(|&i| kept(i, every)).collect::<Vec<_>>();
    assert_eq!(sampled(10, 3), [0, 3, 6, 9]);
    assert_eq!(sampled(4, 1), [0, 1, 2, 3]);
    assert_eq!(sampled(4, 10), [0]);
    assert!(sampled(0, 2).is_empty());
}

#[test]
fn the_sample_step_is_one_when_the_variable_is_unset_or_empty() {
    assert_eq!(sample_step(None), 1);
    assert_eq!(sample_step(Some("")), 1);
    assert_eq!(sample_step(Some("10")), 10);
}

#[test]
fn a_summary_names_its_sample_and_a_whole_run_says_nothing() {
    assert_eq!(sample_note(1), "");
    assert_eq!(
        sample_note(2),
        " (1 in 2 cases of each recorded set, the hand-written sets whole, SYMPHONY_SAMPLE_EVERY)"
    );
}

#[test]
#[should_panic(expected = "is not a positive integer")]
fn a_sample_step_that_is_not_a_positive_integer_is_refused() {
    sample_step(Some("0"));
}

#[test]
fn the_common_set_is_replayed_whole_whatever_the_step() {
    let parse = std::path::Path::new("fixtures/qwen3-8b/parse");
    assert_eq!(step_for(&parse.join("common.jsonl"), 10), 1);
    assert_eq!(step_for(&parse.join("gsm8k-test-content.jsonl"), 10), 10);
}

#[test]
fn a_reference_is_unreadable_between_quotes_by_a_quote_at_any_depth_or_a_nested_apostrophe() {
    let said = |arguments: &str| Said {
        content: None,
        reasoning: None,
        calls: vec![("save_note".to_string(), arguments.to_string())],
        finish: "tool_calls".to_string(),
    };
    assert!(said(r#"{"body": "a \"quoted\" word"}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"tags": ["a", "the \"b\""]}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"meta": {"deep": {"word": "\""}}}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"tags": ["a", "O'Brien"]}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"meta": {"name": "O'Brien"}}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"meta": {"O'Brien": 1}}"#).holds_a_quote_in_a_string());
    assert!(said(r#"{"meta": {"deep": {"a\"b": 1}}}"#).holds_a_quote_in_a_string());
    assert!(!said(r#"{"city": "O'Brien's"}"#).holds_a_quote_in_a_string());
    assert!(!said(r#"{"command": "dir C:\\"}"#).holds_a_quote_in_a_string());
    assert!(!said(r#"{"tags": ["a", "b"], "days": 3}"#).holds_a_quote_in_a_string());
    assert!(!said("not json").holds_a_quote_in_a_string());
}

#[test]
fn a_replays_call_id_is_the_header_the_reference_recorded_or_counts_from_the_minted_nonce() {
    const HEADER: &str = "<|call|>functions.get_weather:0";
    let fixture = |recorded: &[Option<&str>]| -> Fixture {
        let calls: Vec<String> = recorded
            .iter()
            .map(|id| {
                let id = id.map_or(String::new(), |id| format!(r#""id": "{id}", "#));
                format!(r#"{{{id}"function": {{"name": "get_weather", "arguments": "{{}}"}}}}"#)
            })
            .collect();
        serde_json::from_str(&format!(
            r#"{{"id": "a-group/parse/call", "reference": {{"text": "{}", "message": {{"tool_calls":
            [{}]}}, "finish_reason": "tool_calls"}}}}"#,
            HEADER.repeat(recorded.len()),
            calls.join(", ")
        ))
        .expect("a fixture")
    };
    let replay = |ids: &[&str]| -> Vec<Event> {
        ids.iter()
            .zip(0u32..)
            .map(|(id, index)| Event::ToolCallStart {
                index,
                id: (*id).to_string(),
                name: "get_weather".to_string(),
                source: Text::new(HEADER, 0),
            })
            .collect()
    };
    let failures = |fixture: &Fixture, events: &[Event], call_id: CallId| {
        let mut failures = Vec::new();
        checked(fixture, "whole", events, call_id, &mut failures);
        failures
    };
    let recorded = fixture(&[Some("functions.get_weather:0")]);
    let unrecorded = fixture(&[None]);
    let header = replay(&["functions.get_weather:0"]);
    let other_header = replay(&["functions.get_weather:1"]);
    let minted = replay(&["call_000000000000000000000000"]);
    assert!(failures(&recorded, &header, CallId::Header).is_empty());
    assert_eq!(
        failures(&recorded, &minted, CallId::Header),
        ["a-group/parse/call: call index 0 / id call_000000000000000000000000 on the whole replay"]
    );
    assert_eq!(failures(&recorded, &other_header, CallId::Header).len(), 1);
    assert_eq!(failures(&unrecorded, &header, CallId::Header).len(), 1);
    let repeated = fixture(&[Some("functions.get_weather:0"); 2]);
    let minted_second = replay(&["functions.get_weather:0", "call_000000000000000000000001"]);
    let header_twice = replay(&["functions.get_weather:0", "functions.get_weather:0"]);
    assert!(failures(&repeated, &minted_second, CallId::Header).is_empty());
    assert_eq!(failures(&repeated, &header_twice, CallId::Header).len(), 1);
    assert!(failures(&recorded, &minted, CallId::Minted).is_empty());
    assert_eq!(failures(&recorded, &header, CallId::Minted).len(), 1);
}

#[test]
fn every_skipped_slug_is_in_the_table() {
    for (slug, _) in SKIPPED {
        assert!(
            MODELS.iter().any(|(listed, _)| listed == slug),
            "{slug} is skipped but not in MODELS"
        );
    }
}
