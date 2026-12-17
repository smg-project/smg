//! Record classic pair index outcomes for Grand Central to replay through its pair classes.
//! Each row covers one fleet on both wires in all three modes. Read the gateway's derived
//! `PdPairing` fields directly so the recorder never reinterprets registration labels.
//! Rows use no random draws. Two builds from fresh workers must agree.
//!
//! Set `CLASSIC_ROWS_COMMIT` to the recorded checkout's commit and `CLASSIC_ROWS_OUT` to the
//! output directory. Grand Central replays sheets in `crates/grand_central/tests/classic/sheets`.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib routers::common::pair_index::classic_pair_rows -- --ignored --nocapture
//! ```

use std::{fs, path::PathBuf, sync::Arc};

use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
use serde::Serialize;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    pd::pairing::{PdPairing, PdPairingMode},
    test_support::no_health_check,
};

use crate::routers::{
    common::pair_index::{PdPairIndex, PdWire},
    grpc::backend_client::BasicWorkerBuilder,
};

const BACKEND: &str = "disaggregation_transfer_backend";

/// The label a worker states its prepared-input contract under.
const PREPARED: &str = "sglang_prepared_key";

/// In these rows vLLM names its transport by KV connector and SGLang by the `BACKEND` label.
#[derive(Clone, Copy)]
struct Reported {
    runtime: RuntimeType,
    /// The operator's pairing protocol on the worker's spec.
    protocol: Option<&'static str>,
    connector: Option<&'static str>,
    /// The labels discovery read from the engine.
    labels: &'static [(&'static str, &'static str)],
}

impl Reported {
    const fn of(runtime: RuntimeType) -> Self {
        Self {
            runtime,
            protocol: None,
            connector: None,
            labels: &[],
        }
    }

    const fn protocol(mut self, protocol: &'static str) -> Self {
        self.protocol = Some(protocol);
        self
    }

    const fn connector(mut self, connector: &'static str) -> Self {
        self.connector = Some(connector);
        self
    }

    const fn labels(mut self, labels: &'static [(&'static str, &'static str)]) -> Self {
        self.labels = labels;
        self
    }
}

const fn first(connector: &'static str) -> Reported {
    Reported::of(RuntimeType::Vllm).connector(connector)
}

const fn first_silent() -> Reported {
    Reported::of(RuntimeType::Vllm)
}

const fn second(labels: &'static [(&'static str, &'static str)]) -> Reported {
    Reported::of(RuntimeType::Sglang).labels(labels)
}

const NIXL: &str = "NixlConnector";
const MOONCAKE: &str = "MooncakeConnector";
const MOONCAKE_STORE: &str = "MooncakeStoreConnector";

/// An undetected runtime is `None`. Omit `prepared` when absent to keep rows without a
/// prepared-input contract byte-compatible. `kv_layout` uses canonical labels in comparison
/// order. `key` groups workers in refusals.
#[derive(Clone, PartialEq, Eq, Serialize)]
struct Descriptor {
    runtime: Option<&'static str>,
    protocol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prepared: Option<String>,
    transport: Option<String>,
    version: Option<String>,
    kv_layout: Vec<(&'static str, String)>,
    key: String,
}

impl Descriptor {
    fn of(pairing: &PdPairing) -> Self {
        Self {
            runtime: pairing
                .runtime()
                .is_specified()
                .then(|| pairing.runtime().as_str()),
            protocol: pairing.explicit().map(str::to_owned),
            prepared: pairing.prepared().map(str::to_owned),
            transport: pairing.transport().map(str::to_owned),
            version: pairing.version().map(str::to_owned),
            kv_layout: pairing
                .kv_layout()
                .map(|(label, value)| (label, value.to_owned()))
                .collect(),
            key: pairing.key(),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Refusal {
    prefill: Vec<String>,
    decode: Vec<String>,
    mismatches: Vec<String>,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Outcome {
    /// Indexed by prefill then decode in row order. Each entry gives the first mismatch,
    /// or `None` if the pair is compatible.
    verdicts: Vec<Vec<Option<String>>>,
    /// Decode positions in the row for each prefill in row order. An omitted prefill gets
    /// an empty list.
    partners: Vec<Vec<usize>>,
    /// Follows `PdPairIndex::refusal` for the whole fleet.
    refusal: Option<Refusal>,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Modes {
    strict: Outcome,
    lenient: Outcome,
    off: Outcome,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Wires {
    grpc: Modes,
    http: Modes,
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    prefills: Vec<Descriptor>,
    decodes: Vec<Descriptor>,
    outcome: Wires,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

fn worker(place: usize, role: WorkerType, reported: Reported) -> Arc<dyn Worker> {
    let side = if role == WorkerType::Prefill {
        "p"
    } else {
        "d"
    };
    let mut spec = WorkerSpec::new(format!("grpc://{side}{place}:9000"));
    spec.runtime_type = reported.runtime;
    spec.pairing_protocol = reported.protocol.map(str::to_string);
    spec.kv_connector = reported.connector.map(str::to_string);
    spec.labels = reported
        .labels
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect();
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .model(ModelCard::new("m"))
            .worker_type(role)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    )
}

fn pool(role: WorkerType, reported: &[Reported]) -> Vec<Arc<dyn Worker>> {
    reported
        .iter()
        .enumerate()
        .map(|(place, reported)| worker(place, role, *reported))
        .collect()
}

fn descriptors(pool: &[Arc<dyn Worker>]) -> Vec<Descriptor> {
    pool.iter()
        .map(|worker| Descriptor::of(worker.pd_pairing()))
        .collect()
}

fn place(pool: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>) -> usize {
    pool.iter()
        .position(|candidate| Arc::ptr_eq(candidate, worker))
        .expect("the index lists the row's own workers")
}

/// Isolate the pair so a compatible partner elsewhere cannot mask its refusal.
fn verdict(
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    wire: PdWire,
    mode: PdPairingMode,
) -> Option<String> {
    let pair = PdPairIndex::build(
        Arc::from([Arc::clone(prefill)]),
        Arc::from([Arc::clone(decode)]),
        wire,
        mode,
    );
    let refusal = pair.refusal?;
    assert_eq!(refusal.mismatches.len(), 1, "one pair, one component");
    refusal.mismatches.into_iter().next()
}

fn outcome(
    prefills: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
    wire: PdWire,
    mode: PdPairingMode,
) -> Outcome {
    let verdicts = prefills
        .iter()
        .map(|prefill| {
            decodes
                .iter()
                .map(|decode| verdict(prefill, decode, wire, mode))
                .collect()
        })
        .collect();
    let index = PdPairIndex::build(
        Arc::from(prefills.to_vec()),
        Arc::from(decodes.to_vec()),
        wire,
        mode,
    );
    let mut partners = vec![Vec::new(); prefills.len()];
    for (listed, list) in index.prefill.iter().zip(&index.partners) {
        partners[place(prefills, listed)] =
            list.iter().map(|decode| place(decodes, decode)).collect();
    }
    let refusal = index.refusal.as_ref().map(|refusal| Refusal {
        prefill: refusal.prefill.clone(),
        decode: refusal.decode.clone(),
        mismatches: refusal.mismatches.clone(),
    });
    Outcome {
        verdicts,
        partners,
        refusal,
    }
}

fn build(prefills: &[Reported], decodes: &[Reported]) -> (Vec<Descriptor>, Vec<Descriptor>, Wires) {
    let prefill_pool = pool(WorkerType::Prefill, prefills);
    let decode_pool = pool(WorkerType::Decode, decodes);
    let on = |wire| {
        let under = |mode| outcome(&prefill_pool, &decode_pool, wire, mode);
        Modes {
            strict: under(PdPairingMode::Strict),
            lenient: under(PdPairingMode::Lenient),
            off: under(PdPairingMode::Off),
        }
    };
    (
        descriptors(&prefill_pool),
        descriptors(&decode_pool),
        Wires {
            grpc: on(PdWire::Grpc),
            http: on(PdWire::Http),
        },
    )
}

fn row(name: &'static str, prefills: &[Reported], decodes: &[Reported]) -> Row {
    let (prefill_descriptors, decode_descriptors, outcome) = build(prefills, decodes);
    assert!(
        build(prefills, decodes)
            == (
                prefill_descriptors.clone(),
                decode_descriptors.clone(),
                outcome.clone()
            ),
        "{name}: two builds of the row differ"
    );
    Row {
        name,
        prefills: prefill_descriptors,
        decodes: decode_descriptors,
        outcome,
    }
}

fn rows() -> Vec<Row> {
    let undetected = Reported::of(RuntimeType::Unspecified);
    vec![
        row(
            "pair-one-descriptor-lists-every-decode",
            &[first(NIXL), first(NIXL)],
            &[first(NIXL), first(NIXL)],
        ),
        row(
            "pair-two-transports-list-apart",
            &[first(NIXL), first(MOONCAKE)],
            &[first(NIXL), first(MOONCAKE), first(NIXL)],
        ),
        // A missing transport on either or both sides passes `Lenient` and fails `Strict` here.
        row(
            "pair-a-prefill-that-names-no-transport",
            &[first(NIXL), first(MOONCAKE), first_silent()],
            &[first(NIXL), first(MOONCAKE)],
        ),
        // Under `Lenient` the lists overlap without either containing the other.
        row(
            "pair-a-decode-that-names-no-transport-is-on-two-lists",
            &[first(NIXL), first(MOONCAKE)],
            &[first_silent(), first(NIXL), first(MOONCAKE)],
        ),
        row(
            "pair-nobody-names-a-transport",
            &[first_silent()],
            &[first_silent()],
        ),
        row(
            "pair-no-shared-transport-is-refused",
            &[first(NIXL)],
            &[first(MOONCAKE)],
        ),
        row(
            "pair-a-store-transport-pairs-with-its-own-kind-alone",
            &[first(MOONCAKE_STORE)],
            &[first(MOONCAKE), first(MOONCAKE_STORE)],
        ),
        row(
            "pair-two-runtimes-each-list-their-own",
            &[first(NIXL), second(&[(BACKEND, "nixl")])],
            &[first(NIXL), second(&[(BACKEND, "nixl")])],
        ),
        // Only HTTP with pairing `Off` can cross these known runtimes.
        row(
            "pair-two-runtimes-and-no-pair-on-one-runtime",
            &[first(NIXL)],
            &[second(&[(BACKEND, "nixl")])],
        ),
        row(
            "pair-an-undetected-runtime-on-one-side",
            &[first_silent()],
            &[undetected, first_silent()],
        ),
        row(
            "pair-an-undetected-runtime-on-both-sides",
            &[undetected],
            &[undetected],
        ),
        // If checked, two explicit protocols decide the pair after runtime, before transport.
        row(
            "pair-equal-protocols-settle-the-pair-over-the-transport",
            &[first(NIXL).protocol("blue")],
            &[
                first(MOONCAKE).protocol("blue"),
                first(NIXL).protocol("red"),
            ],
        ),
        // A one-sided protocol defers to derived facts in `Lenient` and fails in `Strict`.
        row(
            "pair-a-protocol-on-one-side-alone",
            &[first(NIXL).protocol("blue")],
            &[first(NIXL), first(MOONCAKE)],
        ),
        row(
            "pair-equal-protocols-do-not-cross-runtimes",
            &[first_silent().protocol("blue")],
            &[second(&[]).protocol("blue")],
        ),
        // `Strict` and `Lenient` reject conflicting layout values.
        row(
            "pair-one-layout-fact",
            &[second(&[(BACKEND, "nixl"), ("kv_cache_dtype", "auto")])],
            &[
                second(&[(BACKEND, "nixl"), ("kv_cache_dtype", "auto")]),
                second(&[(BACKEND, "nixl"), ("kv_cache_dtype", "fp8_e5m2")]),
                second(&[(BACKEND, "nixl")]),
            ],
        ),
        // Only `Strict` rejects a one-sided layout fact as unknown. Both sides may omit it.
        row(
            "pair-a-layout-fact-one-side-reports",
            &[second(&[
                (BACKEND, "nixl"),
                ("kv_cache_dtype", "auto"),
                ("attention_backend", "flash_attn"),
            ])],
            &[
                second(&[(BACKEND, "nixl"), ("kv_cache_dtype", "auto")]),
                second(&[
                    (BACKEND, "nixl"),
                    ("kv_cache_dtype", "auto"),
                    ("attention_backend", "flash_attn"),
                ]),
            ],
        ),
        row(
            "pair-two-layout-facts-differ-and-one-is-named",
            &[second(&[
                (BACKEND, "nixl"),
                ("kv_cache_dtype", "auto"),
                ("page_size", "16"),
                ("attention_backend", "flash_attn"),
                ("model_dtype", "bfloat16"),
            ])],
            &[
                second(&[
                    (BACKEND, "nixl"),
                    ("kv_cache_dtype", "fp8_e5m2"),
                    ("page_size", "16"),
                    ("attention_backend", "xformers"),
                    ("model_dtype", "bfloat16"),
                ]),
                second(&[
                    (BACKEND, "nixl"),
                    ("kv_cache_dtype", "auto"),
                    ("page_size", "64"),
                    ("attention_backend", "flash_attn"),
                    ("model_dtype", "float16"),
                ]),
            ],
        ),
        row(
            "pair-a-version-counts-strictly-where-both-report-one",
            &[second(&[(BACKEND, "nixl"), ("version", "1")])],
            &[
                second(&[(BACKEND, "nixl"), ("version", "1")]),
                second(&[(BACKEND, "nixl"), ("version", "0")]),
                second(&[(BACKEND, "nixl")]),
            ],
        ),
        row(
            "pair-two-versions-of-prefill-list-the-same-decodes",
            &[
                second(&[(BACKEND, "nixl"), ("version", "1")]),
                second(&[(BACKEND, "nixl"), ("version", "2")]),
            ],
            &[second(&[(BACKEND, "nixl")])],
        ),
        row(
            "pair-a-refusal-names-each-component-once",
            &[first(NIXL), second(&[(BACKEND, "nixl")])],
            &[first(MOONCAKE), Reported::of(RuntimeType::TokenSpeed)],
        ),
        row("pair-prefills-and-no-decode", &[first(NIXL)], &[]),
        row("pair-decodes-and-no-prefill", &[], &[first(NIXL)]),
        // The index omits unpaired prefills without leaving gaps.
        row(
            "pair-the-lists-keep-the-pools-order",
            &[
                first(MOONCAKE),
                first(MOONCAKE_STORE),
                first(NIXL),
                first_silent(),
                first(MOONCAKE),
            ],
            &[
                first(NIXL),
                first(MOONCAKE),
                first_silent(),
                first(NIXL),
                first(MOONCAKE),
            ],
        ),
        // In every mode a stated contract excludes both a different contract and no contract.
        row(
            "pair-a-prepared-contract-pairs-with-its-own-alone",
            &[
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
                second(&[(BACKEND, "nixl")]),
            ],
            &[
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "two")]),
                second(&[(BACKEND, "nixl")]),
            ],
        ),
        row(
            "pair-a-blank-prepared-contract-states-none",
            &[second(&[(BACKEND, "nixl"), (PREPARED, "  ")])],
            &[
                second(&[(BACKEND, "nixl")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
            ],
        ),
        row(
            "pair-two-prepared-contracts-are-refused-in-every-mode",
            &[second(&[(BACKEND, "nixl"), (PREPARED, "one")])],
            &[second(&[(BACKEND, "nixl"), (PREPARED, "two")])],
        ),
        row(
            "pair-equal-prepared-contracts-leave-the-mode-its-checks",
            &[first(NIXL).labels(&[(PREPARED, "one")])],
            &[
                first(MOONCAKE).labels(&[(PREPARED, "one")]),
                first(NIXL).labels(&[(PREPARED, "one")]),
            ],
        ),
        row(
            "pair-a-prepared-contract-is-judged-before-the-protocol",
            &[first(NIXL).protocol("blue").labels(&[(PREPARED, "one")])],
            &[
                first(NIXL).protocol("blue").labels(&[(PREPARED, "two")]),
                first(MOONCAKE)
                    .protocol("blue")
                    .labels(&[(PREPARED, "one")]),
                first(NIXL).protocol("red").labels(&[(PREPARED, "one")]),
            ],
        ),
        row(
            "pair-the-wire-is-judged-before-a-prepared-contract",
            &[first(NIXL).labels(&[(PREPARED, "one")])],
            &[
                second(&[(BACKEND, "nixl"), (PREPARED, "two")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
            ],
        ),
        // Keys show at most 12 bytes of the contract, ending at a character boundary.
        // The first decode prints like the prefill but cannot pair with it. A cut after
        // byte 12 would split a two-byte character in the last decode.
        row(
            "pair-a-key-names-a-prepared-contract-by-twelve-bytes",
            &[second(&[(BACKEND, "nixl"), (PREPARED, "abcdefghijkl-one")])],
            &[
                second(&[(BACKEND, "nixl"), (PREPARED, "abcdefghijkl-two")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "abcdefghijkl-one")]),
                second(&[
                    (BACKEND, "nixl"),
                    (PREPARED, "a\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}"),
                ]),
            ],
        ),
        row(
            "pair-prepared-contracts-list-apart",
            &[
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
                second(&[(BACKEND, "nixl")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "two")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
            ],
            &[
                second(&[(BACKEND, "nixl")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "two")]),
                second(&[(BACKEND, "nixl"), (PREPARED, "one")]),
                second(&[(BACKEND, "nixl")]),
            ],
        ),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_pair_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let sheet = Sheet {
        recorded_from: commit,
        policy: "pair-index",
        rows: rows(),
    };
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("pair_index.json");
    let text = serde_json::to_string_pretty(&sheet).expect("the sheet serializes");
    fs::write(&path, text + "\n").expect("the sheet is written");
    println!("{} rows -> {}", sheet.rows.len(), path.display());
}
