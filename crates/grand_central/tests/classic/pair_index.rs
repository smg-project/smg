use serde::Deserialize;
use serde_json::Value;
use smg_grand_central::{
    document::Pairing,
    engine::{WireModes, WorkerId},
    store::pairing::{key, wire_mismatch, Member, PairClasses, PairingDescriptor, LAYOUT_FACTS},
};

pub const POLICY: &str = "pair-index";

#[derive(Debug, Deserialize)]
struct Worker {
    runtime: Option<String>,
    protocol: Option<String>,
    #[serde(default)]
    prepared: Option<String>,
    transport: Option<String>,
    version: Option<String>,
    kv_layout: Vec<(String, String)>,
    key: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Refusal {
    prefill: Vec<String>,
    decode: Vec<String>,
    mismatches: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Outcome {
    /// Per prefill, per decode: the component the pair is refused on.
    verdicts: Vec<Vec<Option<String>>>,
    partners: Vec<Vec<u32>>,
    refusal: Option<Refusal>,
}

#[derive(Debug)]
struct Replayed {
    verdicts: Vec<Vec<Option<String>>>,
    partners: Vec<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct Modes {
    strict: Outcome,
    lenient: Outcome,
    off: Outcome,
}

#[derive(Debug, Deserialize)]
struct Wires {
    grpc: Modes,
    http: Modes,
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    prefills: Vec<Worker>,
    decodes: Vec<Worker>,
    outcome: Wires,
}

#[derive(Debug, Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

fn descriptors(pool: &[Worker]) -> Option<Vec<PairingDescriptor>> {
    pool.iter()
        .map(|worker| {
            let mut kv_layout: [Option<String>; 4] = Default::default();
            for (name, value) in &worker.kv_layout {
                let at = LAYOUT_FACTS.iter().position(|&(_, fact)| fact == name)?;
                kv_layout[at] = Some(value.clone());
            }
            let mut descriptor = PairingDescriptor::default();
            descriptor.protocol.clone_from(&worker.protocol);
            descriptor.prepared_input.clone_from(&worker.prepared);
            descriptor.transport.clone_from(&worker.transport);
            descriptor.version.clone_from(&worker.version);
            descriptor.kv_layout = kv_layout;
            Some(descriptor)
        })
        .collect()
}

fn members<'a>(
    pool: &'a [Worker],
    descriptors: &'a [PairingDescriptor],
    wires: WireModes,
    first: u64,
) -> Vec<Member<'a>> {
    pool.iter()
        .zip(descriptors)
        .zip(first..)
        .map(|((worker, descriptor), id)| {
            let runtime = worker.runtime.as_deref().unwrap_or("");
            Member::new(WorkerId(id), wires, runtime, Some(descriptor))
        })
        .collect()
}

fn outcome(prefills: &[Member<'_>], decodes: &[Member<'_>], mode: Pairing) -> Replayed {
    let classes = PairClasses::derive(prefills, decodes, mode);
    let verdict = |prefill, decode| wire_mismatch(prefill, decode, mode).map(|m| m.to_string());
    Replayed {
        verdicts: prefills
            .iter()
            .map(|prefill| {
                decodes
                    .iter()
                    .map(|decode| verdict(prefill, decode))
                    .collect()
            })
            .collect(),
        partners: classes
            .prefills()
            .iter()
            .map(|&(_, class)| classes.list(class).to_vec())
            .collect(),
    }
}

fn stated(row: &Row, recorded: &Outcome) -> Option<Refusal> {
    let verdicts = recorded.verdicts.iter().flatten().cloned();
    let words: Vec<String> = verdicts.collect::<Option<_>>()?;
    if row.prefills.is_empty() || row.decodes.is_empty() {
        return None;
    }
    let distinct = |mut list: Vec<String>| {
        list.sort_unstable();
        list.dedup();
        list
    };
    let keys = |pool: &[Worker]| distinct(pool.iter().map(|worker| worker.key.clone()).collect());
    Some(Refusal {
        prefill: keys(&row.prefills),
        decode: keys(&row.decodes),
        mismatches: distinct(words),
    })
}

fn replay(row: &Row) -> Vec<String> {
    let (Some(of_prefills), Some(of_decodes)) =
        (descriptors(&row.prefills), descriptors(&row.decodes))
    else {
        return vec!["a layout fact this crate does not compare".to_string()];
    };
    let mut found = Vec::new();
    let wires = [
        ("grpc", WireModes::GRPC, &row.outcome.grpc),
        ("http", WireModes::HTTP, &row.outcome.http),
    ];
    for (wire, on, recorded) in wires {
        let prefills = members(&row.prefills, &of_prefills, on, 1);
        let decodes = members(&row.decodes, &of_decodes, on, 1 + row.prefills.len() as u64);
        let workers = row.prefills.iter().chain(&row.decodes);
        for (worker, member) in workers.zip(prefills.iter().chain(&decodes)) {
            let here = key(member);
            if here != worker.key {
                found.push(format!("{wire}: key {}, replayed {here}", worker.key));
            }
        }
        let modes = [
            ("strict", Pairing::Strict, &recorded.strict),
            ("lenient", Pairing::Lenient, &recorded.lenient),
            ("off", Pairing::Off, &recorded.off),
        ];
        for (name, mode, recorded) in modes {
            let here = outcome(&prefills, &decodes, mode);
            let replayed = here.verdicts == recorded.verdicts;
            if !replayed || here.partners != recorded.partners {
                found.push(format!(
                    "{wire}/{name}: recorded {recorded:?}, replayed {here:?}"
                ));
            }
            if !replayed {
                continue;
            }
            let own = stated(row, recorded);
            if recorded.refusal != own {
                found.push(format!(
                    "{wire}/{name}: the refusal recorded is {:?}, the row's keys and verdicts state {own:?}",
                    recorded.refusal
                ));
            }
        }
    }
    found
}

pub fn replay_rows(text: &str, source: &str) -> (usize, Vec<String>) {
    let sheet: Sheet = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!("{source} is not a sheet of {POLICY} rows: {err}")],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .flat_map(|row| {
            let name = &row.name;
            replay(row)
                .into_iter()
                .map(move |why| format!("{source}: {name}: {why}"))
        })
        .collect();
    (sheet.rows.len(), defects)
}

#[derive(Default)]
struct Renaming {
    names: Vec<(String, String, String)>,
}

impl Renaming {
    fn same_but_names(&mut self, held: &Value, copied: &Value, kind: Option<&str>) -> bool {
        match (held, copied) {
            (Value::String(held), Value::String(copied)) => match kind {
                Some(kind) => {
                    self.names
                        .push((kind.to_string(), held.clone(), copied.clone()));
                    true
                }
                None => held == copied,
            },
            (Value::Array(held), Value::Array(copied)) => {
                held.len() == copied.len()
                    && held
                        .iter()
                        .zip(copied)
                        .all(|(held, copied)| self.same_but_names(held, copied, kind))
            }
            (Value::Object(held), Value::Object(copied)) => {
                held.len() == copied.len()
                    && held.iter().all(|(key, held)| {
                        copied.get(key).is_some_and(|copied| match key.as_str() {
                            "kv_layout" => self.same_layout(held, copied),
                            "runtime" | "protocol" | "transport" | "version" | "key" => {
                                self.same_but_names(held, copied, Some(key))
                            }
                            "prefill" | "decode" => self.same_but_names(held, copied, Some("key")),
                            _ => self.same_but_names(held, copied, None),
                        })
                    })
            }
            _ => held == copied,
        }
    }

    fn same_layout(&mut self, held: &Value, copied: &Value) -> bool {
        let (Some(held), Some(copied)) = (held.as_array(), copied.as_array()) else {
            return false;
        };
        held.len() == copied.len()
            && held.iter().zip(copied).all(|(held, copied)| {
                let facts = (
                    held.as_array().map(Vec::as_slice),
                    copied.as_array().map(Vec::as_slice),
                );
                match facts {
                    (Some([Value::String(fact), held]), Some([Value::String(same), copied]))
                        if fact == same =>
                    {
                        self.same_but_names(held, copied, Some(&format!("layout {fact}")))
                    }
                    _ => false,
                }
            })
    }

    fn one_to_one_in_order(&self) -> bool {
        self.names.iter().all(|(kind, held, copied)| {
            self.names.iter().filter(|(other, ..)| other == kind).all(
                |(_, other_held, other_copied)| held.cmp(other_held) == copied.cmp(other_copied),
            )
        })
    }
}

/// What separates the rows copied into this module from the sheet they were
/// copied from: a copied row the sheet does not hold, or one that is not
/// the sheet's row of its name under one renaming of its names. Nothing in
/// a pair row is drawn, so nothing else may differ.
pub fn copied_row_defects(inline: &str, sheet: &str, source: &str) -> Vec<String> {
    let rows = |text: &str, source: &str| {
        let rows = serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|mut sheet| sheet.get_mut("rows").map(Value::take));
        match rows {
            Some(Value::Array(rows)) => Ok(rows),
            _ => Err(format!("{source} is not a sheet of rows")),
        }
    };
    let (copied, held) = match (rows(inline, "the inline rows"), rows(sheet, source)) {
        (Ok(copied), Ok(held)) => (copied, held),
        (Err(why), _) | (_, Err(why)) => return vec![why],
    };
    copied
        .iter()
        .filter_map(|row| {
            let name = row.get("name").and_then(Value::as_str).unwrap_or("?");
            let Some(sheet_row) = held.iter().find(|held| held.get("name") == row.get("name"))
            else {
                return Some(format!("{source}: the inline row {name} is on no sheet"));
            };
            let mut names = Renaming::default();
            let same = names.same_but_names(sheet_row, row, None) && names.one_to_one_in_order();
            (!same).then(|| {
                format!("{source}: the inline row {name} is not the sheet's row under one renaming")
            })
        })
        .collect()
}

/// Rows copied from the recorded sheet, one or more of each form, with
/// every runtime, transport and layout value replaced by a token. The rule
/// compares names for equality and reads none, and the tokens keep the
/// names' order, so a row's verdicts, lists and sorted keys are the sheet's
/// ([`copied_row_defects`] holds each copied row to that). A prepared-input
/// contract stands as the sheet writes it: it names no runtime.
pub const INLINE: &str = r#"{
  "recorded_from": "7b5a2d3dfde8ac24adc01c9a3ad84e39c487f49f",
  "policy": "pair-index",
  "rows": [
    {
      "name": "pair-two-transports-list-apart",
      "prefills": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-a", "version": null, "kv_layout": [], "key": "zeta/tx-a/?"}
      ],
      "decodes": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-a", "version": null, "kv_layout": [], "key": "zeta/tx-a/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null, "transport", null], ["transport", null, "transport"]], "partners": [[0, 2], [1]], "refusal": null},
          "lenient": {"verdicts": [[null, "transport", null], ["transport", null, "transport"]], "partners": [[0, 2], [1]], "refusal": null},
          "off": {"verdicts": [[null, null, null], [null, null, null]], "partners": [[0, 1, 2], [0, 1, 2]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null, "transport", null], ["transport", null, "transport"]], "partners": [[0, 2], [1]], "refusal": null},
          "lenient": {"verdicts": [[null, "transport", null], ["transport", null, "transport"]], "partners": [[0, 2], [1]], "refusal": null},
          "off": {"verdicts": [[null, null, null], [null, null, null]], "partners": [[0, 1, 2], [0, 1, 2]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-a-decode-that-names-no-transport-is-on-two-lists",
      "prefills": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-a", "version": null, "kv_layout": [], "key": "zeta/tx-a/?"}
      ],
      "decodes": [
        {"runtime": "zeta", "protocol": null, "transport": null, "version": null, "kv_layout": [], "key": "zeta/?/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "zeta", "protocol": null, "transport": "tx-a", "version": null, "kv_layout": [], "key": "zeta/tx-a/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [["unknown transport", null, "transport"], ["unknown transport", "transport", null]], "partners": [[1], [2]], "refusal": null},
          "lenient": {"verdicts": [[null, null, "transport"], [null, "transport", null]], "partners": [[0, 1], [0, 2]], "refusal": null},
          "off": {"verdicts": [[null, null, null], [null, null, null]], "partners": [[0, 1, 2], [0, 1, 2]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [["unknown transport", null, "transport"], ["unknown transport", "transport", null]], "partners": [[1], [2]], "refusal": null},
          "lenient": {"verdicts": [[null, null, "transport"], [null, "transport", null]], "partners": [[0, 1], [0, 2]], "refusal": null},
          "off": {"verdicts": [[null, null, null], [null, null, null]], "partners": [[0, 1, 2], [0, 1, 2]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-no-shared-transport-is-refused",
      "prefills": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"}
      ],
      "decodes": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-a", "version": null, "kv_layout": [], "key": "zeta/tx-a/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [["transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/tx-b/?"], "decode": ["zeta/tx-a/?"], "mismatches": ["transport"]}},
          "lenient": {"verdicts": [["transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/tx-b/?"], "decode": ["zeta/tx-a/?"], "mismatches": ["transport"]}},
          "off": {"verdicts": [[null]], "partners": [[0]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [["transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/tx-b/?"], "decode": ["zeta/tx-a/?"], "mismatches": ["transport"]}},
          "lenient": {"verdicts": [["transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/tx-b/?"], "decode": ["zeta/tx-a/?"], "mismatches": ["transport"]}},
          "off": {"verdicts": [[null]], "partners": [[0]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-two-runtimes-each-list-their-own",
      "prefills": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "decodes": [
        {"runtime": "zeta", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "zeta/tx-b/?"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null, "runtime"], ["runtime", null]], "partners": [[0], [1]], "refusal": null},
          "lenient": {"verdicts": [[null, "runtime"], ["runtime", null]], "partners": [[0], [1]], "refusal": null},
          "off": {"verdicts": [[null, "runtime"], ["runtime", null]], "partners": [[0], [1]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null, "runtime"], ["runtime", null]], "partners": [[0], [1]], "refusal": null},
          "lenient": {"verdicts": [[null, "runtime"], ["runtime", null]], "partners": [[0], [1]], "refusal": null},
          "off": {"verdicts": [[null, null], [null, null]], "partners": [[0, 1], [0, 1]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-an-undetected-runtime-on-one-side",
      "prefills": [
        {"runtime": "zeta", "protocol": null, "transport": null, "version": null, "kv_layout": [], "key": "zeta/?/?"}
      ],
      "decodes": [
        {"runtime": null, "protocol": null, "transport": null, "version": null, "kv_layout": [], "key": "unspecified/?/?"},
        {"runtime": "zeta", "protocol": null, "transport": null, "version": null, "kv_layout": [], "key": "zeta/?/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [["unknown runtime", "unknown transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/?/?"], "decode": ["unspecified/?/?", "zeta/?/?"], "mismatches": ["unknown runtime", "unknown transport"]}},
          "lenient": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [["unknown runtime", "unknown transport"]], "partners": [[]], "refusal": {"prefill": ["zeta/?/?"], "decode": ["unspecified/?/?", "zeta/?/?"], "mismatches": ["unknown runtime", "unknown transport"]}},
          "lenient": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-equal-protocols-settle-the-pair-over-the-transport",
      "prefills": [
        {"runtime": "zeta", "protocol": "blue", "transport": "tx-b", "version": null, "kv_layout": [], "key": "blue"}
      ],
      "decodes": [
        {"runtime": "zeta", "protocol": "blue", "transport": "tx-a", "version": null, "kv_layout": [], "key": "blue"},
        {"runtime": "zeta", "protocol": "red", "transport": "tx-b", "version": null, "kv_layout": [], "key": "red"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null, "pairing_protocol"]], "partners": [[0]], "refusal": null},
          "lenient": {"verdicts": [[null, "pairing_protocol"]], "partners": [[0]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null, "pairing_protocol"]], "partners": [[0]], "refusal": null},
          "lenient": {"verdicts": [[null, "pairing_protocol"]], "partners": [[0]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-a-layout-fact-one-side-reports",
      "prefills": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "a"], ["attention_backend", "a"]], "key": "rho/tx-b/dtype=a,attn=a"}
      ],
      "decodes": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "a"]], "key": "rho/tx-b/dtype=a"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "a"], ["attention_backend", "a"]], "key": "rho/tx-b/dtype=a,attn=a"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [["unknown attention_backend", null]], "partners": [[1]], "refusal": null},
          "lenient": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [["unknown attention_backend", null]], "partners": [[1]], "refusal": null},
          "lenient": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-two-layout-facts-differ-and-one-is-named",
      "prefills": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "a"], ["page_size", "16"], ["attention_backend", "a"], ["model_dtype", "a"]], "key": "rho/tx-b/dtype=a,page=16,attn=a,model=a"}
      ],
      "decodes": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "b"], ["page_size", "16"], ["attention_backend", "b"], ["model_dtype", "a"]], "key": "rho/tx-b/dtype=b,page=16,attn=b,model=a"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [["kv_cache_dtype", "a"], ["page_size", "64"], ["attention_backend", "a"], ["model_dtype", "b"]], "key": "rho/tx-b/dtype=a,page=64,attn=a,model=b"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [["kv_cache_dtype", "page_size"]], "partners": [[]], "refusal": {"prefill": ["rho/tx-b/dtype=a,page=16,attn=a,model=a"], "decode": ["rho/tx-b/dtype=a,page=64,attn=a,model=b", "rho/tx-b/dtype=b,page=16,attn=b,model=a"], "mismatches": ["kv_cache_dtype", "page_size"]}},
          "lenient": {"verdicts": [["kv_cache_dtype", "page_size"]], "partners": [[]], "refusal": {"prefill": ["rho/tx-b/dtype=a,page=16,attn=a,model=a"], "decode": ["rho/tx-b/dtype=a,page=64,attn=a,model=b", "rho/tx-b/dtype=b,page=16,attn=b,model=a"], "mismatches": ["kv_cache_dtype", "page_size"]}},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [["kv_cache_dtype", "page_size"]], "partners": [[]], "refusal": {"prefill": ["rho/tx-b/dtype=a,page=16,attn=a,model=a"], "decode": ["rho/tx-b/dtype=a,page=64,attn=a,model=b", "rho/tx-b/dtype=b,page=16,attn=b,model=a"], "mismatches": ["kv_cache_dtype", "page_size"]}},
          "lenient": {"verdicts": [["kv_cache_dtype", "page_size"]], "partners": [[]], "refusal": {"prefill": ["rho/tx-b/dtype=a,page=16,attn=a,model=a"], "decode": ["rho/tx-b/dtype=a,page=64,attn=a,model=b", "rho/tx-b/dtype=b,page=16,attn=b,model=a"], "mismatches": ["kv_cache_dtype", "page_size"]}},
          "off": {"verdicts": [[null, null]], "partners": [[0, 1]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-a-version-counts-strictly-where-both-report-one",
      "prefills": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": "1", "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "decodes": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": "1", "kv_layout": [], "key": "rho/tx-b/?"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": "0", "kv_layout": [], "key": "rho/tx-b/?"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null, "version", null]], "partners": [[0, 2]], "refusal": null},
          "lenient": {"verdicts": [[null, null, null]], "partners": [[0, 1, 2]], "refusal": null},
          "off": {"verdicts": [[null, null, null]], "partners": [[0, 1, 2]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null, "version", null]], "partners": [[0, 2]], "refusal": null},
          "lenient": {"verdicts": [[null, null, null]], "partners": [[0, 1, 2]], "refusal": null},
          "off": {"verdicts": [[null, null, null]], "partners": [[0, 1, 2]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-two-versions-of-prefill-list-the-same-decodes",
      "prefills": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": "1", "kv_layout": [], "key": "rho/tx-b/?"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": "2", "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "decodes": [
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null},
          "lenient": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null},
          "off": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null},
          "lenient": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null},
          "off": {"verdicts": [[null], [null]], "partners": [[0], [0]], "refusal": null}
        }
      }
    },
    {
      "name": "pair-a-prepared-contract-pairs-with-its-own-alone",
      "prefills": [
        {"runtime": "rho", "protocol": null, "prepared": "one", "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?+prepared=one"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "decodes": [
        {"runtime": "rho", "protocol": null, "prepared": "one", "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?+prepared=one"},
        {"runtime": "rho", "protocol": null, "prepared": "two", "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?+prepared=two"},
        {"runtime": "rho", "protocol": null, "transport": "tx-b", "version": null, "kv_layout": [], "key": "rho/tx-b/?"}
      ],
      "outcome": {
        "grpc": {
          "strict": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null},
          "lenient": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null},
          "off": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null}
        },
        "http": {
          "strict": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null},
          "lenient": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null},
          "off": {"verdicts": [[null, "prepared_input", "prepared_input"], ["prepared_input", "prepared_input", null]], "partners": [[0], [2]], "refusal": null}
        }
      }
    }
  ]
}"#;
