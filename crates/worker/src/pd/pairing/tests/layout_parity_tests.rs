use std::{
    collections::{hash_map::DefaultHasher, BTreeMap},
    hash::{Hash, Hasher},
};

use super::*;

fn hash_of(pairing: &PdPairing) -> u64 {
    let mut h = DefaultHasher::new();
    pairing.hash(&mut h);
    h.finish()
}

fn reference_layout_map(labels: &HashMap<String, String>) -> BTreeMap<&'static str, String> {
    LAYOUT_FACTS
        .iter()
        .filter_map(|(short, label, aliases)| {
            std::iter::once(label)
                .chain(aliases.iter())
                .find_map(|name| {
                    let value = non_empty(labels.get(*name))?;
                    if *short == "model" {
                        normalise_model_dtype(&value)
                    } else {
                        Some(value.to_ascii_lowercase())
                    }
                })
                .map(|value| (*short, value))
        })
        .collect()
}

fn reference_key(
    runtime: RuntimeType,
    transport: Option<&str>,
    layout: &BTreeMap<&'static str, String>,
    prepared: Option<&str>,
) -> String {
    let parts: Vec<String> = LAYOUT_FACTS
        .iter()
        .filter_map(|(short, _, _)| layout.get(short).map(|v| format!("{short}={v}")))
        .collect();
    let mut out = format!(
        "{}/{}/{}",
        runtime.as_str(),
        transport.unwrap_or("?"),
        if parts.is_empty() {
            "?".to_string()
        } else {
            parts.join(",")
        }
    );
    if let Some(p) = prepared {
        out.push_str("+prepared=");
        out.push_str(&p[..p.floor_char_boundary(12)]);
    }
    out
}

fn reference_layout_mismatch(
    a: &BTreeMap<&'static str, String>,
    b: &BTreeMap<&'static str, String>,
    mode: PdPairingMode,
) -> Option<PairingMismatch> {
    if mode == PdPairingMode::Off {
        return None;
    }
    let strict = mode == PdPairingMode::Strict;
    for (short, label, _) in LAYOUT_FACTS {
        let agreement = Agreement::of(
            a.get(short).map(String::as_str),
            b.get(short).map(String::as_str),
        );
        if let Some(m) = agreement.hard_fact(
            PairingMismatch::KvLayout(label),
            label,
            strict,
            Unreported::NotAFact,
        ) {
            return Some(m);
        }
    }
    None
}

#[test]
fn inline_layout_matches_btreemap_reference_across_all_16_fact_subsets() {
    let sample_a = [
        ("kv_cache_dtype", "FP8_E4M3"),
        ("block_size", "64"),
        ("dsv4_attn_backend", "FlashMLA"),
        ("dtype", "torch.bf16"),
    ];
    let sample_b = [
        ("kv_cache_dtype", "auto"),
        ("page_size", "128"),
        ("attention_backend", "fa3"),
        ("model_dtype", "fp16"),
    ];

    let mut derived_a = Vec::with_capacity(16);
    let mut ref_a = Vec::with_capacity(16);
    let mut derived_b = Vec::with_capacity(16);
    let mut ref_b = Vec::with_capacity(16);

    for mask in 0u8..16 {
        let mut labels_a = vec![("disaggregation_transfer_backend", "nixl")];
        let mut labels_b = vec![("disaggregation_transfer_backend", "nixl")];
        for bit in 0..4 {
            if mask & (1 << bit) != 0 {
                labels_a.push(sample_a[bit]);
                labels_b.push(sample_b[bit]);
            }
        }
        let spec_a = spec(RuntimeType::Sglang, &labels_a);
        let spec_b = spec(RuntimeType::Sglang, &labels_b);
        let pa = PdPairing::derive(&spec_a);
        let pb = PdPairing::derive(&spec_b);
        let ra = reference_layout_map(&spec_a.labels);
        let rb = reference_layout_map(&spec_b.labels);

        let expected_iter: Vec<(&'static str, &str)> = LAYOUT_FACTS
            .iter()
            .filter_map(|(short, label, _)| ra.get(short).map(|v| (*label, v.as_str())))
            .collect();
        let actual_iter: Vec<(&'static str, &str)> = pa.kv_layout().collect();
        assert_eq!(actual_iter, expected_iter, "mask={mask:#06b}");

        assert_eq!(
            pa.key(),
            reference_key(RuntimeType::Sglang, Some("nixl"), &ra, None),
            "mask={mask:#06b}"
        );
        assert_eq!(pa, pa.clone());
        assert_eq!(hash_of(&pa), hash_of(&pa.clone()));

        derived_a.push(pa);
        ref_a.push(ra);
        derived_b.push(pb);
        ref_b.push(rb);
    }

    for i in 0..16 {
        for j in 0..16 {
            if i != j {
                assert_ne!(derived_a[i], derived_a[j]);
            }
            for mode in [
                PdPairingMode::Off,
                PdPairingMode::Lenient,
                PdPairingMode::Strict,
            ] {
                assert_eq!(
                    derived_a[i].mismatch(&derived_a[j], mode),
                    reference_layout_mismatch(&ref_a[i], &ref_a[j], mode),
                    "same-val subsets ({i:#06b}, {j:#06b}) mode={mode:?}"
                );
                assert_eq!(
                    derived_a[i].mismatch(&derived_b[j], mode),
                    reference_layout_mismatch(&ref_a[i], &ref_b[j], mode),
                    "diff-val subsets ({i:#06b}, {j:#06b}) mode={mode:?}"
                );
            }
        }
    }
}
