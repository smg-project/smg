//! The index overlap check reads each key once. Validation should scale linearly with
//! the number of keys here. At 13–14 bytes per key, even 9,000 fit the 128 KiB limit.
//!
//! With `in-process`, time validation and apply after growing a supplied spec by one
//! profile per generation or adding one labelled model per generation as a gateway does.
//! The labelled case builds each profile's stages and compares them with the current ones.
//!
//! No pull request gate runs this target. Adding rows to `decision` can affect its timings.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a document that fails to parse is a bug the unit tests catch"
)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg_grand_central::document::PolicySpec;

/// Must match the controller's `MAX_DOCUMENT_BYTES`, available with the `operator` feature.
/// The document manager test checks the byte limit in the refusal message.
const FILE_BOUND: usize = 128 << 10;

/// Use different literal lengths for prefixes and suffixes to avoid an overlap rejection.
fn indexed(entries: usize) -> (PolicySpec, usize) {
    let keys: Vec<String> = (0..entries)
        .map(|n| {
            if n % 2 == 0 {
                format!(r#""p{n:05}*":{{}}"#)
            } else {
                format!(r#""*{n:05}ss":{{}}"#)
            }
        })
        .collect();
    let document = format!(
        r#"{{"apiVersion":"smg.policy/v1","index":{{{}}},"profiles":{{"p":{{"pick":"round-robin"}}}}}}"#,
        keys.join(",")
    );
    let spec = serde_json::from_str(&document).expect("the document parses");
    (spec, document.len())
}

fn spec_validate_index(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/spec");
    // Ten samples: a row is one loop over the keys, the same at every run.
    group.sample_size(10);
    for entries in [1_000, 4_000, 9_000] {
        let (spec, bytes) = indexed(entries);
        assert!(bytes <= FILE_BOUND, "{entries} keys write {bytes} bytes");
        group.bench_with_input(
            BenchmarkId::new("validate_index", entries),
            &entries,
            |b, _| {
                b.iter(|| black_box(&spec).validate().expect("the document validates"));
            },
        );
    }
    group.finish();
}

#[cfg(feature = "in-process")]
fn grown(profiles: usize, generation: u64) -> PolicySpec {
    use smg_grand_central::document::ProfileNames;
    let mut document = PolicySpec::preset("round_robin").expect("a preset's name");
    document.generation = generation;
    let own = document.profiles["round_robin"].clone();
    let binding = document.bindings[0].clone();
    for at in 1..profiles {
        let name = format!("model-{at:04}");
        document.profiles.insert(name.clone(), own.clone());
        let mut bound = binding.clone();
        bound.matcher.model.clone_from(&name);
        bound.profile = Some(ProfileNames::One(name));
        document.bindings.insert(0, bound);
    }
    document
}

/// The default main policy is `random`. Each labelled model gets its own round-robin profile.
#[cfg(feature = "in-process")]
fn labelled(models: usize, generation: u64) -> PolicySpec {
    use smg_grand_central::document::RoutingSettings;
    let labels = (0..models)
        .map(|n| (format!("model-{n:04}"), "round_robin".to_owned()))
        .collect();
    let settings = RoutingSettings::default();
    let document = settings.policy_document_with_labels(&labels);
    let mut document = document.expect("the labelled document builds");
    document.generation = generation;
    document
}

/// Build inside the row so excluded rows skip setup. The initial profiles share a
/// generation. Each addition has its own. Timed applies retain every profile without
/// keeping earlier spec generations.
#[cfg(feature = "in-process")]
fn apply_row(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    id: &str,
    size: usize,
    sized: fn(usize, u64) -> PolicySpec,
) {
    use smg_grand_central::{document::AppliedSpec, engine::InProcess};
    group.bench_with_input(BenchmarkId::new(id, size), &size, |b, &size| {
        let first = AppliedSpec::validate(&sized(1, 1)).expect("the document validates");
        let engine = InProcess::new(first);
        let mut generation = 1;
        for count in 2..=size {
            generation += 1;
            let next = AppliedSpec::validate(&sized(count, generation));
            engine
                .apply(next.expect("the document validates"))
                .expect("a later generation");
        }
        let mut document = sized(size, generation);
        b.iter(|| {
            document.generation += 1;
            let next = AppliedSpec::validate(black_box(&document));
            engine
                .apply(next.expect("the document validates"))
                .expect("a later generation");
        });
    });
}

#[cfg(feature = "in-process")]
fn spec_apply_grown(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/spec");
    group.sample_size(20);
    for size in [10, 100, 1_000] {
        apply_row(&mut group, "apply_grown", size, grown);
        apply_row(&mut group, "apply_labelled", size, labelled);
    }
    group.finish();
}

#[cfg(not(feature = "in-process"))]
fn spec_apply_grown(_: &mut Criterion) {}

criterion_group!(benches, spec_validate_index, spec_apply_grown);
criterion_main!(benches);
