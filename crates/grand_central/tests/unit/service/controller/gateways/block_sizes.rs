use std::{io, sync::Arc, time::Instant};

use parking_lot::Mutex;

use super::{Gateways, GRACE, PATIENT};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    service::elector::Elector,
    store::MemoryStore,
    worker_host::{tests::block_size_of_record, KvTables},
};

impl Gateways {
    /// Reading marks mismatches as reported. Sizes are in tokens per block, spec first.
    fn unlike(&self) -> Vec<(String, u32, u32)> {
        let mut unsaid = self.unlike_block_sizes();
        unsaid.sort();
        unsaid
    }
}

#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Keep a second subscriber registered so the first thread at the callsite cannot decide
/// whether the line is enabled for all threads.
fn swept_twice(gateways: &Gateways) -> String {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);
    for _ in 0..2 {
        gateways.sweep(Instant::now());
    }
    let logged = lines.0.lock().clone();
    String::from_utf8(logged).expect("the lines are text")
}

fn reading(leads: bool) -> (Elector, Arc<MemoryStore>, Arc<KvTables>, Gateways) {
    let mut elector =
        Elector::alone("controller-0@10.0.0.7:30100", PATIENT).expect("the settings are in order");
    if leads {
        elector.lead_at(Instant::now());
    }
    let store = Arc::new(MemoryStore::new());
    let sizes = Arc::new(KvTables::default());
    let gateways = Gateways::new(GRACE, 1_024, elector.fence(), Arc::clone(&store));
    let gateways = gateways.reading(Some(Arc::clone(&sizes)));
    (elector, store, sizes, gateways)
}

fn stands(store: &MemoryStore, name: &str, line: u64, block_size: u32) {
    let mut document = PolicySpec::preset(name).expect("the preset");
    document.generation = line;
    document.view.block_size = Some(block_size);
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("a later generation");
}

fn stores_by(sizes: &KvTables, model: &str, size: u32) {
    block_size_of_record(sizes, model, Some(size));
}

fn said(model: &str, spec: u32, workers: u32) -> (String, u32, u32) {
    (model.to_owned(), spec, workers)
}

#[test]
fn a_models_block_size_that_is_not_the_documents_is_said_once() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    stores_by(&sizes, "alike", 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);
    assert!(gateways.unlike().is_empty(), "said once");
}

#[test]
fn each_model_of_another_block_size_is_said_by_itself() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "cache_aware", 1, 16);
    assert!(
        gateways.unlike().is_empty(),
        "no model has a size of record"
    );
    stores_by(&sizes, "wide", 32);
    stores_by(&sizes, "wider", 64);
    let both = [said("wide", 16, 32), said("wider", 16, 64)];
    assert_eq!(gateways.unlike(), both);
    assert!(gateways.unlike().is_empty(), "each said once");
}

/// A pass under a spec that reads no blocks forgets which size mismatches it reported.
#[test]
fn a_document_that_reads_no_block_says_no_block_size() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "round_robin", 1, 16);
    stores_by(&sizes, "wide", 32);
    assert!(gateways.unlike().is_empty(), "it reads no block");
    stands(&store, "cache_aware", 2, 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);

    stands(&store, "round_robin", 3, 16);
    assert!(gateways.unlike().is_empty(), "it reads no block");
    stands(&store, "cache_aware", 4, 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)], "said anew");
}

#[test]
fn a_block_size_that_moves_on_either_side_is_said_again() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);

    stands(&store, "cache_aware", 2, 32);
    assert!(gateways.unlike().is_empty(), "the two sizes agree");
    stands(&store, "cache_aware", 3, 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)], "apart again");

    stores_by(&sizes, "wide", 64);
    assert_eq!(
        gateways.unlike(),
        [said("wide", 16, 64)],
        "the model's rose"
    );
    assert!(gateways.unlike().is_empty(), "said once");
}

#[test]
fn a_model_whose_block_size_left_is_said_again_at_its_return() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);
    block_size_of_record(&sizes, "wide", None);
    assert!(gateways.unlike().is_empty(), "no size of record");
    stores_by(&sizes, "wide", 32);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);
}

/// A standby sweep must leave the mismatch unreported so a leader can still warn.
#[test]
fn the_leaders_sweep_alone_says_the_block_sizes() {
    let line = "is not this model's block size of record";
    for leads in [false, true] {
        let (_elector, store, sizes, gateways) = reading(leads);
        stands(&store, "cache_aware", 1, 16);
        stores_by(&sizes, "wide", 32);
        let logged = swept_twice(&gateways);
        assert_eq!(logged.matches(line).count(), usize::from(leads), "{logged}");
        let named = "model=wide spec_block_size=16 recorded_block_size=32";
        assert_eq!(
            logged.matches(named).count(),
            usize::from(leads),
            "{logged}"
        );
        assert_eq!(
            logged.matches(" WARN ").count(),
            usize::from(leads),
            "{logged}"
        );
        let unsaid = gateways.unlike();
        assert_eq!(unsaid.is_empty(), leads, "the sweep said them: {leads}");
    }
    let (_elector, store, sizes, gateways) = reading(true);
    let gateways = gateways.reading(None);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    assert!(gateways.unlike().is_empty(), "no tables to read");
}

#[test]
fn an_unset_view_block_size_says_no_mismatch() {
    let (_elector, store, sizes, gateways) = reading(true);
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    document.view.block_size = None;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("first generation");
    stores_by(&sizes, "wide", 256);
    assert!(
        gateways.unlike().is_empty(),
        "unset view.block_size warns nothing"
    );

    stands(&store, "cache_aware", 2, 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 256)]);
}
