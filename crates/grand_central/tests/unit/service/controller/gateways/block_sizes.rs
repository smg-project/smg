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
    /// What a pass of the sweep would say of unlike block sizes, in the
    /// models' order: the table keeps them as said.
    fn unlike(&self) -> Vec<(String, u32, u32)> {
        let mut unsaid = self.unlike_block_sizes();
        unsaid.sort();
        unsaid
    }
}

/// The lines a case's own subscriber wrote.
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

/// What two passes of `gateways`' sweep log on this thread, as text. A
/// second subscriber stays registered beside the case's own: with one
/// alone a line is on or off by the thread that reaches it first.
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

/// A store, the KV tables of its replica, and the table that reads them,
/// over the fence of a candidate that leads where `leads`.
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

/// The preset `name` under the generation `line`, counting a prompt's
/// blocks by `block_size` tokens, put in force in `store`.
fn stands(store: &MemoryStore, name: &str, line: u64, block_size: u32) {
    let mut document = PolicySpec::preset(name).expect("the preset");
    document.generation = line;
    document.view.block_size = Some(block_size);
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("a later generation");
}

/// `model`'s workers store their blocks by `size` tokens, by the tables'
/// size of record.
fn stores_by(sizes: &KvTables, model: &str, size: u32) {
    block_size_of_record(sizes, model, Some(size));
}

/// One model as a pass says it: its name, the document's size, its own.
fn said(model: &str, spec: u32, workers: u32) -> (String, u32, u32) {
    (model.to_owned(), spec, workers)
}

/// A document that counts a prompt's blocks by 16 tokens, over a model
/// whose workers store them by 32: the pass says the model once, with the
/// two sizes. The pass behind it says nothing, and no pass says a model
/// whose size is the document's.
#[test]
fn a_models_block_size_that_is_not_the_documents_is_said_once() {
    let (_elector, store, sizes, gateways) = reading(true);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    stores_by(&sizes, "alike", 16);
    assert_eq!(gateways.unlike(), [said("wide", 16, 32)]);
    assert!(gateways.unlike().is_empty(), "said once");
}

/// Two models of another size than the document's are said a model each,
/// and a model with no size of record is said by nothing.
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

/// A document that reads no block of a request says nothing, whatever
/// the sizes of record. The document that reads one behind it speaks. So
/// it does at each return: under a document that reads no block the table
/// lets go what it said, and the same two sizes are said anew.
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

/// A size that moves on either side speaks again: the document turned to
/// the model's size says nothing, the document turned away says the two
/// sizes anew, and so does a model whose size of record rose.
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

/// A model whose size of record a pass found gone is forgotten: its return
/// under the same two sizes is said again.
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

/// The sweep of a replica that does not lead writes no line of a block
/// size in two passes, and the sizes are unsaid behind them. The sweep of
/// the leader writes one warning in two passes, with the model and both
/// sizes, and nothing is left to say behind them. A table that was handed
/// no KV tables says nothing.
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
