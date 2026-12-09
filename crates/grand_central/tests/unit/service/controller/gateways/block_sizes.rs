use std::{sync::Arc, time::Instant};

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
        let mut unsaid = self.unlike_block_sizes(&mut self.table.lock());
        unsaid.sort();
        unsaid
    }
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

/// A model whose size of record left the tables is forgotten: its return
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

/// The sweep of a replica that does not lead says no block size: the
/// sizes are unsaid behind its pass. The sweep of the leader says them:
/// nothing is left to say behind it. A table that was handed no KV tables
/// says nothing.
#[test]
fn the_leaders_sweep_alone_says_the_block_sizes() {
    for leads in [false, true] {
        let (_elector, store, sizes, gateways) = reading(leads);
        stands(&store, "cache_aware", 1, 16);
        stores_by(&sizes, "wide", 32);
        gateways.sweep(Instant::now());
        let unsaid = gateways.unlike();
        assert_eq!(unsaid.is_empty(), leads, "the sweep said them: {leads}");
    }
    let (_elector, store, sizes, gateways) = reading(true);
    let gateways = gateways.reading(None);
    stands(&store, "cache_aware", 1, 16);
    stores_by(&sizes, "wide", 32);
    assert!(gateways.unlike().is_empty(), "no tables to read");
}
