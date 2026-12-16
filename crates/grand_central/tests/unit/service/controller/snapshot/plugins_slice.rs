//! The plugins slice: what each plugin a catalog was handed shows an
//! operator.

use super::*;

/// The slice alone, `limit` rows of it at most. The request names a
/// model: models name no plugin.
fn plugins(limit: usize) -> SnapshotQuery {
    SnapshotQuery {
        workers: false,
        plugins: true,
        rows: WorkerRowsQuery {
            models: vec!["model-a".to_owned()],
            limit,
        },
        ..ROWS
    }
}

/// The names the rows tell, in their order.
fn told(rows: &[proto::PluginState]) -> Vec<&str> {
    rows.iter().map(|row| row.plugin.as_str()).collect()
}

/// A plugin's row with a digest and every number at its widest, under a
/// name of 63 bytes, measures 182 bytes in the answer: 720 such rows are
/// under the slice's bytes. The digest is written as the spec's is, and
/// the row holds no dump.
#[test]
fn a_plugin_row_at_its_widest_measures_182_bytes_under_a_name_of_63() {
    const WIDEST: usize = 182;
    let shown = Shown {
        digest: Some(Digest::of(b"the bytes a host handed")),
        instances: u32::MAX,
        traps: u64::MAX,
        budget_hits: u64::MAX,
        declines: u64::MAX,
        breaker_open: true,
    };
    let row = plugin_row(&"p".repeat(63), Some(shown));
    assert_eq!(message::encoded_len(11, &row), WIDEST);
    const { assert!(720 * WIDEST <= PLUGINS_BYTES) };
    let digest = row.digest.strip_prefix("sha256:");
    let digest = digest.expect("written as the spec's digest is");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert!(row.state.is_empty() && !row.state_truncated, "no dump");
}

/// A plugin that shows nothing, one of no kind this crate reads, is told
/// by its name alone: no digest, and every count zero.
#[test]
fn a_plugin_that_shows_nothing_is_told_by_its_name_alone() {
    let named = proto::PluginState {
        plugin: "quiet".to_owned(),
        ..proto::PluginState::default()
    };
    assert_eq!(plugin_row("quiet", None), named);
}

/// The rows come in the order the plugins are shown, their host's order
/// of hand-over and no order of names, whatever models are asked. The
/// caller's limit keeps the first of that order, and the answer says a
/// plugin was left out only where one was.
#[test]
fn the_plugin_rows_keep_the_hosts_order_under_the_callers_limit() {
    const HANDED: [&str; 3] = ["second-by-name", "a-first-by-name", "third"];
    let shown = || {
        HANDED
            .into_iter()
            .map(|name| (name, Some(Shown::default())))
    };

    let (rows, cut) = plugin_rows(&plugins(usize::MAX), shown());
    assert_eq!(told(&rows), HANDED);
    assert!(!cut);
    let (rows, cut) = plugin_rows(&plugins(3), shown());
    assert_eq!(told(&rows), HANDED);
    assert!(!cut, "the limit is the count: no plugin is left out");
    let (rows, cut) = plugin_rows(&plugins(2), shown());
    assert_eq!(told(&rows), HANDED[..2]);
    assert!(cut);
}

/// Names of a thousand bytes stop the rows short of the slice's bytes,
/// and the answer says a plugin was left out. No rule bounds a plugin's
/// name: the bound holds whatever a name measures.
#[test]
fn long_names_stop_the_plugin_rows_at_their_bytes() {
    let name = "n".repeat(1_000);
    let shown = (0..200).map(|_| (name.as_str(), Some(Shown::default())));
    let (rows, cut) = plugin_rows(&plugins(usize::MAX), shown);
    assert!(cut && rows.len() < 200, "{}", rows.len());
    let measure: usize = rows.iter().map(|row| message::encoded_len(11, row)).sum();
    assert!(
        measure <= PLUGINS_BYTES && measure > PLUGINS_BYTES - 1_100,
        "{measure}"
    );
}

/// A catalog that was handed no plugin, the stock controller's, tells an
/// empty slice, and says no bound cut it. The slice reads no worker row.
#[test]
fn a_catalog_with_no_plugin_tells_an_empty_slice() {
    let store = Arc::new(MemoryStore::new());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let (objects, loads) = (holder(), no_report());
    let read = || -> Rows { panic!("the plugins read no worker row") };
    let held = held(&objects, &store, &loads);
    let answer = taken(
        &plugins(usize::MAX),
        3,
        "controller-0",
        read,
        &held,
        &generations,
        Instant::now(),
    );
    let answer = answer.expect("the slice");
    assert!(answer.plugins.is_empty() && !answer.truncated);
    assert!(answer.workers.is_empty() && answer.spec.is_none());
}
