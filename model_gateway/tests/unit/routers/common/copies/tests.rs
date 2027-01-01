use super::{
    watch, Arc, Copies, Duration, GrpcCopy, LiveMirror, MirrorPair, PairState, Placed,
    SemaphorePermit,
};

pub(crate) async fn send_grpc_with_fallback(
    copies: &Copies,
    placed: &Placed,
    grpc: GrpcCopy,
    sticky: Option<String>,
    bytes: SemaphorePermit<'static>,
    (cut_tx, cut_rx): (watch::Sender<bool>, watch::Receiver<bool>),
    (model, fallback): (&str, Duration),
) -> Result<(), &'static str> {
    let set = copies.set(&Arc::default()).expect("default set");
    let pair = MirrorPair {
        binding: 0,
        set,
        model: model.to_owned(),
        cut: cut_tx,
        state: PairState {
            live: Some(("ok", None)),
            ..PairState::default()
        }
        .into(),
    };
    copies
        .send_grpc(
            placed,
            grpc,
            sticky,
            bytes,
            (&pair, cut_rx),
            (false, fallback),
        )
        .await
}

/// The places and the bytes that no copy to the set that a `shadow` names by `labels` holds.
pub(crate) fn free(copies: &Copies) -> (usize, usize) {
    free_of(copies, "")
}

pub(crate) fn free_of(copies: &Copies, set: &str) -> (usize, usize) {
    let set = copies.set(&Arc::from(set)).expect("a set");
    (
        set.places.available_permits(),
        set.bytes.available_permits(),
    )
}

/// Takes `places` and `bytes` as copies in flight do.
pub(crate) fn hold(copies: &Copies, places: u32, bytes: u32) -> impl Sized {
    hold_in(copies, "", places, bytes)
}

pub(crate) fn hold_in(copies: &Copies, set: &str, places: u32, bytes: u32) -> impl Sized {
    let set = copies.set(&Arc::from(set)).expect("a set");
    let held = set.places.try_acquire_many(places).expect("places");
    (held, set.bytes.try_acquire_many(bytes).expect("bytes"))
}

/// The length of the prompts of `model` that `set` keeps as sent.
pub(crate) fn copy_tree_chars(copies: &Copies, set: &str, model: &str) -> usize {
    let set = copies.set(&Arc::from(set)).expect("a set");
    let started = set.engine.get().and_then(Option::as_ref);
    started
        .and_then(|(_, trees)| trees.get())
        .map_or(0, |trees| {
            trees
                .string_tree(model)
                .get_tenant_char_count()
                .values()
                .sum()
        })
}

/// Whether every pair in `live` has crossed the collected inspection cap.
pub(crate) fn is_oversized(live: &LiveMirror) -> bool {
    !live.0.is_empty() && live.0.iter().all(|pair| pair.state.lock().oversized)
}

/// The rows of a rendered page that start with `family`, sorted.
pub(crate) fn mirror_rows(page: &str, family: &str) -> Vec<String> {
    let mut rows: Vec<String> = page
        .lines()
        .filter(|row| row.starts_with(family))
        .map(str::to_owned)
        .collect();
    rows.sort_unstable();
    rows
}

/// The comparison labels of binding 0's `side` for `model`, and for `set` where it has a name.
pub(crate) fn mirror_labels((model, set): (&str, &str), side: &str) -> String {
    let set = match set {
        "" => String::new(),
        set => format!(r#"set="{set}","#),
    };
    format!(r#"model="{model}",binding="0",{set}side="{side}""#)
}

pub(crate) fn mirror_answer_in(of: (&str, &str), side: &str, outcome: &str, count: u32) -> String {
    let labels = mirror_labels(of, side);
    format!(r#"smg_mirror_answers_total{{{labels},outcome="{outcome}"}} {count}"#)
}

pub(crate) fn mirror_count_in(of: (&str, &str), family: &str, side: &str, count: u32) -> String {
    let labels = mirror_labels(of, side);
    format!("{family}_count{{{labels}}} {count}")
}
