//! Compare `--admission held` with the same run without admission to measure count-only
//! checks. Cells whose host adds no stage can use the switch. Ordinary load limits leave
//! room for the workload, with one limit per side (see `named` for encoders).
//!
//! At priority 0, `held` checks and counts requests. `unheld` holds only lower priorities,
//! so the check stops after reading the lists and comparing priority. Both use `count-only`,
//! take the full decision and count sends.
//!
//! With `enforced` the host supports holding requests and the scheduler enforces the limits.
//! Both `enforced` and `shared` book capacity before deciding and release it on send.
//! `shared` uses `count-only` with a fixed share of 0.5. Compare each `-unheld` variant
//! with `unheld` to measure the cost outside the held priorities. These modes also cover
//! pairs and encode requests.
//!
//! For admissions outside the request's binding, see `named` and `pooled`. For ticket timings,
//! `stand` sets up the single-caller runs, including `--put-out 4`. See `threads` for
//! `enforced-mix` and `enforced-queue`.
//!
//! `--limit` alone adds rate limiting without holding requests. Compare with `--limit-tokens 0`
//! to isolate token accounting. `counted` explains how `--hosts` affects automatic shares.

use std::{
    borrow::Cow,
    cell::Cell,
    hint::black_box,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_grand_central::{
    document::{AppliedSpec, PlanName, PolicySpec, ProfileNames, TenantSpec},
    engine::{
        DecisionEngine, InProcess, PlaceRequest, PromptEntry, PublishedList, RefusalBlock, Ticket,
        TokenKey, Unplaced, WorkerLists,
    },
    stages::StageRegistry,
    tracking::{Placement, ReleaseReason},
};
use smg_worker::identity::basic::Worker;

use super::{place, Host, Run, Shadowed, MODEL};

/// In the clock runs `Mix` and `Queue`, callers keep a request between turns. `Mix` ends
/// it first on alternate turns. `Queue` always asks first to keep tickets waiting. Ending a
/// request alone does not wake the order, so callers use a second request and give up its
/// ticket if issued (see `threads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ticketed {
    No,
    Issue,
    Turn,
    Stopped,
    Reach,
    Full,
    Mix,
    Queue,
}

/// Both modes lend storage. `lent` returns the default built at spec application, `written`
/// an explicit block. Compare allocations per decision to check for an allocation-free handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Block {
    No,
    Lent,
    Written,
}

impl Block {
    pub(super) fn named(value: &str) -> Self {
        match value {
            "lent" => Self::Lent,
            "written" => Self::Written,
            other => panic!("no refusal block {other}"),
        }
    }

    const fn words(self) -> &'static str {
        match self {
            Self::Written => {
                r#""refusal":{"status":529,"headers":{"x-busy":"1","x-site":"east"}},"#
            }
            Self::No | Self::Lent => "",
        }
    }
}

impl Ticketed {
    pub(super) fn by_many(self) -> bool {
        matches!(self, Self::Mix | Self::Queue)
    }
}

pub(super) fn ticketed(value: &str) -> Ticketed {
    match value {
        "enforced-issue" => Ticketed::Issue,
        "enforced-turn" => Ticketed::Turn,
        "enforced-stopped" => Ticketed::Stopped,
        "enforced-reach" => Ticketed::Reach,
        "enforced-full" => Ticketed::Full,
        "enforced-mix" => Ticketed::Mix,
        "enforced-queue" => Ticketed::Queue,
        _ => Ticketed::No,
    }
}

/// `--room` defaults to one request, or one largest prompt with `--sizes`.
pub(super) fn room(run: &Run) -> usize {
    run.room.max(1)
}

/// Keep one full pass of the order waiting throughout `enforced-reach`.
const STANDING: usize = 32;

/// In `enforced-full` the standing tickets fill both the queue and the scheduler.
const FULL: usize = 8;

/// The longest wait a queue states, in milliseconds: an hour less one.
const LONGEST_MS: u32 = 3_599_999;

fn standing(run: &Run) -> usize {
    if run.ticketed == Ticketed::Reach {
        STANDING
    } else {
        0
    }
}

/// A second caller would find the single-caller limit full. A named order needs one entry
/// for the requests' priority, large enough for the standing tickets in `enforced-reach`.
/// `Mix` allows one request per caller. With that much room `Queue` could empty, except
/// that a lone caller needs one slot. Neither loop handles refusals. Only `Queue` varies
/// ticket tenants. A reserve could exclude the largest prompt when there is room for one.
pub(super) fn fits(run: &Run) {
    let single = run.cell.single_request() && run.entry == "place";
    let fits = match run.ticketed {
        Ticketed::No => true,
        Ticketed::Mix | Ticketed::Queue => single && run.seconds != 0,
        Ticketed::Issue | Ticketed::Turn | Ticketed::Stopped | Ticketed::Reach | Ticketed::Full => {
            single && run.callers == 1
        }
    };
    assert!(
        fits,
        "--admission enforced-issue, -turn, -stopped, -reach and -full: a single request's cell, one caller, --entry place; enforced-mix and enforced-queue: such a cell and entry, under --seconds"
    );
    assert!(
        run.ticketed != Ticketed::Full || (run.order.is_none() && !run.bands && run.reserve == 0),
        "--admission enforced-full: its one queue of the requests' band is the bench's own: no --order, --bands or --reserve"
    );
    assert!(
        !run.ticketed.by_many() || run.limit.is_none(),
        "--limit: no run of enforced-mix or enforced-queue takes one: a refused request is none of its kinds"
    );
    assert!(
        run.room == 0 || run.ticketed == Ticketed::Queue,
        "--room: a run of enforced-queue"
    );
    assert!(
        run.ticketed != Ticketed::Queue || room(run) < run.callers.max(2),
        "--room: fewer requests than the run has callers, so that every request takes a ticket"
    );
    assert!(
        !run.elsewhere || !run.cell.name.starts_with("pair_"),
        "--admission elsewhere: a single request's cell or an encode request's"
    );
    assert!(
        !run.elsewhere_pair || run.cell.name.starts_with("encode_"),
        "--admission elsewhere-pair: an encode request's cell"
    );
    assert!(
        !run.beside || run.cell.name.starts_with("encode_"),
        "--admission beside: an encode request's cell"
    );
    assert!(
        run.line == Term::Requests || run.ticketed == Ticketed::No,
        "--line: a run that times a ticket names no metric: its load limit counts requests, \
         or tokens under --sizes"
    );
    let windowed =
        run.cell.single_request() && run.admission.is_some() && run.ticketed == Ticketed::No;
    assert!(
        !run.window || (windowed && run.line == Term::Requests && run.labels == 0),
        "--window: a single request's cell under an admission that times no ticket, with \
         the load limit of requests and no --labels: each worker states a window"
    );
    assert!(
        !run.bands || !(run.ticketed == Ticketed::No || run.ticketed.by_many()),
        "--bands: a run that times one caller's ticket"
    );
    assert!(
        run.order.is_none() || !matches!(run.ticketed, Ticketed::No | Ticketed::Mix),
        "--order: a run that times one caller's ticket, or a run of enforced-queue"
    );
    assert!(
        run.order.is_none() || !run.bands,
        "--order: its entry is the one entry of the requests' band, beside no --bands"
    );
    assert!(
        run.ticketed != Ticketed::Reach || run.order.is_some(),
        "--admission enforced-reach: a run that names its order (--order), whose entry holds the tickets that stand"
    );
    assert!(
        run.queues == 0 || run.admission == Some(true),
        "--queues: a run whose admission holds its requests' band"
    );
    assert!(
        run.sizes == 0 || run.ticketed == Ticketed::Queue,
        "--sizes: a run of enforced-queue"
    );
    assert!(
        run.sizes as usize <= place::PROMPT.len(),
        "--sizes: no more sizes than the plain prompt has tokens"
    );
    // Compare room in largest prompts with demand at the mean of the two extreme sizes.
    let sizes = run.sizes as usize;
    assert!(
        sizes == 0 || 2 * sizes * room(run) < run.callers.max(2) * (sizes + 1),
        "--sizes: room for fewer of the largest prompt than the callers hold of the mean one: with more, most requests would pass"
    );
    assert!(
        sizes == 0 || run.reserve == 0,
        "--sizes: beside no --reserve: a band's share of room for one would not hold the largest prompt"
    );
    assert!(
        run.reserve == 0 || run.admission == Some(true),
        "--reserve: an admission that holds the requests' band"
    );
}

/// Each timed request must take the loop and binding its switches need.
/// Moving one feature to another binding exempts only that feature.
pub(super) fn met(run: &Run) {
    let put_out = super::waited::stated(run).is_some();
    let limits_turn = states_tenants(run) || refuses(run);
    let makes_turn = run.ticketed != Ticketed::No || put_out || limits_turn;
    assert!(
        !makes_turn || run.cell.uses_standard_loop(),
        "--admission enforced-*, --put-out 2 and 3, --limit tenant, --limit both and \
         --limit-mode refused: a single request's cell whose callers ask the run's turn"
    );
    // Only the plain place turn states a tenant for a limit and counts refusals.
    let own_turn = run.entry == "place" && run.ticketed == Ticketed::No && !put_out;
    assert!(
        own_turn || !limits_turn,
        "--limit tenant, --limit both and --limit-mode refused: --entry place, with no ticket \
         and no --put-out 2 or 3"
    );
    let canary = run.canary != 0;
    assert!(
        !canary || (!run.cell.name.starts_with("encode_") && run.shadow != Shadowed::Other),
        "--canary requires a single request or pair without --shadow other"
    );
    let needs_first = charges_own_binding(run)
        || (run.labels != 0 && run.labels_at.is_none())
        || run.shadow == Shadowed::Twin
        || canary;
    assert!(
        !needs_first || run.cell.first_binding_takes_every_turn(),
        "--admission, --limit, --labels, --shadow twin and --canary on the cell's first binding \
         require it to take every timed turn"
    );
    let reads_block =
        refuses_before_pick(run) || matches!(run.ticketed, Ticketed::Issue | Ticketed::Full);
    assert!(
        run.block == Block::No || reads_block,
        "--refusal-block requires --limit-mode refused on the request's binding (excluding \
         --limit no-tenant), --admission enforced-issue or --admission enforced-full"
    );
}

/// `--window 1` uses the widest label value so the run stays below `load.max_running`.
pub(super) const WINDOW: (&str, &str) = ("max_running_requests", "65535");

/// `--line` counts requests by default. `tokens` counts the full prompt per send. Compare
/// with `uncached` to measure counting only tokens the worker lacks. A held request uses its
/// estimate when given named rows. For `uncached`, pairs and encode requests use the prefill
/// column. Without a prefill holder lookup they are sized whole before deciding. Decodes
/// count the full prompt.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Term {
    Requests,
    Tokens,
    Uncached,
}

impl Term {
    pub(super) fn named(value: &str) -> Self {
        match value {
            "requests" => Self::Requests,
            "tokens" => Self::Tokens,
            "uncached" => Self::Uncached,
            other => panic!("no load limit metric {other}"),
        }
    }

    const fn word(self) -> &'static str {
        match self {
            Self::Requests => "sent.requests",
            Self::Tokens => "sent.tokens",
            Self::Uncached => "sent.uncached_tokens",
        }
    }
}

/// With `--sizes` a small ticket may fit where a large one cannot.
const fn line(run: &Run) -> Term {
    if run.sizes == 0 {
        run.line
    } else {
        Term::Tokens
    }
}

/// `--limit` sets an admission budget, a tenant budget or both. `Tenant` and `Both` supply a
/// tenant. `NoTenant` exercises a tenant limit without a tenant or charge.
/// Token limits use a full decision and a lease. Without a body size, an applicable charge
/// starts at one request and zero tokens, with no cached estimate for `--limit-kinds 1`.
/// Keep the charge until settlement at lease end.
/// Request-only limits need no lease or correction of their own. Without `--admission`,
/// a passing request can still use a single pick or two-row draw where applicable. Other
/// passing requests in that case take the full decision after charging.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Limit {
    Admission,
    Tenant,
    NoTenant,
    Both,
}

/// `--limit-mode` defaults to counting without refusal. Enforcement checks applicable limits
/// with their locks held together and charges passing requests.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Counted,
    /// Requests pass while the budgets last. A counted run stays within them.
    Enforced,
    /// One request per minute per budget. Later requests are refused until it refills.
    Refused,
}

impl Mode {
    pub(super) fn named(value: &str) -> Self {
        match value {
            "count-only" => Self::Counted,
            "enforce" => Self::Enforced,
            "refused" => Self::Refused,
            other => panic!("no limit mode {other}"),
        }
    }

    const fn word(self) -> &'static str {
        match self {
            Self::Counted => "count-only",
            Self::Enforced | Self::Refused => "enforce",
        }
    }
}

impl Limit {
    pub(super) fn named(value: &str) -> Self {
        match value {
            "admission" => Self::Admission,
            "tenant" => Self::Tenant,
            "no-tenant" => Self::NoTenant,
            "both" => Self::Both,
            other => panic!("no limit {other}"),
        }
    }

    const fn keys(self) -> &'static [&'static str] {
        match self {
            Self::Admission => &["admission"],
            Self::Tenant | Self::NoTenant => &["tenant"],
            Self::Both => &["admission", "tenant"],
        }
    }
}

/// The four extra budgets match the token budget and are corrected at lease end.
const KINDS: &str = concat!(
    r#""output_tokens_per_minute":4000000000,"#,
    r#""uncached_tokens_per_minute":4000000000,"#,
    r#""cached_tokens_per_minute":4000000000,"#,
    r#""input_tokens_per_minute":4000000000,"#,
);

pub(super) fn states_tenants(run: &Run) -> bool {
    matches!(run.limit, Some(Limit::Tenant | Limit::Both))
}

/// A load limit can stay on the request's binding while a rate limit moves.
fn charges_own_binding(run: &Run) -> bool {
    (run.admission.is_some() && !run.elsewhere) || own_rate_limit(run).is_some()
}

pub(super) fn own_rate_limit(run: &Run) -> Option<Limit> {
    run.limit.filter(|_| !run.elsewhere && !run.limit_elsewhere)
}

/// Refusal mode sets the budget even when another binding holds the limit.
pub(super) fn refuses(run: &Run) -> bool {
    run.limit.is_some() && run.limit_mode == Mode::Refused
}

/// A budget can run out before the list converts. Tenant limits pass requests with no tenant.
pub(super) fn refuses_before_pick(run: &Run) -> bool {
    refuses(run) && own_rate_limit(run).is_some_and(|limit| limit != Limit::NoTenant)
}

/// Keep queues in ascending order for `priorities`, with one queue per gap.
/// `--bands 1` measures per-priority accounting below the cap. `--bands 2` checks the first
/// waiting ticket's age on wake and before booking without triggering starvation.
/// `--bands 3` adds a size check on filing and a first-fit scan within the priority
/// when the first ticket cannot fit.
fn scheduler_queues(run: &Run, held: bool) -> (Vec<(i32, String)>, String) {
    // `Mix` and `Queue` need space for two tickets per caller to allow for wakes.
    // `Reach` needs extra space for standing tickets. Only `Full` fills the queue on purpose.
    let waiting = if run.ticketed.by_many() {
        (2 * run.callers).max(8)
    } else if run.ticketed == Ticketed::Full {
        FULL
    } else {
        8 + standing(run)
    };
    let most = if held {
        i32::from(run.reserve == 1)
    } else {
        -1
    };
    // `--reserve 1` leaves priority 0 three quarters of each ceiling (1.125 requests for a
    // single-caller ticket run). `--reserve 2` reserves below priority 0, so priority 0
    // still reads the full ceiling.
    let mut own: Vec<(i32, String)> = Vec::new();
    // Non-FIFO orders require aging below the timeout. Keep both thresholds beyond the
    // run for `Reach` so standing tickets neither expire nor starve. For single-caller
    // ticket benchmarks that allow both options, `--order first-fit` matches `--bands 3`.
    if let Some(order) = &run.order {
        let stands = run.ticketed == Ticketed::Reach;
        let sized = if stands {
            format!(r#""size":{waiting},"timeout_ms":{LONGEST_MS}"#)
        } else if run.ticketed.by_many() {
            format!(r#""size":{waiting},"timeout_ms":1000"#)
        } else {
            r#""size":4,"timeout_ms":500"#.to_owned()
        };
        let age = if stands { LONGEST_MS - 1 } else { 400 };
        let words = format!(r#"{sized},"starvation_threshold_ms":{age},"order":"{order}""#);
        own.push((0, words));
    }
    if run.bands {
        let words = if run.first_fit {
            r#""size":4,"timeout_ms":500,"starvation_threshold_ms":400,"order":"first-fit""#
        } else if run.ages {
            r#""size":4,"timeout_ms":500,"starvation_threshold_ms":400"#
        } else {
            r#""size":4,"timeout_ms":500"#
        };
        own.push((0, words.to_owned()));
    }
    // The queue must stay full through the timed turns.
    if run.ticketed == Ticketed::Full {
        own.push((0, format!(r#""size":{FULL},"timeout_ms":{LONGEST_MS}"#)));
    }
    let reserving = format!(r#""size":{waiting},"timeout_ms":1000,"reserved_share":0.25"#);
    match run.reserve {
        1 => own.push((1, reserving)),
        2 => own.push((-1, reserving)),
        _ => {}
    }
    // The validator requires a preemptible lower queue for `can_preempt`.
    let right = super::waited::queue(run, waiting);
    let puts_out = right.is_some();
    own.extend(right.map(|words| (0, words)));
    let spread = format!(r#""size":{waiting},"timeout_ms":1000,"starvation_threshold_ms":400"#);
    if run.queues != 0 && run.ticketed.by_many() && own.is_empty() {
        own.push((0, spread.clone()));
    }
    own.sort_by_key(|(band, _)| *band);
    let stretch = |last: i32| {
        let reach = if puts_out && last < 0 {
            r#","preemptible":"before_first_byte""#
        } else {
            ""
        };
        format!(r#"{{"priority":{last},"size":{waiting},"timeout_ms":1000{reach}}}"#)
    };
    let mut queues = Vec::new();
    let mut least = None;
    // Under `--queues` a queue goes under the lowest only where that one reserves or puts out.
    let needs = |words: &String| words.contains("reserved_share") || words.contains("can_preempt");
    let lower = run.queues == 0 || own.first().is_some_and(|(_, words)| needs(words));
    for (band, words) in &own {
        let under = least.is_some() || lower;
        if under && least.is_none_or(|least| least < *band) {
            queues.push((band - 1, stretch(band - 1)));
        }
        queues.push((*band, format!(r#"{{"priority":{band},{words}}}"#)));
        least = Some(band + 1);
    }
    if least.is_none_or(|least| least <= most) {
        queues.push((most, stretch(most)));
    }
    assert!(
        run.queues == 0 || queues.len() <= run.queues,
        "--queues: no fewer than the queues that the run's other words write"
    );
    let over = run.queues.saturating_sub(queues.len());
    let more = if run.ticketed.by_many() {
        spread
    } else if run.ages || run.first_fit || run.order.is_some() {
        r#""size":1,"timeout_ms":1000,"starvation_threshold_ms":400"#.to_owned()
    } else {
        r#""size":1,"timeout_ms":1000"#.to_owned()
    };
    for priority in (most + 1..).take(over) {
        queues.push((priority, format!(r#"{{"priority":{priority},{more}}}"#)));
    }
    // A single default queue supplies its own cap.
    let cap = if own.is_empty() && over == 0 {
        String::new()
    } else {
        format!(r#""size":{waiting},"#)
    };
    (queues, cap)
}

/// `Mix` and `Queue` default to priority 0. With `--queues` the seed selects one of up to eight.
pub(super) fn priorities(run: &Run) -> &'static [i32] {
    if run.queues == 0 {
        return &[];
    }
    let (queues, _) = scheduler_queues(run, run.admission == Some(true));
    queues
        .into_iter()
        .map(|(priority, _)| priority)
        .collect::<Vec<_>>()
        .leak()
}

/// `elsewhere` puts the unheld admission on an earlier copy of the binding for another
/// model. Timed requests use the original binding with no admission. See `pooled` for the
/// shared-worker case. `elsewhere-encoders` adds an unused encoder limit for encode cells
/// and behaves like `elsewhere` for single requests.
/// Without an `elsewhere` or `beside` admission, `--limit-elsewhere 1` puts rate limits in a
/// separate admission on another model. Local load limits still apply. Compare request-only
/// and token limits there to isolate the cost of a token limit outside the timed binding.
pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    if run.admission.is_none() && run.limit.is_none() {
        assert_eq!(run.hosts, 0, "--hosts: beside --admission or --limit");
        return;
    }
    // Other models and any other-model shadow precede the cell's own binding.
    let own = run.other_models + usize::from(run.shadow == Shadowed::Other);
    let binding = &document.bindings[own];
    let mut written = Vec::new();
    let mut gated = false;
    if let Some(held) = run.admission {
        // Encoder sends are not counted. An encoder limit reads reported queue depth instead.
        let plan = binding.plan.unwrap_or_default();
        let pools: &[&str] = if plan == PlanName::Single {
            &["single"]
        } else {
            &["prefill", "decode"]
        };
        // Ticket runs add half a request across the list to keep occupancy below the ceiling
        // when checking room. With `--sizes` the unit is tokens, so allow `room` largest
        // prompts plus half a token. Non-ticket runs use load limits beyond the workload.
        let capacity = match run.ticketed {
            _ if run.window => r#""load.max_running""#.to_owned(),
            Ticketed::No if run.line != Term::Requests => "1e12".to_owned(),
            Ticketed::No => "1e9".to_owned(),
            Ticketed::Issue
            | Ticketed::Turn
            | Ticketed::Stopped
            | Ticketed::Reach
            | Ticketed::Full => (1.5 / run.workers as f64).to_string(),
            Ticketed::Mix => ((run.callers as f64 + 0.5) / run.workers as f64).to_string(),
            Ticketed::Queue if run.sizes != 0 => {
                let step = place::PROMPT.len() / run.sizes as usize;
                let tokens = room(run) * step * run.sizes as usize;
                ((tokens as f64 + 0.5) / run.workers as f64).to_string()
            }
            Ticketed::Queue => ((room(run) as f64 + 0.5) / run.workers as f64).to_string(),
        };
        let term = line(run).word();
        let load_limit = |pool: &&str| {
            format!(r#""{pool}":[{{"limit":{capacity},"metrics":[{{"name":"{term}"}}]}}]"#)
        };
        let mut load_limits: Vec<_> = pools.iter().map(load_limit).collect();
        let load_limited = !run.elsewhere || run.elsewhere_encoders;
        gated = plan == PlanName::Epd && load_limited;
        if gated {
            let encode = r#""encode":[{"limit":1e9,"metrics":[{"name":"load.queued"}]}]"#;
            load_limits.push(encode.to_owned());
        }
        if run.shared {
            written.push(r#""share":0.5"#.to_owned());
        }
        let (queues, cap) = scheduler_queues(run, held);
        let mode = if run.enforced {
            r#""mode":"enforce","#
        } else {
            ""
        };
        let block = run.block.words();
        written.push(format!(
            r#""load_limits":{{{}}},
               "scheduler":{{{mode}{block}"retry_after_s":{{"min":1,"max":2}},{cap}"queues":[{}]}}"#,
            load_limits.join(","),
            queues.into_iter().map(|(_, queue)| queue).collect::<Vec<_>>().join(",")
        ));
    }
    let mut apart = None;
    if let Some(limit) = run.limit {
        // At the default 1,024 tokens per end, an unscaled token budget covers 3,906,250
        // requests per minute, well beyond a counted run.
        let requests: u64 = if refuses(run) { 1 } else { 4_000_000_000 };
        let mode = run.limit_mode.word();
        let tokens = if run.limit_tokens {
            r#""tokens_per_minute":4000000000,"#
        } else {
            ""
        };
        let kinds = if run.limit_kinds { KINDS } else { "" };
        // Use the same refusal for limits with the same amounts.
        let block = run.block.words();
        let listed = (0..run.listed_tenants).map(place::listed_id);
        document
            .tenants
            .extend(listed.map(|id| (id, TenantSpec::default())));
        // Four tiers of an amount, each under the limit's own: tenants of one tier share a budget.
        let own = |tenant: u64| {
            let id = place::listed_id(tenant);
            format!(
                r#""{id}":{{"requests_per_minute":{}}}"#,
                requests - 1 - tenant % 4
            )
        };
        let named = (0..run.listed_tenants).filter(|_| run.limit_named);
        let named = named.map(own).collect::<Vec<_>>().join(",");
        let one = |by: &&str| {
            let tenants = match *by {
                "tenant" if run.limit_named => format!(r#""tenants":{{{named}}},"#),
                _ => String::new(),
            };
            format!(
                r#"{{"by":"{by}","requests_per_minute":{requests},{tokens}{kinds}{block}{tenants}"mode":"{mode}"}}"#
            )
        };
        let limits: Vec<_> = limit.keys().iter().map(one).collect();
        let limits = format!(r#""rate_limits":[{}]"#, limits.join(","));
        if run.elsewhere || own_rate_limit(run).is_some() {
            written.push(limits);
        } else {
            apart = Some(limits);
        }
    }
    assert!(run.hosts == 0 || !run.shared, "--hosts: no run of `shared`");
    let named = |name: &str| Some(name.to_owned());
    // With `--other-models 1 --labels N --labels-at 0`, a labelled binding precedes the
    // cell's charged binding, so the spec mixes two kinds of placement.
    let batch = run.admission.is_some() || apart.is_none();
    if charges_own_binding(run) {
        document.bindings[own].admission = named("batch");
    }
    let elsewhere = match (&apart, run.elsewhere) {
        (Some(_), _) => Some("limited"),
        (None, true) => Some("batch"),
        (None, false) => None,
    };
    if let Some(name) = elsewhere {
        let mut other = document.bindings[own].clone();
        if run.beside {
            // `beside` matches a tenant the run never uses. Distinguishing bindings of one
            // model by tenant rules out sides that look up prompt holders. With `--line uncached`
            // the timed binding has no estimate and pays just the metric check.
            document
                .tenants
                .insert("nobody".to_owned(), TenantSpec::default());
            other.matcher.tenant = Some("nobody".to_owned());
        } else {
            "another-model".clone_into(&mut other.matcher.model);
        }
        if let Some(ProfileNames::Sides(sides)) = &mut other.profile {
            if run.elsewhere_pair {
                // With `elsewhere-pair`, `--line uncached` sizes pairs alone. No EPD binding
                // names the admission, so the encode request pays one metric check.
                other.plan = Some(PlanName::PdPair);
                sides.remove("encode");
            }
            for (side, live) in sides {
                let copy = format!("{side}-elsewhere");
                let profile = document.profiles[&*live].clone();
                document.profiles.insert(copy.clone(), profile);
                *live = copy;
            }
        }
        other.admission = named(name);
        document.bindings.insert(0, other);
    }
    if batch {
        let written = format!("{{{}}}", written.join(","));
        let admission = serde_json::from_str(&written).expect("an admission");
        document.admissions.insert("batch".to_owned(), admission);
    }
    if let Some(limits) = apart {
        let limited = format!("{{{limits}}}");
        let limited = serde_json::from_str(&limited).expect("an admission");
        document.admissions.insert("limited".to_owned(), limited);
    }
    if gated {
        // Report-based limits require an age bound. Default to the maximum, 1 ms short of
        // an hour, so reports stay within it for the run.
        document.view.max_report_age_ms.get_or_insert(3_599_999);
    }
}

/// Load limits can read priority bands and rate limits can count tenants.
/// Reuse the host's stage table so an apply can keep unchanged profiles.
pub(super) fn validator(
    run: &Run,
    mut catalog: StageRegistry,
) -> impl Fn(&PolicySpec) -> AppliedSpec {
    if run.priority_tenants.is_some_and(|tenants| tenants != 0) {
        catalog = catalog.stating_tenants();
    }
    if run.admission.is_some() || run.limit.is_some() {
        catalog = catalog
            .holding_labels()
            .following_first_decisions()
            .stating_tenants();
        if run.enforced {
            catalog = catalog.holding_requests();
        }
        if run.block != Block::No {
            catalog = catalog.answering_refusal_blocks();
        }
        if run.hosts != 0 {
            catalog = catalog.stating_hosts();
        }
    }
    move |document| AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid document")
}

/// Omitting `share` selects `auto`, including for separate rate limits. Without a host count
/// that gives the whole budget. Sweep after setting `--hosts N` so even without a background
/// task the first request sees 1/N. With `--hosts 1`, `held` books capacity in `count-only`
/// mode and rate limits read their effective budgets. Fixed shares preclude `--hosts`.
pub(super) fn counted(run: &Run, engine: &InProcess) {
    if let Some(hosts) = NonZeroU32::new(run.hosts) {
        engine.set_hosts(hosts);
        engine.sweep(Instant::now());
    }
}

/// For `elsewhere-asked`, publish the same workers for the other model and ask once before
/// timing. Keep that list alive throughout the run so its pool counts each send. In plain
/// `elsewhere` no pool includes these workers, so sends need no accounting when only load
/// limits use the counts.
pub(super) fn pooled(
    run: &Run,
    engine: &'static InProcess,
    list: impl FnOnce() -> PublishedList,
) -> Option<PublishedList> {
    let list = run.pooled.then(list)?;
    assert!(
        !run.cell.name.starts_with("encode_"),
        "--admission elsewhere-asked: a single request's cell"
    );
    let request = PlaceRequest::of("another-model", WorkerLists::Single(list.lent()));
    drop(
        engine
            .place(&request)
            .expect("the other model's request is placed"),
    );
    Some(list)
}

pub(super) fn asked<'h>(host: &'h Host, ticket: Option<Ticket>) -> Result<Placement<'h>, Unplaced> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.tokens = Some(&place::PROMPT);
    request.prompt.entry = Some(&place::Whole);
    request.ticket = ticket;
    host.engine.place(&request)
}

/// A prompt prefix with an unpartitioned token-tree key.
pub(super) struct Cut(&'static [u32]);

impl PromptEntry for Cut {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

/// `--sizes K` yields prefixes in equal steps, shortest first. They must live as long as the
/// engine. Without sizes or tenants, tickets have equal size and no tenant, so comparisons
/// by size, fit or tenant measure maintenance alone.
pub(super) fn cuts(run: &Run) -> &'static [Cut] {
    let sizes = run.sizes as usize;
    let step = place::PROMPT.len().checked_div(sizes).unwrap_or(0);
    let cuts = (1..=sizes).map(|parts| Cut(&place::PROMPT[..parts * step]));
    cuts.collect::<Vec<_>>().leak()
}

/// Choose size from the upper half of the seed and tenant from the full seed, using the same
/// fingerprint as `place::of_tenants`. `None` means the plain prompt and hash 0 means no
/// tenant. See `priorities` for `--queues`.
pub(super) fn stated(
    cuts: &'static [Cut],
    (tenants, priorities): (u64, &'static [i32]),
    seed: u64,
) -> (Option<&'static Cut>, u64, i32) {
    let cut = (!cuts.is_empty()).then(|| &cuts[(seed >> 32) as usize % cuts.len()]);
    let tenant = match tenants {
        0 => 0,
        tenants => (seed % tenants + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    };
    let priority = match priorities.len() {
        0 => 0,
        len => priorities[(seed >> 16) as usize % len],
    };
    (cut, tenant, priority)
}

/// Reuse the prompt, tenant and priority from `stated` when retrying with the ticket.
pub(super) fn asked_of<'h>(
    host: &'h Host,
    ticket: Option<Ticket>,
    (cut, tenant, priority): (Option<&'static Cut>, u64, i32),
) -> Result<Placement<'h>, Unplaced> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    match cut {
        Some(cut) => {
            request.prompt.tokens = Some(cut.0);
            request.prompt.entry = Some(cut);
        }
        None => {
            request.prompt.tokens = Some(&place::PROMPT);
            request.prompt.entry = Some(&place::Whole);
        }
    }
    request.tenant_hash = tenant;
    request.priority = priority;
    request.ticket = ticket;
    host.engine.place(&request)
}

/// Pass the host's worker list. In single-caller ticket runs a ticket requires every worker
/// to be full, but the profile picks without checking room. Keep one unsent booking on each
/// worker but one. Each booking exceeds that worker's share, so `not-overloaded` skips it
/// and every timed pick goes to the worker left free.
pub(super) fn stand(run: &Run, host: &Host, workers: &[Arc<dyn Worker>]) {
    let one_caller = matches!(
        run.ticketed,
        Ticketed::Issue | Ticketed::Turn | Ticketed::Stopped | Ticketed::Reach | Ticketed::Full
    );
    if !one_caller {
        return;
    }
    let mut filled: Vec<&Arc<dyn Worker>> = Vec::with_capacity(workers.len());
    for _ in 1..workers.len() {
        let kept = asked(host, None).expect("a worker of the list has room");
        let worker = workers
            .iter()
            .find(|worker| Arc::ptr_eq(worker, &kept.worker))
            .expect("the request lands on a worker of the list");
        assert!(
            !filled.iter().any(|full| Arc::ptr_eq(full, worker)),
            "a filled worker is overloaded, so the request lands on another"
        );
        filled.push(worker);
        std::mem::forget(kept);
    }
}

/// Keep the worker left free by `stand` booked until the run ends. A second placement
/// should have taken a ticket.
fn keep(placed: Placement<'_>) {
    static KEPT: AtomicBool = AtomicBool::new(false);
    assert!(
        !KEPT.swap(true, Ordering::Relaxed),
        "every worker is full, so a request takes a ticket"
    );
    std::mem::forget(placed);
}

fn held(host: &Host) -> Ticket {
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full, so a request takes a ticket: {other:?}"),
    }
}

/// Held requests skip report lookup. Drop placements before send until the list's reports
/// have been converted, then keep the first subsequent booking on the last free worker.
/// Each timed `enforced-issue` turn can then take a ticket and give it up.
fn issue(host: &Host) {
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => host.engine.give_up(ticket, ReleaseReason::ClientGone),
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

fn asked_lending<'h>(
    host: &'h Host,
    lent: &'h Cell<Option<RefusalBlock>>,
) -> (Result<Placement<'h>, Unplaced>, Option<RefusalBlock>) {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.tokens = Some(&place::PROMPT);
    request.prompt.entry = Some(&place::Whole);
    request.refusal_block_kept = Some(lent);
    let answer = host.engine.place(&request);
    (answer, request.refusal_block())
}

/// As in `issue`, but read the scheduler's block with the ticket in case the wait ends
/// in refusal.
fn issue_lending(host: &Host) {
    let lent = Cell::new(None);
    let (answer, block) = asked_lending(host, &lent);
    match answer {
        Err(Unplaced::Held(ticket)) => {
            black_box(block.expect("a held request reads the scheduler's block"));
            host.engine.give_up(ticket, ReleaseReason::ClientGone);
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

/// Fill the load limit as in `issue` and leave the first `FULL` tickets queued during warmup.
/// Timed requests then measure the full queue's refusal.
fn full(host: &Host) {
    match asked(host, None) {
        Err(Unplaced::Held(_) | Unplaced::Shed { .. }) => {}
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed, takes a ticket or is shed: {other:?}"),
    }
}

/// As in `full`, with the scheduler's block read on refusal.
fn full_lending(host: &Host) {
    let lent = Cell::new(None);
    let (answer, block) = asked_lending(host, &lent);
    match answer {
        Err(Unplaced::Held(_)) => {}
        Err(Unplaced::Shed { .. }) => {
            black_box(block.expect("a full queue's refusal reads the scheduler's block"));
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed, takes a ticket or is shed: {other:?}"),
    }
}

/// Free the last worker before giving up the second ticket. That wakes the order with room
/// for the first ticket. Drop the retry before send to leave room for the next turn.
fn turn(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    drop(filled);
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    let placed = asked(host, Some(waits)).expect("the first ticket's turn came");
    drop(placed);
}

/// Unlike `turn`, wake the order while the worker is full so the first ticket cannot fit.
/// Give it up before freeing the worker for the next turn.
fn stopped(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    host.engine.give_up(waits, ReleaseReason::ClientGone);
    drop(filled);
}

/// Fill the load limit as in `issue`. Leave `STANDING` tickets queued from warmup through
/// the run. Giving up each later ticket wakes the order with no room, so an order that
/// looks past the first ticket scans a full pass. Compare `issue` under the same order.
fn reach(host: &Host) {
    static TAKEN: AtomicUsize = AtomicUsize::new(0);
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => {
            if TAKEN.fetch_add(1, Ordering::Relaxed) >= STANDING {
                host.engine.give_up(ticket, ReleaseReason::ClientGone);
            }
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

/// Only single-caller ticket benchmarks use these turns. Select separate lending variants
/// to keep refusal-block storage out of ordinary ticket timings.
pub(super) fn turn_of(run: &Run) -> Option<fn(&Host)> {
    let lends = run.block != Block::No;
    match run.ticketed {
        Ticketed::No | Ticketed::Mix | Ticketed::Queue => None,
        Ticketed::Issue if lends => Some(issue_lending),
        Ticketed::Issue => Some(issue),
        Ticketed::Turn => Some(turn),
        Ticketed::Stopped => Some(stopped),
        Ticketed::Reach => Some(reach),
        Ticketed::Full if lends => Some(full_lending),
        Ticketed::Full => Some(full),
    }
}

pub(super) fn word(run: &Run) -> String {
    let admission = match run.admission {
        Some(_) if run.ticketed == Ticketed::Issue => " admission=enforced-issue",
        Some(_) if run.ticketed == Ticketed::Turn => " admission=enforced-turn",
        Some(_) if run.ticketed == Ticketed::Stopped => " admission=enforced-stopped",
        Some(_) if run.ticketed == Ticketed::Reach => " admission=enforced-reach",
        Some(_) if run.ticketed == Ticketed::Full => " admission=enforced-full",
        Some(_) if run.ticketed == Ticketed::Mix => " admission=enforced-mix",
        Some(_) if run.ticketed == Ticketed::Queue => " admission=enforced-queue",
        Some(true) if run.enforced => " admission=enforced",
        Some(true) if run.shared => " admission=shared",
        Some(true) => " admission=held",
        Some(false) if run.elsewhere_encoders => " admission=elsewhere-encoders",
        Some(false) if run.elsewhere_pair => " admission=elsewhere-pair",
        Some(false) if run.beside => " admission=beside",
        Some(false) if run.pooled => " admission=elsewhere-asked",
        Some(false) if run.elsewhere => " admission=elsewhere",
        Some(false) if run.enforced => " admission=enforced-unheld",
        Some(false) if run.shared => " admission=shared-unheld",
        Some(false) => " admission=unheld",
        None => "",
    };
    let bands = match (run.bands, run.ages, run.first_fit) {
        (true, _, true) => " bands=3",
        (true, true, false) => " bands=2",
        (true, false, false) => " bands=1",
        (false, ..) => "",
    };
    let reserve = match run.reserve {
        0 => "",
        1 => " reserve=1",
        _ => " reserve=2",
    };
    let load_limit = match (run.admission, line(run)) {
        (Some(_), Term::Tokens) => " load limit=tokens",
        (Some(_), Term::Uncached) => " load limit=uncached",
        (Some(_), Term::Requests) if run.window => " load limit=window",
        (Some(_), Term::Requests) | (None, _) => "",
    };
    let limit = match run.limit {
        Some(Limit::Admission) => " limit=admission",
        Some(Limit::Tenant) => " limit=tenant",
        Some(Limit::NoTenant) => " limit=no-tenant",
        Some(Limit::Both) => " limit=both",
        None => "",
    };
    let mode = match (run.limit, run.limit_mode) {
        (Some(_), Mode::Enforced) => " limit_mode=enforce",
        (Some(_), Mode::Refused) => " limit_mode=refused",
        (Some(_), Mode::Counted) | (None, _) => "",
    };
    let tokens = match run.limit {
        Some(_) if !run.limit_tokens => " limit_tokens=0",
        _ => "",
    };
    let kinds = match run.limit {
        Some(_) if run.limit_kinds => " limit_kinds=1",
        _ => "",
    };
    let at = match run.limit {
        Some(_) if run.limit_elsewhere => " limit_elsewhere=1",
        _ => "",
    };
    let room = match run.ticketed {
        Ticketed::Queue => format!(" room={}", room(run)),
        _ => String::new(),
    };
    let order = match &run.order {
        Some(order) => format!(" order={order}"),
        None => String::new(),
    };
    let sizes = match run.sizes {
        0 => String::new(),
        sizes => format!(" sizes={sizes}"),
    };
    let hosts = match run.hosts {
        0 => String::new(),
        hosts => format!(" hosts={hosts}"),
    };
    let block = match run.block {
        Block::No => "",
        Block::Lent => " refusal_block=lent",
        Block::Written => " refusal_block=written",
    };
    let queues = match run.queues {
        0 => String::new(),
        queues => format!(" queues={queues}"),
    };
    let tenants = match (run.tenants, run.listed_tenants) {
        (0, 0) => String::new(),
        (tenants, 0) => format!(" tenants={tenants}"),
        (_, listed) => format!(" listed_tenants={listed} limit_named={}", run.limit_named),
    };
    format!(
        "{tenants}{admission}{room}{sizes}{bands}{order}{queues}{reserve}{load_limit}{limit}{mode}{tokens}{kinds}{at}{hosts}{block}"
    )
}
