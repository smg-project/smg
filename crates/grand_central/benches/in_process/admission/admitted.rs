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

pub(super) fn room(run: &Run) -> usize {
    run.room.max(1)
}

const STANDING: usize = 32;

const FULL: usize = 8;

const LONGEST_MS: u32 = 3_599_999;

fn standing(run: &Run) -> usize {
    if run.ticketed == Ticketed::Reach {
        STANDING
    } else {
        0
    }
}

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
        run.ticketed != Ticketed::Full
            || (run.order.is_none() && !run.bands && run.own_ceiling == 0),
        "--admission enforced-full: its one queue of the requests' band is the bench's own: no --order, --bands or --own-ceiling"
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
    let sizes = run.sizes as usize;
    assert!(
        sizes == 0 || 2 * sizes * room(run) < run.callers.max(2) * (sizes + 1),
        "--sizes: room for fewer of the largest prompt than the callers hold of the mean one: with more, most requests would pass"
    );
    assert!(
        sizes == 0 || run.own_ceiling == 0,
        "--sizes: beside no --own-ceiling: a band's part of the room for one would not hold the largest prompt"
    );
    assert!(
        run.own_ceiling == 0 || run.admission == Some(true),
        "--own-ceiling: an admission that holds the requests' band"
    );
}

pub(super) fn met(run: &Run) {
    let put_out = super::waited::stated(run).is_some();
    let limits_turn = states_tenants(run) || refuses(run);
    let makes_turn = run.ticketed != Ticketed::No || put_out || limits_turn;
    assert!(
        !makes_turn || run.cell.uses_standard_loop(),
        "--admission enforced-*, --put-out 2 and 3, --limit tenant, --limit both and \
         --limit-mode refused: a single request's cell whose callers ask the run's turn"
    );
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

pub(super) const WINDOW: (&str, &str) = ("max_running_requests", "65535");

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

const fn line(run: &Run) -> Term {
    if run.sizes == 0 {
        run.line
    } else {
        Term::Tokens
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Limit {
    Admission,
    Tenant,
    NoTenant,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Counted,
    Enforced,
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

const KINDS: &str = concat!(
    r#""output_tokens_per_minute":4000000000,"#,
    r#""uncached_tokens_per_minute":4000000000,"#,
    r#""cached_tokens_per_minute":4000000000,"#,
    r#""input_tokens_per_minute":4000000000,"#,
);

pub(super) fn states_tenants(run: &Run) -> bool {
    matches!(run.limit, Some(Limit::Tenant | Limit::Both))
}

fn charges_own_binding(run: &Run) -> bool {
    (run.admission.is_some() && !run.elsewhere) || own_rate_limit(run).is_some()
}

pub(super) fn own_rate_limit(run: &Run) -> Option<Limit> {
    run.limit.filter(|_| !run.elsewhere && !run.limit_elsewhere)
}

pub(super) fn refuses(run: &Run) -> bool {
    run.limit.is_some() && run.limit_mode == Mode::Refused
}

pub(super) fn refuses_before_pick(run: &Run) -> bool {
    refuses(run) && own_rate_limit(run).is_some_and(|limit| limit != Limit::NoTenant)
}

fn scheduler_queues(run: &Run, held: bool) -> (Vec<(i32, String)>, String) {
    let waiting = if run.ticketed.by_many() {
        (2 * run.callers).max(8)
    } else if run.ticketed == Ticketed::Full {
        FULL
    } else {
        8 + standing(run)
    };
    let most = if held {
        i32::from(run.own_ceiling == 1)
    } else {
        -1
    };
    let mut own: Vec<(i32, String)> = Vec::new();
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
    if run.ticketed == Ticketed::Full {
        own.push((0, format!(r#""size":{FULL},"timeout_ms":{LONGEST_MS}"#)));
    }
    let beside = format!(r#""size":{waiting},"timeout_ms":1000"#);
    match run.own_ceiling {
        1 => own.push((1, beside)),
        2 => own.push((-1, beside)),
        _ => {}
    }
    let lowered = match run.own_ceiling {
        1 => Some(0),
        2 => Some(-1),
        _ => None,
    };
    let percent = |last: i32| match lowered {
        Some(top) if last <= top => r#","limit_percent":75"#,
        _ => "",
    };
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
        let percent = percent(last);
        format!(r#"{{"priority":{last},"size":{waiting},"timeout_ms":1000{percent}{reach}}}"#)
    };
    let mut queues = Vec::new();
    let mut least = None;
    let needs = |(band, words): &(i32, String)| *band > 0 || words.contains("can_preempt");
    let lower = run.queues == 0 || own.first().is_some_and(needs);
    for (band, words) in &own {
        let under = least.is_some() || lower;
        if under && least.is_none_or(|least| least < *band) {
            queues.push((band - 1, stretch(band - 1)));
        }
        let percent = percent(*band);
        queues.push((*band, format!(r#"{{"priority":{band},{words}{percent}}}"#)));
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
    let cap = if own.is_empty() && over == 0 {
        String::new()
    } else {
        format!(r#""size":{waiting},"#)
    };
    (queues, cap)
}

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

pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    if run.admission.is_none() && run.limit.is_none() {
        assert_eq!(run.hosts, 0, "--hosts: beside --admission or --limit");
        return;
    }
    let own = run.other_models + usize::from(run.shadow == Shadowed::Other);
    let binding = &document.bindings[own];
    let mut written = Vec::new();
    if let Some(held) = run.admission {
        let plan = binding.plan.unwrap_or_default();
        let pools: &[&str] = if plan == PlanName::Single {
            &["single"]
        } else {
            &["prefill", "decode"]
        };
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
        if plan == PlanName::Epd && load_limited {
            let encode = r#""encode":[{"limit":1e9,"metrics":[{"name":"load.queued"}]}]"#;
            load_limits.push(encode.to_owned());
        }
        if run.shared {
            written.push(r#""share":0.5"#.to_owned());
        }
        let (queues, cap) = scheduler_queues(run, held);
        if let Some(highest) = queues
            .iter()
            .map(|(priority, _)| *priority)
            .max()
            .filter(|&highest| highest > 0)
        {
            document
                .tenants
                .entry("*".to_owned())
                .or_default()
                .max_priority = Some(highest);
        }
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
            document
                .tenants
                .insert("nobody".to_owned(), TenantSpec::default());
            other.matcher.tenant = Some("nobody".to_owned());
        } else {
            "another-model".clone_into(&mut other.matcher.model);
        }
        if let Some(ProfileNames::Sides(sides)) = &mut other.profile {
            if run.elsewhere_pair {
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
}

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

pub(super) fn counted(run: &Run, engine: &InProcess) {
    if let Some(hosts) = NonZeroU32::new(run.hosts) {
        engine.set_hosts(hosts);
        engine.sweep(Instant::now());
    }
}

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

pub(super) struct Cut(&'static [u32]);

impl PromptEntry for Cut {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

pub(super) fn cuts(run: &Run) -> &'static [Cut] {
    let sizes = run.sizes as usize;
    let step = place::PROMPT.len().checked_div(sizes).unwrap_or(0);
    let cuts = (1..=sizes).map(|parts| Cut(&place::PROMPT[..parts * step]));
    cuts.collect::<Vec<_>>().leak()
}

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

fn full(host: &Host) {
    match asked(host, None) {
        Err(Unplaced::Held(_) | Unplaced::Shed { .. }) => {}
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed, takes a ticket or is shed: {other:?}"),
    }
}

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

fn turn(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    drop(filled);
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    let placed = asked(host, Some(waits)).expect("the first ticket's turn came");
    drop(placed);
}

fn stopped(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    host.engine.give_up(waits, ReleaseReason::ClientGone);
    drop(filled);
}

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
    let own_ceiling = match run.own_ceiling {
        0 => "",
        1 => " own-ceiling=1",
        _ => " own-ceiling=2",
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
        "{tenants}{admission}{room}{sizes}{bands}{order}{queues}{own_ceiling}{load_limit}{limit}{mode}{tokens}{kinds}{at}{hosts}{block}"
    )
}
