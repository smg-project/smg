//! `WatchRegime`: the overload word of each model and zone, told to an
//! autoscaler at an interval (design 5.2).
//!
//! A frame is one pair, a model and a zone, as this leader holds it: the
//! word, and the numbers beside it. The word counts the overload verdicts
//! that stand over the pair's counted members: the workers that pass the
//! test a decision makes of a row before the overload veto
//! ([`Health::routable_ignoring_overload`](crate::engine::view::Health::routable_ignoring_overload)).
//! The veto refuses none of them, some of them, or every one. The word
//! reads no window and no queue, so it turns where the decisions turn: a
//! decision over a pool whose every usable worker is refused sheds or lifts
//! the veto. A pair holds a model's workers of every role.
//!
//! One tick is one pass ([`read`]) over the load monitor's snapshot as a
//! deciding thread holds it and over every worker object, once, in the
//! holder's turn. An object is read as a decision reads it
//! ([`records::object_stated`]) and its report as a record states it
//! ([`load_row`]). No decision waits for a pass: it holds the objects as
//! a decision's own read holds them, shared, and it writes nothing. It
//! copies no card of a worker: a model's id is copied where a pair is
//! made.
//!
//! A stream holds one tick's frames at most: a tick that falls due while
//! its reader has not taken the last one's frames is skipped. It ends
//! `ABORTED` where its replica no longer leads the term its open read. A
//! principal holds [`STREAMS_MAX`] streams, and a stream's place goes back
//! where the transport lets the stream go, whatever ended it.

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
    vec,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::load::state::LoadSnapshot;
use tokio::{
    task::unconstrained,
    time::{interval, Interval, MissedTickBehavior},
};
use tonic::{codegen::tokio_stream::Stream, Status};
use tracing::{info, warn};

use super::{
    super::{principal::Principal, service::Shared},
    watch_workers::WATCHES_MAX,
    worker_wire,
};
use crate::{
    engine::{
        records,
        view::{LoadRow, SignalSource},
    },
    load::load_row_for_ranks,
    service::proto::{self, OverloadRegime},
    store::GatewayId,
    worker_host::{Members, Objects},
};

/// The streams one principal holds open at a replica: a watch's number.
pub(crate) const STREAMS_MAX: usize = WATCHES_MAX;

/// The longest interval a stream asks for.
const INTERVAL_MAX: Duration = Duration::from_secs(60);

/// The stream's last word.
const LOST: &str = "this replica no longer leads under the WatchRegime stream's term";

/// The interval a stream that asks for none is told at, and the shortest
/// any stream is given: the load monitor's, one second at the least. Under
/// a monitor that polls by the second or slower the reports move no
/// faster. One that polls faster than the second brings reports faster
/// than a stream is told: a stream's pace stays a second at the least.
fn least(poll: Duration) -> Duration {
    poll.max(Duration::from_secs(1))
}

/// What `request` asks for, or the refusal of a field by its name: its
/// models in order, none for every model that holds a worker, and the
/// interval its frames leave at. The models are held to a watch's bounds,
/// and a model is named once. No interval is the shortest one, `least`,
/// and a shorter one is raised to it.
fn asked(
    request: &proto::RegimeRequest,
    least: Duration,
) -> Result<(Vec<String>, Duration), Status> {
    worker_wire::watched(&request.models).map_err(|refused| {
        Status::invalid_argument(format!("{}: {}", refused.path, refused.why))
    })?;
    let mut models = request.models.clone();
    models.sort_unstable();
    models.dedup();
    if models.len() != request.models.len() {
        return Err(Status::invalid_argument("models: a model id is named once"));
    }
    let every = Duration::from_millis(u64::from(request.interval_ms));
    if every > INTERVAL_MAX {
        return Err(Status::invalid_argument(format!(
            "interval_ms: a stream is told every {} ms at the longest",
            INTERVAL_MAX.as_millis()
        )));
    }
    Ok((models, every.max(least)))
}

/// Who holds a stream open: each principal, with how many. It holds two
/// bounds, and a peer sets neither: [`STREAMS_MAX`] streams a principal,
/// and the rows it was built for. It is a table of a watch's shape and not
/// the watch's own: that one lets its feed's kept rows go at its last seat.
#[derive(Debug)]
pub(crate) struct Seats {
    /// A principal's open streams, under the key a `Session` seats it by.
    /// No row stands at zero.
    held: Mutex<FxHashMap<GatewayId, usize>>,
    /// The ceiling of rows.
    principals: usize,
    /// The shortest interval a stream is given ([`least`]).
    least: Duration,
}

impl Seats {
    /// A table of at most `principals` rows, whose streams are told every
    /// second at the fastest until the bind states the load monitor's
    /// interval.
    pub(crate) fn new(principals: usize) -> Self {
        Self {
            held: Mutex::new(FxHashMap::default()),
            principals,
            least: least(Duration::ZERO),
        }
    }

    /// The load monitor polls every `poll`: the table's streams are told
    /// no faster from here on ([`least`]).
    pub(crate) fn polled_every(&mut self, poll: Duration) {
        self.least = least(poll);
    }

    /// What `request` asks for under the table's shortest interval, or the
    /// refusal of a field by its name ([`asked`]).
    fn asked(&self, request: &proto::RegimeRequest) -> Result<(Vec<String>, Duration), Status> {
        asked(request, self.least)
    }

    /// A seat for one more stream of `by`, or the refusal by name. The
    /// table has no gauge: the refusal and its line are its signal.
    fn seat(&self, by: &Principal) -> Result<GatewayId, Status> {
        let of = by.gateway();
        let mut held = self.held.lock();
        let open = held.get(&of).copied().unwrap_or(0);
        let why = if open >= STREAMS_MAX {
            format!("this principal holds its ceiling of {STREAMS_MAX} open WatchRegime streams: end one, then ask again")
        } else if open == 0 && held.len() >= self.principals {
            format!(
                "this replica holds its ceiling of {} principals with a WatchRegime stream: ask again later",
                self.principals
            )
        } else {
            held.insert(of, open + 1);
            return Ok(of);
        };
        warn!(refused = %by.subject, %why, "a regime stream past a ceiling of its table: refused");
        Err(Status::resource_exhausted(why))
    }

    /// Gives one seat of `of` back.
    fn left(&self, of: GatewayId) {
        let mut held = self.held.lock();
        match held.get_mut(&of) {
            Some(open) if *open > 1 => *open -= 1,
            _ => {
                held.remove(&of);
            }
        }
    }
}

/// One pair's sums over its counted members. Each sum stops at its
/// field's width.
#[derive(Default)]
struct Pair {
    counted: u32,
    /// The counted members the overload veto refuses.
    refused: u32,
    queued: u32,
    in_flight: u32,
    /// The free places and the windows of the counted members whose report
    /// states a window.
    free: u64,
    window: u64,
    /// The ages of the counted members' reports, in milliseconds.
    ages: Vec<u32>,
}

impl Pair {
    /// Counts one member: whether the overload veto refuses it, the
    /// requests this controller decided onto it that have not ended, and
    /// its report as a record states it with the report's age, where the
    /// monitor holds one.
    fn count(&mut self, overloaded: bool, in_flight: u32, report: Option<&(LoadRow, u32)>) {
        self.counted = self.counted.saturating_add(1);
        self.refused = self.refused.saturating_add(u32::from(overloaded));
        self.in_flight = self.in_flight.saturating_add(in_flight);
        let Some((row, age)) = report else {
            return;
        };
        self.queued = self.queued.saturating_add(row.queued);
        if row.max_running > 0 {
            self.window = self.window.saturating_add(u64::from(row.max_running));
            let free = row.max_running.saturating_sub(row.running);
            self.free = self.free.saturating_add(u64::from(free));
        }
        self.ages.push(*age);
    }

    /// The pair's frame. Every counted member refused, or none counted,
    /// is saturated. The median of an even count of reports is the lower
    /// of the two in the middle. The headroom is zero where no counted
    /// member's report states a window: capacity unknown.
    fn frame(mut self, model: String, zone: String, generation: u64) -> proto::Regime {
        let regime = if self.refused == self.counted {
            OverloadRegime::Saturated
        } else if self.refused == 0 {
            OverloadRegime::None
        } else {
            OverloadRegime::Partial
        };
        self.ages.sort_unstable();
        let middle = self.ages.len().saturating_sub(1) / 2;
        let headroom = if self.window == 0 {
            0.0
        } else {
            (self.free as f64 / self.window as f64) as f32
        };
        proto::Regime {
            model_group: model,
            zone,
            regime: regime as i32,
            queued: self.queued,
            in_flight: self.in_flight,
            median_report_age_ms: self.ages.get(middle).copied().unwrap_or(0),
            headroom,
            healthy_workers: self.counted,
            generation,
        }
    }
}

/// One tick's frames at `now`, by model and then by zone: a frame each
/// pair of a model of `models` and a zone that holds a worker, and one
/// frame of no zone for a model of `models` that holds none. `models` is
/// sorted, and none is every model that holds a worker. `loads` is the
/// load monitor's snapshot and `generation` the standing generation's
/// number.
///
/// A worker is counted where its object passes the test a decision makes
/// of a row before the overload veto. One with no report is counted, and
/// adds to no sum of the reports. A worker is a member of the pairs of the
/// models the registry lists it under
/// ([`worker_model_ids`](smg_worker::registry::worker_model_ids)): each
/// model once, however often its registration states it, and the
/// registry's own id for a worker that names none. Its cards are read in
/// place.
pub(crate) fn read(
    objects: &Objects<Members>,
    loads: &LoadSnapshot,
    models: &[String],
    generation: u64,
    now: Instant,
) -> Vec<proto::Regime> {
    // A model's pairs by zone, behind the place in the pass of the worker
    // that was its member last.
    let mut pairs: BTreeMap<String, (u32, BTreeMap<String, Pair>)> = BTreeMap::new();
    for model in models {
        pairs.entry(model.clone()).or_default();
    }
    let mut nth = 0;
    objects.each_zoned(|worker, zone| {
        nth += 1;
        let (health, in_flight) = records::object_stated(worker);
        // A counted worker's report, where the monitor holds one: no
        // value at all for a worker that is not counted.
        let counted = health.routable_ignoring_overload().then(|| {
            let report = loads.report_or_kept(worker.url());
            report.map(|(report, sampled_at)| {
                let role = records::stated_role(&worker.metadata().spec);
                let ranks = records::stated_ranks(&worker.metadata().spec);
                let row = load_row_for_ranks(
                    report,
                    role,
                    ranks,
                    sampled_at,
                    sampled_at,
                    SignalSource::Poll,
                );
                let age = now.saturating_duration_since(sampled_at).as_millis();
                (row, u32::try_from(age).unwrap_or(u32::MAX))
            })
        });
        let zone = zone.unwrap_or_default();
        // The worker as a member of `model`: once, so a model it states
        // again finds the worker's own place and is passed. A key is
        // copied where its model or its zone is new.
        let mut member = |model: &str| {
            let (last, zones) = match pairs.get_mut(model) {
                Some(held) => held,
                None if models.is_empty() => pairs.entry(model.to_owned()).or_default(),
                None => return,
            };
            if std::mem::replace(last, nth) == nth {
                return;
            }
            if !zones.contains_key(zone) {
                zones.insert(zone.to_owned(), Pair::default());
            }
            if let (Some(pair), Some(report)) = (zones.get_mut(zone), &counted) {
                pair.count(health.overloaded, in_flight, report.as_ref());
            }
        };
        // The models the registry lists the worker under: its cards, read
        // in place, and the registry's own id for a worker that states
        // none.
        let mut stated = false;
        worker.any_model(&mut |card| {
            stated = true;
            member(&card.id);
            false
        });
        if !stated {
            member(worker.model_id());
        }
    });
    let mut frames = Vec::new();
    for (model, (_, zones)) in pairs {
        if zones.is_empty() {
            frames.push(Pair::default().frame(model, String::new(), generation));
            continue;
        }
        for (zone, pair) in zones {
            frames.push(pair.frame(model.clone(), zone, generation));
        }
    }
    frames
}

/// Wakes a sleeping stream at the role's word that its replica does not
/// lead. Resolved, it is the stream's end.
type Wake = Pin<Box<dyn Future<Output = ()> + Send>>;

/// One open `WatchRegime` stream: a tick's frames at its interval, until
/// its replica no longer leads the term its open read.
pub(crate) struct Regimes {
    shared: Arc<Shared>,
    /// The principal the stream's seat is held for.
    of: GatewayId,
    /// The term the open read.
    term: u64,
    models: Vec<String>,
    ticks: Interval,
    lost: Wake,
    /// The frames of the last tick the reader has not taken.
    frames: vec::IntoIter<proto::Regime>,
    ended: bool,
}

/// Opens a stream for `by`, admitted under `term`, as `request` asks. One
/// line at info says the open, as a membership write's line says a write:
/// no frame says one.
///
/// # Errors
///
/// The refusal of a field by its name, or of a stream past a ceiling of the
/// table.
pub(crate) fn open(
    shared: &Arc<Shared>,
    term: u64,
    by: &Principal,
    request: &proto::RegimeRequest,
) -> Result<Regimes, Status> {
    let (models, every) = shared.regimes.asked(request)?;
    let of = shared.regimes.seat(by)?;
    info!(
        call = "WatchRegime",
        by = %by.subject,
        term,
        interval_ms = u64::try_from(every.as_millis()).unwrap_or(u64::MAX),
        models = models.len(),
        "a regime stream opens"
    );
    // The role's word as it stands at the open is seen: the stream ends at
    // a word told from here on that this replica does not lead.
    let mut role = shared.role.clone();
    role.mark_unchanged();
    let lost = Box::pin(unconstrained(async move {
        while role.changed().await.is_ok() {
            if role.borrow_and_update().is_none() {
                break;
            }
        }
    }));
    // The first tick is due at once. A tick that falls due while the
    // reader has not come back is skipped.
    let mut ticks = interval(every);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    Ok(Regimes {
        shared: Arc::clone(shared),
        of,
        term,
        models,
        ticks,
        lost,
        frames: Vec::new().into_iter(),
        ended: false,
    })
}

impl Stream for Regimes {
    type Item = Result<proto::Regime, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.ended {
            return Poll::Ready(None);
        }
        loop {
            if let Some(frame) = this.frames.next() {
                return Poll::Ready(Some(Ok(frame)));
            }
            // The word that this replica does not lead ends the stream
            // between two ticks. The fence is read at each tick, before
            // the rows. Either is the stream's last word: the next poll
            // ends it.
            let lost = this.lost.as_mut().poll(cx).is_ready();
            if !lost && this.ticks.poll_tick(cx).is_pending() {
                return Poll::Pending;
            }
            let now = Instant::now();
            if lost || this.shared.leading(now) != Some(this.term) {
                this.ended = true;
                return Poll::Ready(Some(Err(Status::aborted(LOST))));
            }
            let generation = this.shared.generations.generation();
            let frames = this.shared.regimes(&this.models, generation, now);
            this.frames = frames.into_iter();
        }
    }
}

impl Drop for Regimes {
    fn drop(&mut self) {
        self.shared.regimes.left(self.of);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/watch_regime/tests.rs"]
mod tests;
