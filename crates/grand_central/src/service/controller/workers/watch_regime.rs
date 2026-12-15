//! `WatchRegime` reports the leader's overload verdicts to autoscalers by model and zone,
//! across all roles. [`read`] counts workers that pass the decision's test before the overload
//! veto ([`routable_ignoring_overload`](crate::engine::view::Health::routable_ignoring_overload)).
//!
//! The regime counts vetoes without reading queue lengths or running windows.
//! When the veto excludes every usable worker in a decision's pool, the decision
//! sheds or lifts the veto.
//!
//! A stream buffers at most one tick's frames. The first tick is immediate. Slow readers
//! skip missed ticks. The transport releases the principal's seat when it drops the
//! stream, however the stream ended.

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
    load::load_row,
    service::proto::{self, OverloadRegime},
    store::GatewayId,
    worker_host::{Members, Objects},
};

pub(crate) const STREAMS_MAX: usize = WATCHES_MAX;

const INTERVAL_MAX: Duration = Duration::from_secs(60);

const LOST: &str = "this replica no longer leads under the WatchRegime stream's term";

/// Use the load monitor's poll interval as both default and minimum,
/// with a one-second floor even for faster polls.
fn least(poll: Duration) -> Duration {
    poll.max(Duration::from_secs(1))
}

/// Apply the watch's model bounds and reject duplicate ids. An omitted or shorter
/// interval uses `least`. The upper bound applies to the requested interval.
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

/// The replica sets both limits, the principal count and [`STREAMS_MAX`] streams per
/// principal. Keep seats separate from worker watches, which release retained feed
/// rows when their last seat goes away.
#[derive(Debug)]
pub(crate) struct Seats {
    /// Use the session's gateway key. Keep no zero counts.
    held: Mutex<FxHashMap<GatewayId, usize>>,
    principals: usize,
    least: Duration,
}

impl Seats {
    /// Until bind supplies the monitor interval, streams run at most once per second.
    pub(crate) fn new(principals: usize) -> Self {
        Self {
            held: Mutex::new(FxHashMap::default()),
            principals,
            least: least(Duration::ZERO),
        }
    }

    pub(crate) fn polled_every(&mut self, poll: Duration) {
        self.least = least(poll);
    }

    fn asked(&self, request: &proto::RegimeRequest) -> Result<(Vec<String>, Duration), Status> {
        asked(request, self.least)
    }

    /// The table has no gauge. A refusal and its log line signal a limit was reached.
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

/// Sums over counted members saturate at each field's width.
#[derive(Default)]
struct Pair {
    counted: u32,
    refused: u32,
    queued: u32,
    in_flight: u32,
    /// Only reports with a running window contribute to `free` and `window`.
    free: u64,
    window: u64,
    /// The ages of the counted members' reports, in milliseconds.
    ages: Vec<u32>,
}

impl Pair {
    /// Count the overload veto and this controller's in-flight requests
    /// even when the monitor has no report for the member.
    fn count(&mut self, overloaded: bool, in_flight: u32, report: Option<&LoadRow>) {
        self.counted = self.counted.saturating_add(1);
        self.refused = self.refused.saturating_add(u32::from(overloaded));
        self.in_flight = self.in_flight.saturating_add(in_flight);
        let Some(row) = report else {
            return;
        };
        self.queued = self.queued.saturating_add(row.queued);
        if row.max_running > 0 {
            self.window = self.window.saturating_add(u64::from(row.max_running));
            let free = row.max_running.saturating_sub(row.running);
            self.free = self.free.saturating_add(u64::from(free));
        }
        self.ages.push(row.report_age_ms);
    }

    /// Saturated means all counted workers were refused, including the empty case.
    /// Use the lower median report age. If no counted member reports a window,
    /// capacity is unknown and headroom is zero.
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

/// One tick in model then zone order, using a single load snapshot and the active
/// `generation`. Pass sorted `models` or an empty slice for all models with workers.
/// Each selected model gets one frame per zone with a worker for that model, or
/// one empty-zone frame if it has no workers.
///
/// Match [`worker_model_ids`](smg_worker::registry::worker_model_ids) without copying cards.
/// Use each distinct model id a worker advertises, or `worker.model_id()` if it lists none.
/// Read each object once as decisions do and interpret reports as records do.
/// The pass takes shared read access in the holder's turn and writes nothing,
/// so decisions need not wait.
pub(crate) fn read(
    objects: &Objects<Members>,
    loads: &LoadSnapshot,
    models: &[String],
    generation: u64,
    now: Instant,
) -> Vec<proto::Regime> {
    // The last worker index per model catches repeated model ids on one worker.
    let mut pairs: BTreeMap<String, (u32, BTreeMap<String, Pair>)> = BTreeMap::new();
    for model in models {
        pairs.entry(model.clone()).or_default();
    }
    let mut nth = 0;
    objects.each_zoned(|worker, zone| {
        nth += 1;
        let (health, in_flight) = records::object_stated(worker);
        // Outer `None` excludes the worker from counts. Inner `None` counts it without report data.
        let counted = health.routable_ignoring_overload().then(|| {
            let report = loads.report_or_kept(worker.url());
            report.map(|(report, sampled_at)| {
                let role = records::stated_role(&worker.metadata().spec);
                load_row(report, role, now, sampled_at, SignalSource::Poll)
            })
        });
        let zone = zone.unwrap_or_default();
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

type Wake = Pin<Box<dyn Future<Output = ()> + Send>>;

pub(crate) struct Regimes {
    shared: Arc<Shared>,
    of: GatewayId,
    term: u64,
    models: Vec<String>,
    ticks: Interval,
    lost: Wake,
    frames: vec::IntoIter<proto::Regime>,
    ended: bool,
}

/// Open for `by` under the term that admitted the request. Log once at info on
/// open, never per frame.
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
    // Mark the initial role seen. A later notice that this replica no longer leads ends the stream.
    let mut role = shared.role.clone();
    role.mark_unchanged();
    let lost = Box::pin(unconstrained(async move {
        while role.changed().await.is_ok() {
            if role.borrow_and_update().is_none() {
                break;
            }
        }
    }));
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
            // Drain buffered frames first. A loss of leadership can wake the stream
            // between ticks. Check the opening term at the fence before reading rows
            // on each tick. Either loss yields one ABORTED error, then the stream ends.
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
