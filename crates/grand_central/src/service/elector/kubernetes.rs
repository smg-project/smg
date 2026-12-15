//! One `coordination.k8s.io/v1` Lease per election. The server checks the resource version
//! on replacement. Acquiring an existing Lease requires the version observed because a
//! reset can restore an identical record. Renewals and releases may retry after metadata
//! changes if the record still matches.
//!
//! The spec stores wall times to the microsecond. After the first acquisition, a new
//! `acquireTime` on a held record increments `leaseTransitions` even for the same holder.
//! Renewals and releases keep the count. A release clears `holderIdentity` and records
//! the acquisition in an annotation. The first write of a held record rejects a lease
//! duration that is not a whole number of seconds.

use std::{borrow::Cow, collections::BTreeMap, fmt, io};

use k8s_openapi::{
    api::coordination::v1::{Lease, LeaseSpec},
    apimachinery::pkg::apis::meta::v1::{MicroTime, ObjectMeta},
    jiff::Timestamp,
};
use kube::{api::PostParams, Api, Client};
use tokio::runtime::Handle;

use super::{ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord};

/// The annotation on the `Lease` object that carries the fencing term.
pub const TERM_ANNOTATION: &str = "smg.policy/term";
const RELEASE_ANNOTATION: &str = "smg.policy/released-by";

const MOVES_UNDER_AN_UNCHANGED_RECORD: usize = 3;

const CONFLICT: u16 = 409;
const NOT_FOUND: u16 = 404;

/// Run the elector on a dedicated thread, never a runtime worker. Lease I/O blocks it.
/// Build the client inside the multi-thread runtime that owns the handle. On a
/// current-thread runtime, `Handle::block_on` needs another thread to drive I/O.
/// A read timeout at or below the renew deadline bounds stalled reads. The fence expires
/// independently. Disable the default retry in the client's `Config` or a try-later
/// response can delay a call for the interval the server specifies.
pub struct KubernetesLease {
    api: Api<Lease>,
    namespace: String,
    name: String,
    handle: Handle,
    /// The last read or write response supplies the next write's
    /// resource version and metadata.
    seen: Option<Lease>,
}

impl fmt::Debug for KubernetesLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KubernetesLease")
            .field("namespace", &self.namespace)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl KubernetesLease {
    pub fn new(client: Client, namespace: &str, name: &str, handle: Handle) -> Self {
        Self {
            api: Api::namespaced(client, namespace),
            namespace: namespace.to_string(),
            name: name.to_string(),
            handle,
            seen: None,
        }
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    fn fetch(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        let object = self
            .handle
            .block_on(self.api.get_opt(&self.name))
            .map_err(|err| self.io(err))?;
        let record = object
            .as_ref()
            .map(|object| self.record_of(object))
            .transpose()?;
        self.seen = object;
        Ok(record)
    }

    fn annotate(&self, metadata: &mut ObjectMeta, record: &LeaseRecord) -> Result<(), ElectError> {
        let annotations = metadata.annotations.get_or_insert_with(BTreeMap::new);
        annotations.insert(TERM_ANNOTATION.to_string(), record.term.to_string());
        if let Some((holder, term)) = &record.released_by {
            let value = serde_json::to_string(&(record.acquired_at_micros, holder, term))
                .map_err(|err| self.malformed(err.to_string()))?;
            annotations.insert(RELEASE_ANNOTATION.to_string(), value);
        } else {
            annotations.remove(RELEASE_ANNOTATION);
        }
        Ok(())
    }

    fn create(&mut self, record: &LeaseRecord) -> Result<ConditionalWriteOutcome, ElectError> {
        let mut object = Lease {
            metadata: ObjectMeta {
                name: Some(self.name.clone()),
                namespace: Some(self.namespace.clone()),
                ..ObjectMeta::default()
            },
            spec: Some(spec_of(record, LeaseSpec::default())?),
        };
        self.annotate(&mut object.metadata, record)?;
        match self
            .handle
            .block_on(self.api.create(&PostParams::default(), &object))
        {
            Ok(stored) => {
                self.seen = Some(stored);
                Ok(ConditionalWriteOutcome::Done)
            }
            Err(err) if status_code(&err) == Some(CONFLICT) => Ok(ConditionalWriteOutcome::Moved),
            Err(err) => Err(self.io(err)),
        }
    }

    /// `None` means the object changed version or disappeared since `seen`.
    fn replace(&self, seen: &Lease, record: &LeaseRecord) -> Result<Option<Lease>, ElectError> {
        let mut object = seen.clone();
        self.annotate(&mut object.metadata, record)?;
        object.spec = Some(spec_of(record, seen.spec.clone().unwrap_or_default())?);
        match self.handle.block_on(
            self.api
                .replace(&self.name, &PostParams::default(), &object),
        ) {
            Ok(stored) => Ok(Some(stored)),
            Err(err) if matches!(status_code(&err), Some(CONFLICT | NOT_FOUND)) => Ok(None),
            Err(err) => Err(self.io(err)),
        }
    }

    fn record_of(&self, object: &Lease) -> Result<LeaseRecord, ElectError> {
        let spec = object.spec.as_ref();
        let annotation = |key: &str| object.metadata.annotations.as_ref()?.get(key);
        let term = match annotation(TERM_ANNOTATION) {
            None => 0,
            Some(text) => text.parse().map_err(|err| {
                self.malformed(format!("the {TERM_ANNOTATION} annotation {text:?}: {err}"))
            })?,
        };
        let acquired_at_micros = micros_of(spec.and_then(|spec| spec.acquire_time.as_ref()))
            .map_err(|detail| self.malformed(detail))?;
        let released_by = match annotation(RELEASE_ANNOTATION) {
            None => None,
            Some(text) => {
                // Older writers preserve unknown annotations across acquisitions.
                let (stamp, holder, term): (u64, String, u64) = serde_json::from_str(text)
                    .map_err(|err| {
                        self.malformed(format!("the {RELEASE_ANNOTATION} annotation: {err}"))
                    })?;
                (stamp == acquired_at_micros).then_some((holder, term))
            }
        };
        let seconds = spec
            .and_then(|spec| spec.lease_duration_seconds)
            .unwrap_or(0);
        let duration_ms = u64::try_from(seconds)
            .map_err(|_| self.malformed(format!("leaseDurationSeconds {seconds}")))?
            .saturating_mul(1_000);
        Ok(LeaseRecord {
            holder: spec
                .and_then(|spec| spec.holder_identity.clone())
                .unwrap_or_default(),
            term,
            acquired_at_micros,
            renewed_at_micros: micros_of(spec.and_then(|spec| spec.renew_time.as_ref()))
                .map_err(|detail| self.malformed(detail))?,
            duration_ms,
            released_by,
        })
    }

    fn io(&self, err: kube::Error) -> ElectError {
        ElectError::Io {
            place: self.place(),
            source: io::Error::other(err),
        }
    }

    fn malformed(&self, detail: String) -> ElectError {
        ElectError::Malformed {
            place: self.place(),
            detail,
        }
    }
}

impl LeaseBackend for KubernetesLease {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.fetch()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let Some(expected) = expected else {
            return match self.seen {
                None => self.create(record),
                Some(_) => Ok(ConditionalWriteOutcome::Moved),
            };
        };
        // A term raise can follow a release before the elector reads its rounded wait.
        let mut expected = Cow::Borrowed(expected);
        if expected.is_released() && !expected.duration_ms.is_multiple_of(1_000) {
            expected.to_mut().duration_ms =
                release_seconds(expected.duration_ms).saturating_mul(1_000);
        }
        for _ in 0..MOVES_UNDER_AN_UNCHANGED_RECORD {
            let Some(seen) = self.seen.clone() else {
                return Ok(ConditionalWriteOutcome::Moved);
            };
            if self.record_of(&seen)? != *expected {
                return Ok(ConditionalWriteOutcome::Moved);
            }
            match self.replace(&seen, record)? {
                Some(stored) => {
                    self.seen = Some(stored);
                    return Ok(ConditionalWriteOutcome::Done);
                }
                None if !record.is_released() && record.term != expected.term => {
                    return Ok(ConditionalWriteOutcome::Moved);
                }
                None => {
                    self.fetch()?;
                }
            }
        }
        Err(ElectError::Io {
            place: self.place(),
            source: io::Error::other(
                "the Lease object's metadata keeps moving under an unchanged record",
            ),
        })
    }

    fn place(&self) -> String {
        format!("{}/{}", self.namespace, self.name)
    }
}

fn release_seconds(duration_ms: u64) -> u64 {
    duration_ms.div_ceil(1_000)
}

/// Preserve unrelated spec fields such as the preferred holder and strategy.
fn spec_of(record: &LeaseRecord, base: LeaseSpec) -> Result<LeaseSpec, ElectError> {
    // A release rounds up to cover the wait still owed. A holder's duration is a setting.
    let whole = if record.is_released() {
        release_seconds(record.duration_ms)
    } else if record.duration_ms.is_multiple_of(1_000) {
        record.duration_ms / 1_000
    } else {
        return Err(ElectError::Settings(
            "the duration must be whole seconds for a Kubernetes Lease",
        ));
    };
    let seconds = i32::try_from(whole)
        .map_err(|_| ElectError::Settings("the duration must fit the Lease's seconds"))?;
    let acquire_time = micro_time(record.acquired_at_micros).map_err(ElectError::Settings)?;
    let transition =
        !record.is_released() && base.acquire_time.is_some() && base.acquire_time != acquire_time;
    let transitions = base.lease_transitions.unwrap_or_default();
    Ok(LeaseSpec {
        holder_identity: (!record.holder.is_empty()).then(|| record.holder.clone()),
        lease_duration_seconds: (seconds != 0).then_some(seconds),
        acquire_time,
        renew_time: micro_time(record.renewed_at_micros).map_err(ElectError::Settings)?,
        lease_transitions: Some(transitions.saturating_add(i32::from(transition))),
        ..base
    })
}

/// Microseconds since the Unix epoch of a `MicroTime`; `0` for none.
fn micros_of(time: Option<&MicroTime>) -> Result<u64, String> {
    match time {
        None => Ok(0),
        Some(MicroTime(stamp)) => u64::try_from(stamp.as_microsecond())
            .map_err(|_| format!("the timestamp {stamp} is before the epoch")),
    }
}

fn micro_time(micros: u64) -> Result<Option<MicroTime>, &'static str> {
    if micros == 0 {
        return Ok(None);
    }
    i64::try_from(micros)
        .ok()
        .and_then(|micros| Timestamp::from_microsecond(micros).ok())
        .map(|stamp| Some(MicroTime(stamp)))
        .ok_or("the record's timestamp is past the Lease's range")
}

fn status_code(err: &kube::Error) -> Option<u16> {
    match err {
        kube::Error::Api(status) => Some(status.code),
        _ => None,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/elector/kubernetes/tests.rs"]
pub(in crate::service::elector) mod tests;
