use std::{ops::RangeInclusive, time::Duration};

use smg_grand_central::service::elector::ElectionSettings;

use super::Replication;
use crate::load::REQUEST_WAIT;

pub const LIMIT: usize = 4;
const HELD: usize = 2000;

/// A loopback poll can beat a dispatched request to its worker.
const SEND_LAG_MS: u32 = 50;

pub fn spec_text() -> String {
    let timeout_ms = REQUEST_WAIT.as_millis();
    format!(
        r#"apiVersion: smg.policy/v1
explain: {{ sample: 1 }}
profiles:
  default:
    filter: [healthy, has-capacity]
    score: [least-load]
    pick: best
    sent_report_delay_ms: {SEND_LAG_MS}
admissions:
  gate:
    load_limits:
      single:
        - limit: {LIMIT}
          metrics: [{{ name: load.running }}, {{ name: sent.requests }}]
    scheduler:
      retry_after_s: {{ min: 1, max: 5 }}
      queues:
        - size: {HELD}
          timeout_ms: {timeout_ms}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
"#
    )
}

/// The standby first sees the last renewal up to one renew period after
/// the kill (#11743). Only a follower out of sync then waits two more (#11570).
pub fn leads_between(
    lease: ElectionSettings,
    took_unsynced: bool,
    renewal_age: Duration,
) -> Result<RangeInclusive<Duration>, &'static str> {
    let remaining = lease
        .duration
        .checked_sub(renewal_age)
        .filter(|left| !left.is_zero())
        .ok_or("the lease expired before the kill")?;
    let extra = if took_unsynced {
        lease.renew_period * UNSYNCED_EXTRA_PERIODS
    } else {
        Duration::ZERO
    };
    Ok(remaining + extra..=lease.duration + lease.renew_period + extra)
}

const UNSYNCED_EXTRA_PERIODS: u32 = 2;
const SYNC_ATTEMPTS: u32 = 3;

#[derive(Debug, Eq, PartialEq)]
pub enum Takeover {
    Confirmed,
    Retry,
}

pub fn check_takeover(
    lease: ElectionSettings,
    replication: Replication,
    took_unsynced: bool,
    renewal_age: Duration,
    acquisition_to_log: RangeInclusive<Duration>,
    attempt: u32,
) -> Result<(Duration, Takeover), String> {
    let bounds = leads_between(lease, took_unsynced, renewal_age)?;
    if acquisition_to_log.is_empty()
        || !bounds.contains(acquisition_to_log.start())
        || !bounds.contains(acquisition_to_log.end())
    {
        return Err(format!(
            "the standby must lead within {bounds:?} after the kill, acquisition to leading log {acquisition_to_log:?}"
        ));
    }
    let outcome = match (replication, took_unsynced) {
        (Replication::Off, true) => {
            return Err("a replica with replication off waited for sync".to_owned())
        }
        (Replication::Refused, false) => {
            return Err("the refused follower did not wait for sync".to_owned())
        }
        (Replication::Copying, true) if attempt < SYNC_ATTEMPTS => Takeover::Retry,
        (Replication::Copying, true) => {
            return Err(format!("no synced takeover in {attempt} attempts"))
        }
        (Replication::Copying | Replication::Off, false) | (Replication::Refused, true) => {
            Takeover::Confirmed
        }
    };
    Ok((*bounds.end(), outcome))
}
