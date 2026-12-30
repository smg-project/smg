use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;
use crate::{
    service::{
        elector::{ElectionSettings, Elector, TickOutcome},
        replication::Log,
    },
    store::{Journal, MembershipChange, Position},
};

/// The lease outlasts the settle windows of a removal on a slow host.
const SETTINGS: ElectionSettings = ElectionSettings {
    duration: Duration::from_secs(600),
    renew_period: Duration::from_secs(1),
    renew_deadline: Duration::from_secs(300),
};

#[derive(Clone, Copy, Debug)]
pub(in crate::service::controller) enum LeaseEnd {
    Released,
    /// Past its deadline at the write, and renewed before the door asks why it was refused.
    RenewedLate,
}

/// Ends the lease behind the door's last check and the store's locks, right ahead of the log.
pub(in crate::service::controller) struct EndsAhead {
    pub(in crate::service::controller) log: Arc<Log>,
    pub(in crate::service::controller) elector: Mutex<Elector>,
    armed: Mutex<Option<(usize, LeaseEnd)>>,
}

impl EndsAhead {
    /// Leads term 1.
    pub(in crate::service::controller) fn of(log: Arc<Log>, identity: &str) -> Arc<Self> {
        let mut elector = Elector::alone(identity, SETTINGS).expect("the settings are in order");
        elector.lead_at(Instant::now());
        Arc::new(Self {
            log,
            elector: Mutex::new(elector),
            armed: Mutex::new(None),
        })
    }

    /// `ahead` writes land before the one that the lease ends ahead of.
    pub(in crate::service::controller) fn arm(&self, ahead: usize, end: LeaseEnd) {
        *self.armed.lock() = Some((ahead, end));
    }

    pub(in crate::service::controller) fn met(&self) -> bool {
        self.armed.lock().is_none()
    }

    fn renews(&self, at: Instant) {
        let renewed = self.elector.lock().tick(at).expect("a renewal");
        assert_eq!(renewed, TickOutcome::Renewed { term: 1 });
    }

    fn write(&self, write: impl FnOnce() -> bool) -> bool {
        let end = match &mut *self.armed.lock() {
            Some((ahead, _)) if *ahead > 0 => {
                *ahead -= 1;
                None
            }
            armed => armed.take().map(|(_, end)| end),
        };
        match end {
            None => write(),
            Some(LeaseEnd::Released) => {
                assert!(self.elector.lock().release().expect("the lease is held"));
                write()
            }
            Some(LeaseEnd::RenewedLate) => {
                self.renews(Instant::now() - SETTINGS.renew_deadline - SETTINGS.renew_period);
                let wrote = write();
                self.renews(Instant::now());
                wrote
            }
        }
    }
}

impl Journal for EndsAhead {
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        self.write(|| self.log.member(at, term, epoch, change, row, left))
    }

    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool {
        self.write(|| {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        })
    }

    fn generation(&self, at: Option<Position>, generation: u64) {
        self.log.generation(at, generation);
    }

    fn term_rose(&self, term: u64) {
        self.log.term_rose(term);
    }

    fn term_followed(&self, at: Position) {
        self.log.term_followed(at);
    }

    fn head(&self) -> Position {
        self.log.head()
    }

    fn followed(&self) -> Option<u64> {
        self.log.followed()
    }

    fn restart(&self, at: Position) -> bool {
        Journal::restart(self.log.as_ref(), at)
    }
}
