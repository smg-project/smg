use std::sync::Arc;

use smg_worker::identity::basic::WorkerLoadGuard;

use super::{
    placement::{CountAtSend, Placed, RequestEnd, Unsent},
    prefill_admission::PrefillReservation,
};

/// The Prefill load one client request holds from its selection until its prefill is sent, when
/// `sent` turns it into a [`PrefillLoadGuard`].
#[must_use = "the load is sent where the prefill goes out, or dropped where it never does"]
pub struct PrefillAhead {
    /// The worker's count and, with admission, its slot. Released first.
    pub(super) load: PrefillLoadGuard,
    pub(super) unsent: Option<Unsent>,
    pub(super) count: CountAtSend,
}

impl PrefillAhead {
    #[inline]
    pub(crate) fn sent(mut self) -> (PrefillLoadGuard, CountAtSend) {
        if let Some(unsent) = self.unsent {
            self.load = self.load.sent_by(unsent);
        }
        (self.load, self.count)
    }

    #[inline]
    pub(crate) fn take_count(&mut self) -> CountAtSend {
        std::mem::take(&mut self.count)
    }

    #[inline]
    pub(crate) fn share_count(&mut self) -> CountAtSend {
        self.count.share()
    }

    #[inline]
    pub(crate) fn ahead_of_its_send<E>(
        &self,
        refusal: impl FnOnce() -> Result<(), E>,
    ) -> Result<(), E> {
        if self.unsent.as_ref().is_some_and(Unsent::owes_send) {
            refusal()
        } else {
            Ok(())
        }
    }

    #[cfg(test)]
    pub(crate) fn classic(load: PrefillLoadGuard) -> Self {
        Self {
            load,
            unsent: None,
            count: CountAtSend::default(),
        }
    }
}

/// The Prefill load held for one client request, from its prefill's send on (`PrefillAhead::sent`).
pub enum PrefillLoadGuard {
    Admission {
        _reservation: Arc<PrefillReservation>,
    },
    Unbounded {
        _guard: WorkerLoadGuard,
    },
}

impl PrefillLoadGuard {
    #[inline(never)]
    fn sent_by(self, unsent: Unsent) -> Self {
        match self {
            Self::Unbounded { _guard } => Self::Unbounded {
                _guard: unsent.sent(_guard),
            },
            Self::Admission { mut _reservation } => {
                let held = Arc::get_mut(&mut _reservation);
                debug_assert!(held.is_some(), "a load that is not sent has one handle");
                if let Some(held) = held {
                    if let Some(guard) = held.load_guard.take() {
                        held.load_guard = Some(unsent.sent(guard));
                    }
                }
                Self::Admission { _reservation }
            }
        }
    }

    #[inline]
    pub(crate) fn end(&self) -> RequestEnd {
        match self {
            Self::Admission { _reservation } => _reservation
                .load_guard
                .as_ref()
                .map_or_else(RequestEnd::default, RequestEnd::of),
            Self::Unbounded { _guard } => RequestEnd::of(_guard),
        }
    }

    /// Not `Clone`: the unbounded variant increments externally visible worker load.
    #[inline]
    pub(crate) fn replicate(&self) -> Self {
        match self {
            Self::Admission { _reservation } => Self::Admission {
                _reservation: Arc::clone(_reservation),
            },
            Self::Unbounded { _guard } if _guard.kept().is_none() => Self::Unbounded {
                _guard: _guard.replicate(),
            },
            Self::Unbounded { _guard } => Self::Unbounded {
                _guard: RequestEnd::kept_by_replica_of(_guard),
            },
        }
    }

    pub(crate) fn replicate_to(self, count: usize) -> Vec<Self> {
        let mut guards: Vec<Self> = (1..count).map(|_| self.replicate()).collect();
        guards.push(self);
        guards
    }
}

#[inline]
pub(crate) fn hold_unbounded<C, A>(
    candidate: C,
    routing_key: Option<&str>,
    prefill_of: impl Fn(&C) -> &Placed,
    hand_on: impl FnOnce(C) -> (A, Option<Unsent>, CountAtSend),
) -> (A, PrefillAhead) {
    let prefill = Arc::clone(prefill_of(&candidate).worker());
    let (handed_on, mut unsent, count) = hand_on(candidate);
    let _guard = match &mut unsent {
        Some(unsent) => unsent.ahead(prefill, routing_key),
        None => WorkerLoadGuard::with_key(prefill, routing_key),
    };
    let ahead = PrefillAhead {
        load: PrefillLoadGuard::Unbounded { _guard },
        unsent,
        count,
    };
    (handed_on, ahead)
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/prefill_load/tests.rs"]
pub(crate) mod tests;
