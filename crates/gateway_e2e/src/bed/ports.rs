//! The loopback ports this process hands to its beds.

use std::{
    collections::BTreeSet,
    net::TcpListener,
    sync::{Mutex, PoisonError},
};
#[cfg(test)]
use std::{collections::VecDeque, sync::Arc};

#[cfg(test)]
use anyhow::ensure;
use anyhow::{Context, Result};

use super::HOST;

/// The ports handed to beds and not taken back. A port is free when it is
/// picked, and the program it is for binds it a moment later. Until then the
/// system may offer the same port again, and a bed that took it would answer
/// in the first one's place.
#[derive(Debug)]
pub(crate) struct Handed(Mutex<BTreeSet<u16>>);

/// The ports this process has handed to its beds.
pub(crate) static HANDED: Handed = Handed::new();

impl Handed {
    const fn new() -> Self {
        Self(Mutex::new(BTreeSet::new()))
    }

    /// `count` loopback ports that are free now, each a different one and
    /// none handed to a bed that still stands. Every port stays bound while
    /// the others are picked, and so does a port another bed holds, so that
    /// the system does not offer it twice.
    pub(crate) fn pick(&'static self, count: usize) -> Result<Ports> {
        // Declared first, so that a failure gives the ports back once the
        // lock below is let go.
        let mut ports = Ports {
            numbers: Vec::with_capacity(count),
            from: Source::Handed(self),
        };
        let mut handed = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut listeners = Vec::new();
        while ports.numbers.len() < count {
            let listener = TcpListener::bind((HOST, 0)).context("binding a free loopback port")?;
            let port = listener.local_addr()?.port();
            if handed.insert(port) {
                ports.numbers.push(port);
            }
            listeners.push(listener);
        }
        Ok(ports)
    }
}

/// Where a bed draws its loopback ports from: free ports from a shared set, or
/// ports a test has already bound.
#[derive(Debug, Clone)]
pub(super) enum Source {
    Handed(&'static Handed),
    #[cfg(test)]
    Fixed(Arc<Mutex<VecDeque<u16>>>),
}

impl Source {
    /// Picks `count` loopback ports from this source.
    pub(super) fn pick(&self, count: usize) -> Result<Ports> {
        match self {
            Self::Handed(handed) => handed.pick(count),
            #[cfg(test)]
            Self::Fixed(queue) => {
                let mut queue = queue.lock().unwrap_or_else(PoisonError::into_inner);
                ensure!(
                    queue.len() >= count,
                    "too few preset ports: needed {count}, had {}",
                    queue.len()
                );
                let numbers = queue.drain(..count).collect();
                Ok(Ports {
                    numbers,
                    from: self.clone(),
                })
            }
        }
    }
}

/// A port source yielding `numbers` in order, for a test whose listeners
/// already hold those ports bound.
#[cfg(test)]
pub(super) fn preset(numbers: impl IntoIterator<Item = u16>) -> Source {
    Source::Fixed(Arc::new(Mutex::new(numbers.into_iter().collect())))
}

/// The ports handed to one bed. Handed ports go back when the bed is gone.
#[derive(Debug)]
pub(crate) struct Ports {
    numbers: Vec<u16>,
    /// Where they were handed, and where they go back. A preset source takes
    /// none back: the test whose listeners hold them keeps them.
    from: Source,
}

impl Ports {
    /// The port numbers, in the order they were picked.
    pub(crate) fn numbers(&self) -> &[u16] {
        &self.numbers
    }

    /// `count` ports more, picked as the first were and handed to the same bed.
    pub(crate) fn pick_more(&mut self, count: usize) -> Result<Vec<u16>> {
        let mut picked = self.from.pick(count)?;
        // Moved out, so that `picked` gives none of them back when it goes.
        let numbers = std::mem::take(&mut picked.numbers);
        self.numbers.extend(&numbers);
        Ok(numbers)
    }
}

impl Drop for Ports {
    fn drop(&mut self) {
        match &self.from {
            Source::Handed(from) => {
                let mut handed = from.0.lock().unwrap_or_else(PoisonError::into_inner);
                for port in &self.numbers {
                    handed.remove(port);
                }
            }
            #[cfg(test)]
            Source::Fixed(_) => {}
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/bed/ports/tests.rs"]
mod tests;
