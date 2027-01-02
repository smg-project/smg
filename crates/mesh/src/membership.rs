use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use parking_lot::RwLock;
use tokio::sync::watch;

use crate::service::gossip::{self, gossip_message, NodeState, NodeStatus, NodeUpdate, StateSync};

pub type ClusterState = Arc<RwLock<BTreeMap<String, NodeState>>>;

/// The status a table entry carries, for the log lines (an unknown value reads as `Init`).
pub fn status_of(entry: &NodeState) -> NodeStatus {
    NodeStatus::try_from(entry.status).unwrap_or(NodeStatus::Init)
}

pub(crate) fn is_live(entry: &NodeState) -> bool {
    !matches!(status_of(entry), NodeStatus::Down | NodeStatus::Leaving)
}

/// The metadata key that marks an entry no member's word stands behind; valued with the other name
/// its member answered under, it marks a retired alias.
pub(crate) const DISCOVERED: &str = "discovered";

/// Whether `entry` is marked discovered: written from a watch of pods, a probe verdict or a retired
/// alias rather than by the member itself.
pub fn is_discovered(entry: &NodeState) -> bool {
    entry.metadata.contains_key(DISCOVERED)
}

pub(crate) fn is_confirmed(entry: &NodeState) -> bool {
    is_live(entry) && !is_discovered(entry)
}

fn is_ready_pod(entry: &NodeState) -> bool {
    is_discovered(entry) && status_of(entry) == NodeStatus::Alive
}

const POD_PROBE: &str = "probe-pod:";
const PEER_PROBE: &str = "probe-peer:";
const PROBE_SOURCES: [&str; 2] = [POD_PROBE, PEER_PROBE];
// A failed probe consumes the pod's report, never this mark, so a later step from Ready to not
// ready still counts.
const POD_SEEN: &str = "pod-seen:";
// No reply to a probe sent before a pod's end counts if it was sent to the pod's sockets or came
// under its names; no gossiped version has to move for it.
const POD_ENDS: &str = "pod-ends";
const POD_ENDED: &str = "pod-ended:";
const NAME_OF: &str = "name-of:";
// A probe lasts about a round: one that outlives more pod ends than this is refused.
const RECENT_POD_ENDS: u64 = 64;

fn pod_ends(own: &NodeState) -> u64 {
    own.metadata
        .get(POD_ENDS)
        .and_then(|ends| ends.as_slice().try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

fn note_pod_end(own: &mut NodeState, ended: &PodTrace) {
    let ends = pod_ends(own);
    let slot = format!("{POD_ENDED}{}", ends % RECENT_POD_ENDS);
    own.metadata.insert(slot, ended.bytes());
    own.metadata.insert(
        POD_ENDS.to_owned(),
        ends.wrapping_add(1).to_le_bytes().to_vec(),
    );
    SocketReports::restart_each(own, |key, address| {
        ended.has_socket(address)
            || PROBE_SOURCES
                .iter()
                .filter_map(|source| key.strip_prefix(source))
                .any(|reported| ended.has_name(reported))
    });
}

fn pod_ended_since(own: &NodeState, ends_at_dial: u64, socket: &str, names: [&str; 2]) -> bool {
    let since = pod_ends(own).wrapping_sub(ends_at_dial);
    since > RECENT_POD_ENDS
        || (0..since).any(|end| {
            let slot = ends_at_dial.wrapping_add(end) % RECENT_POD_ENDS;
            own.metadata
                .get(&format!("{POD_ENDED}{slot}"))
                .and_then(|ended| PodTrace::read(ended))
                .is_some_and(|ended| {
                    ended.has_socket(socket) || names.iter().any(|name| ended.has_name(name))
                })
        })
}

struct PodTrace {
    sockets: Vec<String>,
    names: Vec<String>,
}

impl PodTrace {
    fn read(mut bytes: &[u8]) -> Option<Self> {
        Self::take(&mut bytes)
    }

    fn take(bytes: &mut &[u8]) -> Option<Self> {
        let sockets = take_texts(bytes)?;
        let names = take_texts(bytes)?;
        Some(Self { sockets, names })
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        put_texts(&mut bytes, &self.sockets);
        put_texts(&mut bytes, &self.names);
        bytes
    }

    fn has_socket(&self, socket: &str) -> bool {
        self.sockets.iter().any(|at| at == socket)
    }

    fn has_name(&self, name: &str) -> bool {
        self.names.iter().any(|named| named == name)
    }
}

fn put_texts(bytes: &mut Vec<u8>, texts: &[String]) {
    bytes.extend(texts.len().to_le_bytes());
    for text in texts {
        bytes.extend(text.len().to_le_bytes());
        bytes.extend(text.as_bytes());
    }
}

fn take_texts(bytes: &mut &[u8]) -> Option<Vec<String>> {
    (0..take_len(bytes)?)
        .map(|_| {
            // Taken first: inline, the split would read the slice before the length is taken.
            let len = take_len(bytes)?;
            let (text, rest) = bytes.split_at_checked(len)?;
            *bytes = rest;
            String::from_utf8(text.to_vec()).ok()
        })
        .collect()
}

fn take_len(bytes: &mut &[u8]) -> Option<usize> {
    let (len, rest) = bytes.split_first_chunk()?;
    *bytes = rest;
    Some(usize::from_le_bytes(*len))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PodPhase {
    NotReady,
    Ready,
    Terminating,
}

struct PodSight {
    phase: PodPhase,
    sight_gen: u64,
    sockets: Vec<String>,
}

impl PodSight {
    fn read(own: &NodeState, name: &str) -> Option<Self> {
        let (phase, rest) = own
            .metadata
            .get(&format!("{POD_SEEN}{name}"))?
            .split_first()?;
        let (sight_gen, mut rest) = rest.split_first_chunk()?;
        let phase = match phase {
            1 => PodPhase::Ready,
            2 => PodPhase::Terminating,
            _ => PodPhase::NotReady,
        };
        let sockets = take_texts(&mut rest)?;
        Some(Self {
            phase,
            sight_gen: u64::from_le_bytes(*sight_gen),
            sockets,
        })
    }

    fn write(&self, own: &mut NodeState, name: &str) {
        let phase = match self.phase {
            PodPhase::NotReady => 0,
            PodPhase::Ready => 1,
            PodPhase::Terminating => 2,
        };
        let mut seen = vec![phase];
        seen.extend(self.sight_gen.to_le_bytes());
        put_texts(&mut seen, &self.sockets);
        own.metadata.insert(format!("{POD_SEEN}{name}"), seen);
    }

    fn see(own: &mut NodeState, name: &str, phase: PodPhase, socket: Option<&str>) {
        let before = Self::read(own, name);
        let sight = Self::seen(own, name, phase, socket);
        let returned = before.is_some_and(|before| {
            before.socket() != sight.socket() && before.has_socket(sight.socket())
        });
        sight.write(own, name);
        if returned {
            NameClaim::adopt_returned(own, name, sight.socket(), sight.sight_gen);
        }
    }

    fn seen(own: &NodeState, name: &str, phase: PodPhase, socket: Option<&str>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let mut sight = Self::read(own, name).unwrap_or_else(|| Self {
            phase,
            sight_gen: NEXT.fetch_add(1, Ordering::Relaxed),
            sockets: vec![String::new()],
        });
        sight.phase = phase;
        if let Some(socket) = socket.filter(|socket| *socket != sight.socket()) {
            sight.sockets.retain(|at| !at.is_empty() && at != socket);
            sight.sockets.insert(0, socket.to_owned());
        }
        sight
    }

    fn socket(&self) -> &str {
        self.sockets.first().map_or("", String::as_str)
    }

    fn has_socket(&self, socket: &str) -> bool {
        self.sockets.iter().any(|at| at == socket)
    }

    fn seen_at(own: &NodeState, socket: &str) -> Vec<(String, PodPhase)> {
        own.metadata
            .keys()
            .filter_map(|key| key.strip_prefix(POD_SEEN))
            .filter_map(|pod| Some((pod.to_owned(), Self::read(own, pod)?)))
            .filter(|(_, sight)| sight.socket() == socket)
            .map(|(pod, sight)| (pod, sight.phase))
            .collect()
    }

    fn terminated_again<'w>(
        own: Option<&NodeState>,
        write: &'w Write<'_>,
    ) -> Option<Option<&'w str>> {
        let Write::Terminating { name, socket } = write else {
            return None;
        };
        let sight = own
            .and_then(|own| Self::read(own, name))
            .filter(|sight| sight.phase == PodPhase::Terminating)?;
        Some(socket.as_deref().filter(|at| !sight.has_socket(at)))
    }

    fn reaches(own: Option<&NodeState>, held: &NodeState, write: &Write<'_>) -> bool {
        let (carried, terminating) = match write {
            Write::NamesakeEnded { sockets, .. } => return sockets.contains(&held.address),
            Write::Terminating { socket, .. } => (socket.as_deref(), true),
            Write::NotReady { socket, .. } => (socket.as_deref(), false),
            _ => (None, false),
        };
        let address = held.address.as_str();
        match own.and_then(|own| Self::read(own, &held.name)) {
            Some(sight) => carried == Some(address) || sight.has_socket(address),
            None => carried.map_or(!terminating, |socket| socket == address),
        }
    }

    fn ends_at(own: &NodeState, name: &str, held_address: Option<&String>) -> PodTrace {
        let sockets = match Self::read(own, name) {
            Some(sight) => sight.sockets,
            None => held_address.cloned().into_iter().collect(),
        };
        let confirmed = NameClaim::names_of(own, name, &sockets);
        let names = std::iter::once(name.to_owned())
            .chain(confirmed.into_iter().filter(|member| member != name))
            .collect();
        PodTrace { sockets, names }
    }
}

static NEXT_CLAIM_MARK: AtomicU64 = AtomicU64::new(1);

fn next_claim_mark() -> u64 {
    NEXT_CLAIM_MARK.fetch_add(1, Ordering::Relaxed)
}

struct NameClaim {
    socket: String,
    mark: u64,
    pods: Vec<String>,
    /// Each `(discovery, sight_gen)` that provisionally bound `member` at `socket` (or
    /// `(discovery, 0)` while owned by `pods` so `unfollow` preserves its discovery).
    under: Vec<(String, u64)>,
}

impl NameClaim {
    fn each(own: &NodeState) -> impl Iterator<Item = (&str, Self)> {
        own.metadata
            .iter()
            .filter_map(|(key, value)| Some((key.strip_prefix(NAME_OF)?, Self::read(value)?)))
    }

    fn of(own: &NodeState, member: &str) -> Option<Self> {
        Self::read(own.metadata.get(&format!("{NAME_OF}{member}"))?)
    }

    fn read(mut bytes: &[u8]) -> Option<Self> {
        let (mark, rest) = bytes.split_first_chunk()?;
        bytes = rest;
        let mut texts = take_texts(&mut bytes)?.into_iter();
        let socket = texts.next()?;
        let pods = texts.collect();
        let under = (0..take_len(&mut bytes)?)
            .map(|_| {
                let (sight_gen, rest) = bytes.split_first_chunk()?;
                bytes = rest;
                let len = take_len(&mut bytes)?;
                let (name, rest) = bytes.split_at_checked(len)?;
                bytes = rest;
                Some((
                    String::from_utf8(name.to_vec()).ok()?,
                    u64::from_le_bytes(*sight_gen),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            socket,
            mark: u64::from_le_bytes(*mark),
            pods,
            under,
        })
    }

    fn write(&self, own: &mut NodeState, member: &str) {
        let mut bytes = self.mark.to_le_bytes().to_vec();
        let texts: Vec<String> = std::iter::once(self.socket.clone())
            .chain(self.pods.iter().cloned())
            .collect();
        put_texts(&mut bytes, &texts);
        bytes.extend(self.under.len().to_le_bytes());
        for (discovery, sight_gen) in &self.under {
            bytes.extend(sight_gen.to_le_bytes());
            bytes.extend(discovery.len().to_le_bytes());
            bytes.extend(discovery.as_bytes());
        }
        own.metadata.insert(format!("{NAME_OF}{member}"), bytes);
    }

    fn pods_at_dial(own: &NodeState, probe: &Probe<'_>) -> Vec<String> {
        let seen = &probe.pods_at_dial;
        let succeeded = seen
            .iter()
            .any(|(_, phase)| *phase != PodPhase::Terminating);
        seen.iter()
            .filter(|(_, phase)| !succeeded || *phase != PodPhase::Terminating)
            .filter(|(pod, _)| PodSight::read(own, pod).is_some())
            .map(|(pod, _)| pod.clone())
            .collect()
    }

    fn confirm(
        own: &mut NodeState,
        member: &str,
        socket: &str,
        under: Vec<(String, u64)>,
        pods: Vec<String>,
    ) {
        Self {
            socket: socket.to_owned(),
            mark: next_claim_mark(),
            pods,
            under,
        }
        .write(own, member);
    }

    fn expire_provisional(own: &mut NodeState, socket: &str, discovery: &str, pods: &[String]) {
        let matched =
            |name: &String| (!discovery.is_empty() && name == discovery) || pods.contains(name);
        let stale: Vec<(String, Self)> = Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.is_empty()
                    && claim.socket == socket
                    && claim.under.iter().any(|(name, _)| matched(name))
            })
            .map(|(member, claim)| (member.to_owned(), claim))
            .collect();
        for (member, mut claim) in stale {
            claim.under.retain(|(name, _)| !matched(name));
            if claim.under.is_empty() {
                Self::forget(own, &member);
            } else {
                claim.write(own, &member);
            }
        }
    }

    fn answered(
        own: &mut NodeState,
        member: &str,
        socket: &str,
        discovery: &str,
        pods: Vec<String>,
    ) {
        Self::expire_provisional(own, socket, discovery, &pods);
        let under = if discovery.is_empty() {
            Vec::new()
        } else {
            vec![(discovery.to_owned(), 0)]
        };
        Self::confirm(own, member, socket, under, pods);
    }

    fn adopt(own: &mut NodeState, name: &str, socket: &str, since: u64) {
        let adopted: Vec<String> = Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.is_empty()
                    && claim.socket == socket
                    && claim.mark >= since
                    && claim.under.iter().any(|(under, _)| under == name)
            })
            .map(|(member, _)| member.to_owned())
            .collect();
        for member in adopted {
            Self::confirm(
                own,
                &member,
                socket,
                vec![(name.to_owned(), 0)],
                vec![name.to_owned()],
            );
        }
        Self::expire_provisional(own, socket, name, &[]);
    }

    fn adopt_returned(own: &mut NodeState, name: &str, socket: &str, sight_gen: u64) {
        let returned: Vec<String> = Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.is_empty()
                    && claim.socket == socket
                    && claim
                        .under
                        .iter()
                        .any(|(under, gen)| under == name && *gen == sight_gen)
            })
            .map(|(member, _)| member.to_owned())
            .collect();
        for member in returned {
            Self::confirm(
                own,
                &member,
                socket,
                vec![(name.to_owned(), 0)],
                vec![name.to_owned()],
            );
        }
    }

    fn bind(own: &mut NodeState, probe: &Probe<'_>, member: &str) {
        let socket = probe.target.address.as_str();
        let mut pods = Self::pods_at_dial(own, probe);
        let pod = probe.target.name.as_str();
        let left_gen = PodSight::read(own, pod)
            .filter(|sight| sight.socket() != socket && sight.has_socket(socket))
            .map(|sight| sight.sight_gen);
        if pods.is_empty() {
            if let Some(sight_gen) = left_gen {
                Self::expire_provisional(own, socket, pod, &[]);
                let mut under = Self::of(own, member)
                    .filter(|claim| claim.pods.is_empty() && claim.socket == socket)
                    .map(|claim| claim.under)
                    .unwrap_or_default();
                under.retain(|(name, _)| name != pod);
                under.push((pod.to_owned(), sight_gen));
                Self::confirm(own, member, socket, under, Vec::new());
                return;
            }
            pods.push(pod.to_owned());
        }
        Self::answered(own, member, socket, pod, pods);
    }

    fn names_of(own: &NodeState, name: &str, sockets: &[String]) -> Vec<String> {
        Self::each(own)
            .filter(|(_, claim)| claim.holds(name, sockets))
            .map(|(member, _)| member.to_owned())
            .collect()
    }

    fn unfollowed_of(own: &NodeState, discovery: &str, sockets: &[String]) -> Vec<String> {
        Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.is_empty()
                    && sockets.contains(&claim.socket)
                    && claim.under.iter().any(|(under, _)| under == discovery)
            })
            .map(|(member, _)| member.to_owned())
            .collect()
    }

    fn drop_unfollowed(own: &mut NodeState, discovery: &str, sockets: &[String]) {
        let matched: Vec<(String, Self)> = Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.is_empty()
                    && sockets.contains(&claim.socket)
                    && claim.under.iter().any(|(under, _)| under == discovery)
            })
            .map(|(member, claim)| (member.to_owned(), claim))
            .collect();
        for (member, mut claim) in matched {
            claim.under.retain(|(under, _)| under != discovery);
            if claim.under.is_empty() {
                Self::forget(own, &member);
            } else {
                claim.write(own, &member);
            }
        }
    }

    fn release(own: &mut NodeState, name: &str, sockets: &[String]) {
        Self::drop_pods(own, &[name.to_owned()], sockets);
    }

    fn unfollow(own: &mut NodeState, name: &str, ended_gen: Option<u64>) {
        let affected: Vec<(String, Self)> = Self::each(own)
            .filter(|(_, claim)| {
                claim.pods.iter().any(|pod| pod == name)
                    || (claim.pods.is_empty()
                        && ended_gen.is_some_and(|ended| {
                            claim
                                .under
                                .iter()
                                .any(|(under, gen)| under == name && *gen == ended)
                        }))
            })
            .map(|(member, claim)| (member.to_owned(), claim))
            .collect();
        for (member, mut claim) in affected {
            claim.pods.retain(|pod| pod != name);
            if claim.pods.is_empty() {
                let mut seen = false;
                for (under, gen) in &mut claim.under {
                    if under == name {
                        *gen = 0;
                        seen = true;
                    }
                }
                if !seen {
                    claim.under.push((name.to_owned(), 0));
                }
            }
            claim.write(own, &member);
        }
    }

    fn drop_pods(own: &mut NodeState, pods: &[String], sockets: &[String]) {
        let held: Vec<(String, Self)> = Self::each(own)
            .filter(|(_, claim)| pods.iter().any(|pod| claim.holds(pod, sockets)))
            .map(|(member, claim)| (member.to_owned(), claim))
            .collect();
        for (member, mut claim) in held {
            claim.pods.retain(|pod| !pods.contains(pod));
            if claim.pods.is_empty() {
                Self::forget(own, &member);
            } else {
                claim.write(own, &member);
            }
        }
    }

    fn forget(own: &mut NodeState, member: &str) {
        own.metadata.remove(&format!("{NAME_OF}{member}"));
    }

    fn holds(&self, name: &str, sockets: &[String]) -> bool {
        sockets.contains(&self.socket) && self.pods.iter().any(|pod| pod == name)
    }
}

// A repeated report keeps the socket valid for an answer, but earns a new try on failure.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SocketReports {
    first: u64,
    latest: u64,
    check_while_live: bool,
}

impl SocketReports {
    fn encode(self, address: &str, alias: Option<&str>) -> Vec<u8> {
        let mut value = [
            [u8::from(self.check_while_live)].as_slice(),
            self.first.to_le_bytes().as_slice(),
            self.latest.to_le_bytes().as_slice(),
            address.as_bytes(),
        ]
        .concat();
        if let Some(alias) = alias.filter(|name| !name.is_empty()) {
            value.push(0);
            value.extend_from_slice(alias.as_bytes());
        }
        value
    }

    fn record(own: &mut NodeState, key: String, address: &str, check_while_live: bool) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let latest = NEXT.fetch_add(1, Ordering::Relaxed);
        let (first, check_while_live, alias) = own
            .metadata
            .get(&key)
            .and_then(|value| Self::read(value))
            .filter(|(_, old, _)| *old == address)
            .map_or((latest, check_while_live, None), |(reports, _, alias)| {
                (
                    reports.first,
                    reports.check_while_live,
                    alias.map(str::to_owned),
                )
            });
        let reports = Self {
            first,
            latest,
            check_while_live,
        };
        own.metadata
            .insert(key, reports.encode(address, alias.as_deref()));
    }

    fn read(value: &[u8]) -> Option<(Self, &str, Option<&str>)> {
        let (&check, rest) = value.split_first()?;
        let (first, rest) = rest.split_first_chunk()?;
        let (latest, tail) = rest.split_first_chunk()?;
        let (address, alias) = match tail.iter().position(|&b| b == 0) {
            Some(at) => (
                std::str::from_utf8(&tail[..at]).ok()?,
                Some(std::str::from_utf8(&tail[at + 1..]).ok()?).filter(|name| !name.is_empty()),
            ),
            None => (std::str::from_utf8(tail).ok()?, None),
        };
        let reports = Self {
            first: u64::from_le_bytes(*first),
            latest: u64::from_le_bytes(*latest),
            check_while_live: check != 0,
        };
        Some((reports, address, alias))
    }

    /// Keeps the socket but starts a new generation, so replies to the probes
    /// already sent no longer match.
    fn restart(own: &mut NodeState, key: String) {
        let Some((reports, address)) = own.metadata.remove(&key).and_then(|value| {
            Self::read(&value).map(|(reports, address, _)| (reports, address.to_owned()))
        }) else {
            return;
        };
        Self::record(own, key, &address, reports.check_while_live);
    }

    fn restart_each(own: &mut NodeState, restarts: impl Fn(&str, &str) -> bool) {
        let keys: Vec<String> = own
            .metadata
            .iter()
            .filter(|(key, value)| {
                PROBE_SOURCES.iter().any(|source| key.starts_with(source))
                    && Self::read(value).is_some_and(|(_, address, _)| restarts(key, address))
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            Self::restart(own, key);
        }
    }

    fn stands_for(&self, dialed: &Self) -> bool {
        self.first == dialed.first
    }

    fn checked(own: &mut NodeState, key: &str) {
        let Some((mut reports, address)) = own
            .metadata
            .get(key)
            .and_then(|value| Self::read(value))
            .map(|(reports, address, _)| (reports, address.to_owned()))
        else {
            return;
        };
        reports.check_while_live = false;
        own.metadata
            .insert(key.to_owned(), reports.encode(&address, None));
    }

    fn bind_alias(own: &mut NodeState, key: &str, alias: &str) {
        let Some((mut reports, address)) = own
            .metadata
            .get(key)
            .and_then(|value| Self::read(value))
            .map(|(reports, address, _)| (reports, address.to_owned()))
        else {
            return;
        };
        reports.check_while_live = false;
        own.metadata
            .insert(key.to_owned(), reports.encode(&address, Some(alias)));
    }
}

fn note_probe_address(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    write: &Write<'_>,
    accepted: Option<&NodeState>,
) {
    let name = write.name(self_name);
    if name == self_name {
        return;
    }
    let held = table.get(name);
    let unconfirmed = held.is_some_and(|held| !is_confirmed(held));
    let check_while_live = matches!(write, Write::Ready { address, .. }
        if held.is_some_and(|member| is_confirmed(member) && member.address != *address));
    let held_address = held.map(|held| held.address.clone());
    let rebinds = matches!(write, Write::Answer { probe, answer } if probe.rebinds(table, answer));
    let credited = match write {
        Write::Answer { probe, answer } => {
            accepted.is_some() || probe.takes(table, self_name, answer)
        }
        _ => false,
    };
    let Some(own) = table
        .get_mut(self_name)
        .filter(|own| status_of(own) == NodeStatus::Alive)
    else {
        return;
    };
    if unconfirmed && accepted.is_some_and(is_confirmed) {
        own.metadata.remove(&format!("{PEER_PROBE}{name}"));
    }
    match write {
        Write::Ready { address, .. } if *address != own.address => {
            SocketReports::record(own, format!("{POD_PROBE}{name}"), address, check_while_live);
            PodSight::see(own, name, PodPhase::Ready, Some(address));
        }
        Write::Peer(member)
            if unconfirmed
                && accepted.is_none()
                && status_of(member) == NodeStatus::Alive
                && member.address != own.address =>
        {
            SocketReports::record(own, format!("{PEER_PROBE}{name}"), &member.address, false);
        }
        Write::Answer { probe, answer } if credited => {
            if let Some(key) = probe.restart_key_of(name).filter(|_| accepted.is_some()) {
                SocketReports::checked(own, key);
            }
            let pods = NameClaim::pods_at_dial(own, probe);
            if rebinds {
                NameClaim::bind(own, probe, &answer.name);
            } else {
                probe.note_answer(own, answer, pods);
            }
        }
        Write::Retire {
            probe,
            answered: Some(member),
        } if accepted.and_then(alias_member).as_deref() == Some(*member) => {
            NameClaim::bind(own, probe, member);
        }
        Write::Ready { .. } => {
            own.metadata.remove(&format!("{POD_PROBE}{name}"));
        }
        // Ready to not ready counts once, so a relist that finds the pod still not ready leaves
        // later probes standing.
        Write::NotReady { socket, .. } => {
            own.metadata.remove(&format!("{POD_PROBE}{name}"));
            let was_ready =
                PodSight::read(own, name).is_some_and(|sight| sight.phase == PodPhase::Ready);
            PodSight::see(own, name, PodPhase::NotReady, socket.as_deref());
            if was_ready {
                SocketReports::restart(own, format!("{PEER_PROBE}{name}"));
            }
        }
        // The watcher reports a pod's end when it starts to terminate and again when it is gone,
        // and a reply sent in between proves nothing, so every end counts.
        Write::Terminating { .. } | Write::Deleted(_) | Write::Replaced(_) => {
            let again = PodSight::terminated_again(Some(&*own), write);
            if let Write::Terminating { socket, .. } = write {
                PodSight::see(own, name, PodPhase::Terminating, socket.as_deref());
            }
            let ended = match again {
                Some(socket) => {
                    let sockets: Vec<String> = socket.map(str::to_owned).into_iter().collect();
                    let names = NameClaim::names_of(own, name, &sockets);
                    PodTrace { sockets, names }
                }
                None => PodSight::ends_at(own, name, held_address.as_ref()),
            };
            note_pod_end(own, &ended);
            own.metadata.remove(&format!("{POD_PROBE}{name}"));
            if !matches!(write, Write::Terminating { .. }) {
                let ended_gen = PodSight::read(own, name).map(|sight| sight.sight_gen);
                own.metadata.remove(&format!("{POD_SEEN}{name}"));
                NameClaim::release(own, name, &ended.sockets);
                NameClaim::unfollow(own, name, ended_gen);
            }
        }
        Write::SeenTerminating { socket, .. } => {
            PodSight::see(own, name, PodPhase::Terminating, socket.as_deref());
        }
        Write::TookName { socket, since, .. } => NameClaim::adopt(own, name, socket, *since),
        Write::NamesakeEnded {
            sockets,
            terminating,
            ..
        } => {
            let holder = PodSight::read(own, name);
            let theirs: Vec<String> = sockets
                .iter()
                .filter(|at| !holder.as_ref().is_some_and(|holder| holder.has_socket(at)))
                .cloned()
                .collect();
            let unfollowed = NameClaim::unfollowed_of(own, name, sockets);
            let mut names = NameClaim::names_of(own, name, &theirs);
            names.extend(unfollowed.iter().cloned());
            if !terminating {
                NameClaim::release(own, name, &theirs);
                NameClaim::drop_unfollowed(own, name, sockets);
            }
            let ended = PodTrace {
                sockets: sockets.clone(),
                names,
            };
            note_pod_end(own, &ended);
        }
        Write::Leave | Write::Peer(_) | Write::Retire { .. } | Write::Answer { .. } => {}
    }
}

fn alias_member(held: &NodeState) -> Option<String> {
    let name = held.metadata.get(DISCOVERED)?;
    (!name.is_empty()).then(|| String::from_utf8_lossy(name).into_owned())
}

fn member_behind<'a>(
    table: &'a BTreeMap<String, NodeState>,
    held: &'a NodeState,
) -> Option<&'a NodeState> {
    match held.metadata.get(DISCOVERED) {
        None => Some(held),
        Some(name) if name.is_empty() => None,
        Some(name) => table.get(std::str::from_utf8(name).ok()?),
    }
}

fn member_at<'a>(
    table: &'a BTreeMap<String, NodeState>,
    held: &'a NodeState,
    address: &str,
) -> Option<&'a NodeState> {
    member_behind(table, held).filter(|_| held.address == address)
}

struct RestartHint<'a> {
    held: &'a NodeState,
    address: &'a str,
    key: &'a str,
    reports: SocketReports,
    alias: Option<&'a str>,
}

fn restart_hints<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
) -> impl Iterator<Item = RestartHint<'a>> {
    let own = table.get(self_name);
    PROBE_SOURCES.into_iter().flat_map(move |prefix| {
        own.into_iter()
            .flat_map(|own| &own.metadata)
            .filter_map(move |(key, value)| {
                let held = table.get(key.strip_prefix(prefix)?)?;
                let (reports, address, alias) = SocketReports::read(value)?;
                let checking =
                    reports.check_while_live && is_confirmed(held) && held.address != address;
                let speaks_for = member_at(table, held, address)
                    .or_else(|| {
                        (is_discovered(held) && !is_live(held))
                            .then_some(alias)
                            .flatten()
                            .and_then(|name| table.get(name))
                    })
                    .unwrap_or(held);
                if !checking && is_live(speaks_for) {
                    return None;
                }
                Some(RestartHint {
                    held,
                    address,
                    key,
                    reports,
                    alias,
                })
            })
    })
}

pub(crate) fn restart_targets<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
) -> impl Iterator<Item = (&'a NodeState, &'a str)> {
    restart_hints(table, self_name).map(|hint| (hint.held, hint.address))
}

fn current_restart<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
    target: &NodeState,
) -> Option<RestartHint<'a>> {
    restart_hints(table, self_name)
        .find(|hint| hint.held.name == target.name)
        .filter(|hint| hint.address == target.address)
}

fn advertised(mut entry: NodeState) -> NodeState {
    entry.metadata.retain(|key, _| {
        !PROBE_SOURCES
            .iter()
            .chain([&POD_SEEN, &POD_ENDS, &POD_ENDED, &NAME_OF])
            .any(|&prefix| key.starts_with(prefix))
    });
    entry
}

enum ProbeSource {
    Join,
    Member,
    Restart {
        key: String,
        reports: SocketReports,
        alias: Option<String>,
    },
}

struct MemberAtDial {
    address: String,
    status: i32,
    version: u64,
    discovered: bool,
    pod_ends: u64,
}

pub(crate) struct Probe<'a> {
    target: &'a NodeState,
    source: ProbeSource,
    members: HashMap<String, MemberAtDial>,
    pods_at_dial: Vec<(String, PodPhase)>,
}

impl<'a> Probe<'a> {
    pub(crate) fn start(
        target: &'a NodeState,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
    ) -> Self {
        let source = if is_live(target) && table.get(&target.name) == Some(target) {
            ProbeSource::Member
        } else {
            current_restart(table, self_name, target).map_or(ProbeSource::Member, |hint| {
                ProbeSource::Restart {
                    key: hint.key.to_owned(),
                    reports: hint.reports,
                    alias: hint.alias.map(str::to_owned),
                }
            })
        };
        Self::new(target, table, self_name, source)
    }

    pub(crate) fn join(
        target: &'a NodeState,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
    ) -> Self {
        Self::new(target, table, self_name, ProbeSource::Join)
    }

    fn new(
        target: &'a NodeState,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        source: ProbeSource,
    ) -> Self {
        let members = table
            .values()
            .map(|member| {
                let seen = MemberAtDial {
                    address: member.address.clone(),
                    status: member.status,
                    version: member.version,
                    discovered: is_discovered(member),
                    pod_ends: pod_ends(member),
                };
                (member.name.clone(), seen)
            })
            .collect();
        let pods_at_dial = table
            .get(self_name)
            .map(|own| PodSight::seen_at(own, &target.address))
            .unwrap_or_default();
        Self {
            target,
            source,
            members,
            pods_at_dial,
        }
    }

    pub(crate) fn member_target(&self) -> Option<&NodeState> {
        (!matches!(self.source, ProbeSource::Join)).then_some(self.target)
    }

    pub(crate) fn live_target(&self) -> Option<&NodeState> {
        (matches!(self.source, ProbeSource::Member) && is_live(self.target)).then_some(self.target)
    }

    pub(crate) fn failure_voided(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
    ) -> bool {
        self.outlived(table, self_name, [self.target.name.as_str(); 2])
    }

    /// Whether `answer` rebinds the table entry this probe dialed to the answering member.
    fn rebinds(&self, table: &BTreeMap<String, NodeState>, answer: &NodeUpdate) -> bool {
        table.get(&self.target.name).is_some_and(|target| {
            (target.address == self.target.address
                && alias_member(target).as_deref() == Some(answer.name.as_str()))
                || matches!(
                    &self.source,
                    ProbeSource::Restart { alias: Some(alias), .. }
                        if is_discovered(target) && !is_live(target) && alias == &answer.name
                )
        })
    }

    /// The socket report key of a restart probe whose target is `name`.
    fn restart_key_of(&self, name: &str) -> Option<&str> {
        match &self.source {
            ProbeSource::Restart { key, .. } if self.target.name == name => Some(key),
            _ => None,
        }
    }

    /// Claims `answer.name` at the target's socket for `pods`; with none, once a discovered target
    /// answers alive under its own name, takes that name off the provisional claims at that socket.
    fn note_answer(&self, own: &mut NodeState, answer: &NodeUpdate, pods: Vec<String>) {
        if !pods.is_empty() {
            let discovery = if is_discovered(self.target) {
                self.target.name.as_str()
            } else {
                ""
            };
            NameClaim::answered(own, &answer.name, &self.target.address, discovery, pods);
        } else if is_discovered(self.target)
            && answer.name == self.target.name
            && answer.status() == NodeStatus::Alive
        {
            NameClaim::expire_provisional(own, &self.target.address, &self.target.name, &[]);
        }
    }

    fn retire_outlived(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answered: Option<&str>,
    ) -> bool {
        let probed = self.target.name.as_str();
        self.outlived(table, self_name, [probed, answered.unwrap_or(probed)])
    }

    fn outlived(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        names: [&str; 2],
    ) -> bool {
        let ends_at_dial = self.members.get(self_name).map_or(0, |own| own.pod_ends);
        table
            .get(self_name)
            .is_some_and(|own| pod_ended_since(own, ends_at_dial, &self.target.address, names))
    }

    fn unchanged(&self, member: &NodeState) -> bool {
        self.members.get(&member.name).is_some_and(|seen| {
            seen.address == member.address
                && seen.status == member.status
                && seen.version == member.version
                && seen.discovered == is_discovered(member)
        })
    }

    fn unchanged_target(&self, table: &BTreeMap<String, NodeState>, held: &NodeState) -> bool {
        let bound = match &self.source {
            ProbeSource::Restart { alias, .. } if is_discovered(held) && !is_live(held) => {
                alias.as_deref().and_then(|name| table.get(name))
            }
            _ => None,
        };
        self.unchanged(held)
            && member_at(table, held, &self.target.address)
                .or(bound)
                .is_none_or(|member| self.unchanged(member))
    }

    pub(crate) fn accepts(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answer: &NodeUpdate,
    ) -> bool {
        let target = self.target;
        let answered_as = answer.name.as_str();
        let retires = answer.status() == NodeStatus::Alive;
        let names = match self.member_target().filter(|_| retires) {
            Some(probed) => [probed.name.as_str(), answered_as],
            None => [answered_as; 2],
        };
        if self.outlived(table, self_name, names) {
            return false;
        }
        if let Some(held) = table.get(&answer.name).filter(|held| !self.unchanged(held)) {
            return self.live_target().is_some_and(is_confirmed)
                && self.unchanged(target)
                && target.name == answer.name
                && target.address == held.address
                && held.version == target.version.saturating_add(1)
                && answer.address == held.address
                && answer.status() == NodeStatus::Alive
                && !is_discovered(held)
                && status_of(held) == NodeStatus::Suspected;
        }
        match &self.source {
            ProbeSource::Join => true,
            ProbeSource::Member => is_live(target) && table.get(&target.name) == Some(target),
            ProbeSource::Restart { key, reports, .. } => current_restart(table, self_name, target)
                .is_some_and(|hint| {
                    hint.key == key
                        && hint.reports.stands_for(reports)
                        && self.unchanged_target(table, hint.held)
                }),
        }
    }

    fn takes(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answer: &NodeUpdate,
    ) -> bool {
        answer.name != self_name
            && matches!(answer.status(), NodeStatus::Alive | NodeStatus::Leaving)
            && self.accepts(table, self_name, answer)
    }

    fn answer(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answer: &NodeUpdate,
    ) -> Option<NodeState> {
        if !self.takes(table, self_name, answer) {
            return None;
        }
        let held = table.get(&answer.name);
        let mut entry = member_word(held, answer);
        if let Some(held) = held {
            if status_of(held) == NodeStatus::Leaving && answer.status() != NodeStatus::Alive {
                return None;
            }
            let moved = is_confirmed(held) && held.address != answer.address;
            if answer.status() == NodeStatus::Alive && (!is_live(held) || moved) {
                entry.version = held.version.saturating_add(1);
            }
        }
        Some(entry)
    }

    fn discard_restart(
        &self,
        table: &mut BTreeMap<String, NodeState>,
        self_name: &str,
        answered: Option<&str>,
    ) {
        let ProbeSource::Restart { key, reports, .. } = &self.source else {
            return;
        };
        let target = self.target;
        let Some(held) = table.get(&target.name) else {
            return;
        };
        if !self.unchanged_target(table, held) {
            return;
        }
        let live = is_confirmed(held);
        let down_discovery = is_discovered(held) && status_of(held) == NodeStatus::Down;
        let alias = answered.filter(|_| down_discovery && held.address == target.address);
        let report_alias = answered.filter(|&name| down_discovery && name != self_name);
        let Some(current) = table
            .get(self_name)
            .and_then(|own| own.metadata.get(key))
            .and_then(|value| SocketReports::read(value))
            .map(|(current, _, _)| current)
        else {
            return;
        };
        let alias = alias.filter(|_| current.stands_for(reports));
        let report_alias = report_alias.filter(|_| current.stands_for(reports));
        if alias.is_none() && report_alias.is_none() && current != *reports {
            return;
        }
        if let (Some(alias), Some(held)) = (alias, table.get_mut(&target.name)) {
            held.metadata
                .insert(DISCOVERED.to_owned(), alias.as_bytes().to_vec());
        }
        let Some(own) = table.get_mut(self_name) else {
            return;
        };
        if let Some(member) = alias.or(report_alias) {
            NameClaim::bind(own, self, member);
        }
        if let Some(member) = report_alias {
            SocketReports::bind_alias(own, key, member);
        } else if live || alias.is_some() {
            SocketReports::checked(own, key);
        } else {
            own.metadata.remove(key);
        }
    }

    pub(crate) fn relay_request(&self) -> gossip_message::Payload {
        gossip_message::Payload::PingReq(gossip::PingReq {
            node: Some(self.target.clone()),
        })
    }

    pub(crate) fn can_relay(
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        target: &NodeState,
    ) -> bool {
        table
            .get(&target.name)
            .is_some_and(|held| is_live(held) && held.address == target.address)
            || restart_targets(table, self_name)
                .any(|(held, address)| held.name == target.name && address == target.address)
    }

    pub(crate) fn state_sync(table: &BTreeMap<String, NodeState>, self_name: &str) -> StateSync {
        let nodes = table
            .values()
            .cloned()
            .map(|member| {
                if member.name == self_name {
                    advertised(member)
                } else {
                    member
                }
            })
            .collect();
        StateSync { nodes }
    }
}

/// A reply needs both the dialled socket and the answering member to stay current; only an `Alive`
/// reply after the latest departure restores a member.
pub(crate) enum Write<'a> {
    Leave,
    /// At equal versions a member's word beats a discovery and a leave
    /// beats a suspicion, since a failed probe can race a shutdown.
    Peer(NodeState),
    Answer {
        answer: &'a NodeUpdate,
        probe: &'a Probe<'a>,
    },
    Retire {
        probe: &'a Probe<'a>,
        answered: Option<&'a str>,
    },
    Ready {
        name: &'a str,
        address: String,
    },
    NotReady {
        name: &'a str,
        socket: Option<String>,
    },
    Terminating {
        name: &'a str,
        socket: Option<String>,
    },
    SeenTerminating {
        name: &'a str,
        socket: Option<String>,
    },
    TookName {
        name: &'a str,
        socket: String,
        since: u64,
    },
    Deleted(&'a str),
    Replaced(&'a str),
    NamesakeEnded {
        name: &'a str,
        sockets: Vec<String>,
        terminating: bool,
    },
}

impl Write<'_> {
    fn name<'a>(&'a self, self_name: &'a str) -> &'a str {
        match self {
            Self::Leave => self_name,
            Self::Peer(entry) => &entry.name,
            Self::Answer { answer, .. } => &answer.name,
            Self::Retire { probe, .. } => &probe.target.name,
            Self::Ready { name, .. }
            | Self::NotReady { name, .. }
            | Self::Terminating { name, .. }
            | Self::SeenTerminating { name, .. }
            | Self::TookName { name, .. }
            | Self::Deleted(name)
            | Self::Replaced(name)
            | Self::NamesakeEnded { name, .. } => name,
        }
    }
}

/// The entry a write held before, and the one it wrote.
pub type Written = (Option<NodeState>, NodeState);

pub(crate) fn notify_membership(tx: &watch::Sender<u64>) {
    tx.send_modify(|version| *version = version.wrapping_add(1));
}

pub(crate) fn membership_changed(written: Option<&Written>) -> bool {
    written.is_some_and(|(held, entry)| held.as_ref() != Some(entry))
}

pub(crate) fn write_member(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    mut write: Write<'_>,
) -> Option<Written> {
    if let Write::Peer(entry) = &mut write {
        keep_held_alias(table.get(&entry.name), entry);
    }
    if let Write::Retire { probe, answered } = &write {
        if probe.retire_outlived(table, self_name, *answered) {
            return None;
        }
        if probe.live_target().is_none() {
            probe.discard_restart(table, self_name, *answered);
            return None;
        }
    }
    let entry = ruled(table, self_name, &write);
    note_probe_address(table, self_name, &write, entry.as_ref());
    let entry = entry?;
    let held = table.insert(entry.name.clone(), entry.clone());
    Some((held, entry))
}

/// Gossip carries no pod UID: a peer's entry brings no alias, and a Down one at the held
/// socket keeps the held one, a member's verdict with no alias key too.
fn keep_held_alias(held: Option<&NodeState>, entry: &mut NodeState) {
    let held = held
        .filter(|held| held.address == entry.address && status_of(entry) == NodeStatus::Down)
        .and_then(|held| held.metadata.get(DISCOVERED))
        .filter(|alias| !alias.is_empty());
    if let Some(alias) = held {
        entry.metadata.insert(DISCOVERED.to_owned(), alias.clone());
    } else if let Some(alias) = entry.metadata.get_mut(DISCOVERED) {
        alias.clear();
    }
}

/// A Down entry keeps its version, which another node may hold for a newer pod.
fn pod_ended(own: Option<&NodeState>, held: &NodeState, write: &Write<'_>) -> Option<NodeState> {
    let replaced = matches!(write, Write::Replaced(_));
    let ends = match PodSight::terminated_again(own, write) {
        Some(carried) => carried == Some(held.address.as_str()),
        None if is_discovered(held) => PodSight::reaches(own, held, write),
        None => !replaced && is_live(held),
    };
    let mut entry = held.clone();
    if ends && status_of(held) != NodeStatus::Down {
        entry.status = NodeStatus::Down as i32;
        entry.version = held.version.saturating_add(1);
    }
    let keeps_alias = matches!(
        write,
        Write::NamesakeEnded {
            terminating: true,
            ..
        }
    );
    if let Some(alias) = entry.metadata.get_mut(DISCOVERED).filter(|_| !keeps_alias) {
        alias.clear();
    }
    (entry != *held).then_some(entry)
}

fn ruled(
    table: &BTreeMap<String, NodeState>,
    self_name: &str,
    write: &Write<'_>,
) -> Option<NodeState> {
    let own = table.get(self_name);
    let held = table.get(write.name(self_name));
    if let Some(leave) = held.filter(|entry| status_of(entry) == NodeStatus::Leaving) {
        match write {
            Write::Answer { .. } => {}
            Write::Peer(next)
                if next.name != self_name
                    && status_of(next) == NodeStatus::Leaving
                    && next.version > leave.version =>
            {
                return Some(next.clone());
            }
            _ => return None,
        }
    }
    let entry = match write {
        Write::Terminating { .. } | Write::Deleted(_) | Write::Replaced(_) => {
            pod_ended(own, held?, write)?
        }
        Write::NamesakeEnded { sockets, .. } => {
            let held = held.filter(|held| is_discovered(held) && sockets.contains(&held.address));
            pod_ended(own, held?, write)?
        }
        Write::SeenTerminating { .. } => {
            let held = held.filter(|held| is_confirmed(held))?;
            NodeState {
                status: NodeStatus::Down as i32,
                version: held.version.saturating_add(1),
                ..held.clone()
            }
        }
        Write::TookName { .. } => return None,
        Write::Leave => {
            let own = own?;
            return Some(NodeState {
                status: NodeStatus::Leaving as i32,
                version: own.version.saturating_add(1),
                ..advertised(own.clone())
            });
        }
        Write::Peer(entry) if entry.name == self_name => {
            let own = own.filter(|own| entry.version > own.version)?;
            let version = entry.version.saturating_add(1);
            return Some(NodeState {
                version,
                ..own.clone()
            });
        }
        Write::Peer(entry) => newer(table, own, entry)?,
        Write::Answer { answer, probe } => return probe.answer(table, self_name, answer),
        Write::Retire { probe, answered } => {
            let answered = (*answered)?;
            let probed = probe.target;
            let held = held?;
            if held != probed || answered == probed.name {
                return None;
            }
            let mut entry = NodeState {
                status: NodeStatus::Down as i32,
                version: held.version.saturating_add(1),
                ..held.clone()
            };
            if is_discovered(held) {
                let alias = answered.as_bytes().to_vec();
                entry.metadata.insert(DISCOVERED.to_owned(), alias);
            }
            entry
        }
        Write::Ready { name, address } => {
            let version = held.map_or(1, |held| held.version.saturating_add(1));
            let entry = NodeState {
                name: (*name).to_owned(),
                address: address.clone(),
                status: NodeStatus::Alive as i32,
                version,
                metadata: HashMap::from([(DISCOVERED.to_owned(), Vec::new())]),
            };
            newer(table, own, &entry)?
        }
        Write::NotReady { .. } => {
            let held = held.filter(|held| {
                matches!(status_of(held), NodeStatus::Init | NodeStatus::Alive)
                    && (!is_discovered(held) || PodSight::reaches(own, held, write))
            })?;
            NodeState {
                status: NodeStatus::Suspected as i32,
                version: held.version.saturating_add(1),
                ..held.clone()
            }
        }
    };
    let own_pod = is_ready_pod(&entry) && own.is_some_and(|own| own.address == entry.address);
    (entry.name != self_name && !own_pod).then_some(entry)
}

fn member_word(held: Option<&NodeState>, answer: &NodeUpdate) -> NodeState {
    let mut metadata = held.map(|entry| entry.metadata.clone()).unwrap_or_default();
    metadata.remove(DISCOVERED);
    NodeState {
        name: answer.name.clone(),
        address: answer.address.clone(),
        status: answer.status,
        version: held.map_or(1, |entry| entry.version),
        metadata,
    }
}

fn newer(
    table: &BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    entry: &NodeState,
) -> Option<NodeState> {
    let Some(held) = table.get(&entry.name) else {
        return Some(entry.clone());
    };
    if !replaces(table, own, held, entry) {
        return None;
    }
    if matches!(status_of(entry), NodeStatus::Suspected | NodeStatus::Down) {
        if entry.address != held.address {
            return None;
        }
        // A missed pod probe cannot turn a confirmed member back into a discovery.
        if !is_discovered(held) && entry.metadata.get(DISCOVERED).is_some_and(Vec::is_empty) {
            return Some(NodeState {
                metadata: held.metadata.clone(),
                ..entry.clone()
            });
        }
    }
    Some(entry.clone())
}

fn replaces(
    table: &BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    held: &NodeState,
    incoming: &NodeState,
) -> bool {
    let later = incoming.version > held.version;
    if is_ready_pod(incoming) {
        if is_confirmed(held) {
            return false;
        }
        let same_pod = own
            .and_then(|own| own.metadata.get(&format!("{POD_PROBE}{}", held.name)))
            .and_then(|value| SocketReports::read(value))
            .is_some_and(|(_, address, _)| address == incoming.address);
        let changed = held.address != incoming.address;
        if same_pod && !changed && is_ready_pod(held) {
            return false;
        }
        let replaceable = member_behind(table, held).is_none_or(|member| !is_live(member));
        return later && (replaceable || (!same_pod && changed));
    }
    let same = incoming.version == held.version;
    let leave =
        status_of(incoming) == NodeStatus::Leaving && status_of(held) == NodeStatus::Suspected;
    let verdict = matches!(
        status_of(incoming),
        NodeStatus::Suspected | NodeStatus::Down
    );
    let word = is_discovered(held) && !is_discovered(incoming) && !verdict;
    later || (same && (leave || word))
}

/// A node's membership table, for a writer outside the mesh such as a watch of pods: its writes
/// happen only where the membership rule (`write_member`) lets them.
#[derive(Clone)]
pub struct MemberTable {
    state: ClusterState,
    self_name: String,
    membership: Option<Arc<watch::Sender<u64>>>,
}

impl MemberTable {
    pub fn new(state: ClusterState, self_name: impl Into<String>) -> Self {
        Self {
            state,
            self_name: self_name.into(),
            membership: None,
        }
    }

    pub(crate) fn with_membership_watch(mut self, membership: Arc<watch::Sender<u64>>) -> Self {
        self.membership = Some(membership);
        self
    }

    pub fn pod_ready(&self, name: &str, address: String) -> Option<Written> {
        self.write(Write::Ready { name, address })
    }

    pub fn pod_not_ready(&self, name: &str) -> Option<Written> {
        self.pod_not_ready_at(name, None)
    }

    pub fn pod_not_ready_at(&self, name: &str, socket: Option<String>) -> Option<Written> {
        self.write(Write::NotReady { name, socket })
    }

    pub fn pod_terminating(&self, name: &str, socket: Option<String>) -> Option<Written> {
        self.write(Write::Terminating { name, socket })
    }

    /// Records that the pod `name`, which took the name after waiting for it, is terminating at
    /// `socket`, and writes its confirmed member Down where the membership rule lets it.
    pub fn pod_seen_terminating(&self, name: &str, socket: Option<String>) -> Option<Written> {
        self.write(Write::SeenTerminating { name, socket })
    }

    /// Gives the pod `name`, which waited while another pod held the name and takes it at `socket`,
    /// the members it answered as there while it waited, so its end ends them.
    pub fn pod_took_name(&self, name: &str, socket: String) {
        self.pod_took_name_since(name, socket, 0);
    }

    /// As [`Self::pod_took_name`], adopting only provisional claims marked at or after `since`.
    pub fn pod_took_name_since(&self, name: &str, socket: String, since: u64) {
        self.write(Write::TookName {
            name,
            socket,
            since,
        });
    }

    /// Takes a claim mark of its own, after every claim confirmed before it; a waiting pod
    /// takes one when queued so deferred adoption skips claims confirmed before it waited.
    pub fn claim_mark() -> u64 {
        next_claim_mark()
    }

    pub fn pod_deleted(&self, name: &str) -> Option<Written> {
        self.write(Write::Deleted(name))
    }

    /// Ends the pod `name` that a new pod of that name replaced, so no answer to a probe of the old
    /// pod counts for the new one.
    pub fn pod_replaced(&self, name: &str) {
        self.write(Write::Replaced(name));
    }

    /// Ends the pod `name` that waited while another pod held the name, at `sockets` alone, so no
    /// answer to a probe sent there before counts.
    pub fn namesake_ended(&self, name: &str, sockets: Vec<String>) -> Option<Written> {
        self.write(Write::NamesakeEnded {
            name,
            sockets,
            terminating: false,
        })
    }

    /// Ends, as [`Self::namesake_ended`] does, the pod `name` that waited and starts to terminate
    /// at `sockets`, keeping the member its discovery answered as for its removal to end.
    pub fn namesake_terminating(&self, name: &str, sockets: Vec<String>) -> Option<Written> {
        self.write(Write::NamesakeEnded {
            name,
            sockets,
            terminating: true,
        })
    }

    /// Whether `address` is the one this node's own table entry carries (false while it has none).
    pub fn is_own_address(&self, address: &str) -> bool {
        self.state
            .read()
            .get(&self.self_name)
            .is_some_and(|own| own.address == address)
    }

    fn write(&self, write: Write<'_>) -> Option<Written> {
        let written = write_member(&mut self.state.write(), &self.self_name, write);
        if membership_changed(written.as_ref()) {
            if let Some(tx) = &self.membership {
                notify_membership(tx);
            }
        }
        written
    }
}

/// `crates/mesh/src/README.md` lists this format and every `how` spelling. The caller writes it
/// only when the status held before differs.
pub fn member_transition_line(entry: &NodeState, how: impl std::fmt::Display) -> String {
    format!(
        "Member {} is {:?} at version {} ({how})",
        entry.name,
        status_of(entry),
        entry.version
    )
}

#[cfg(test)]
#[path = "../tests/unit/membership/tests.rs"]
mod tests;
