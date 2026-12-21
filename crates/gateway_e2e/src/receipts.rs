use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

pub const REQUEST_ID_HEADER: &str = "x-request-id";
const MAX_SLUG_BYTES: usize = 32;
const UUID_LEN: usize = 36;
const MAX_INBOUND_ID_LEN: usize = 128;
const MAX_AMBIGUOUS_IDS_SHOWN: usize = 4;

/// Whether `value` meets the gateway middleware's inbound request-ID rule
/// (1 to 128 visible ASCII bytes, no whitespace).
pub(crate) fn is_acceptable_inbound_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_INBOUND_ID_LEN
        && value.bytes().all(|byte| (b'!'..=b'~').contains(&byte))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sent {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echoed_id: Option<String>,
    pub send: String,
    pub number: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub open: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub x_request_id_unselected: bool,
}

impl Sent {
    pub fn effective_id(&self) -> &str {
        self.echoed_id.as_deref().unwrap_or(&self.id)
    }

    fn rewrites_x_request_id(&self) -> bool {
        self.to.is_none() && !self.x_request_id_unselected
    }

    /// The wire key this request owns: `body.rid` (even empty), else a non-empty effective ID.
    pub(crate) fn wire_key(&self) -> Option<&str> {
        self.rid
            .as_deref()
            .or_else(|| Some(self.effective_id()).filter(|id| !id.is_empty()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Receipt {
    pub worker: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub seq: u64,
    pub arrived_unix_ns: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_request_id: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "ReceiptsRepr")]
pub struct Receipts {
    #[serde(skip)]
    next: u64,
    #[serde(skip)]
    reserved: BTreeSet<String>,
    #[serde(skip)]
    by_sent: Vec<Vec<Receipt>>,
    #[serde(skip)]
    ambiguous_notes: Vec<String>,
    #[serde(skip)]
    ambiguous_by_sent: Vec<Option<usize>>,
    #[serde(skip)]
    unowned: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sent: Vec<Sent>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_id: BTreeMap<String, Vec<Receipt>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmatched: Vec<Receipt>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ambiguous: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grpc: bool,
}

#[derive(Deserialize)]
struct ReceiptsRepr {
    #[serde(default)]
    sent: Vec<Sent>,
    #[serde(default)]
    by_id: BTreeMap<String, Vec<Receipt>>,
    #[serde(default)]
    unmatched: Vec<Receipt>,
    #[serde(default)]
    ambiguous: BTreeMap<String, String>,
    #[serde(default)]
    grpc: bool,
}

impl From<ReceiptsRepr> for Receipts {
    fn from(raw: ReceiptsRepr) -> Self {
        let mut receipts = Self {
            sent: raw.sent,
            by_id: raw.by_id,
            unmatched: raw.unmatched,
            ambiguous: raw.ambiguous,
            grpc: raw.grpc,
            ..Self::default()
        };
        let owners = owner_maps(&receipts.sent);
        let (notes, by_sent, unowned) = classify_ambiguity(
            &receipts.sent,
            &owners,
            &receipts.unmatched,
            receipts.grpc,
            None,
        );
        receipts.ambiguous_notes = notes;
        receipts.ambiguous_by_sent = by_sent;
        receipts.unowned = unowned;
        receipts
    }
}

impl Receipts {
    pub fn reserve(&mut self, id: impl Into<String>) {
        let id = id.into();
        for base in derived_bases(&id) {
            self.reserved.insert(base.to_string());
        }
        self.reserved.insert(id);
    }

    pub fn issue(
        &mut self,
        send: &str,
        number: u32,
        to: Option<&str>,
        open: bool,
        explicit_id: Option<&str>,
        rid: Option<&str>,
    ) -> String {
        let id = match explicit_id {
            Some(id) => {
                self.next += 1;
                self.reserve(id);
                id.to_string()
            }
            None => loop {
                self.next += 1;
                let candidate = generated_id(self.next, send);
                if !self.reserved.contains(&candidate)
                    && derived_bases(&candidate)
                        .iter()
                        .all(|base| !self.reserved.contains(*base))
                {
                    self.reserved.insert(candidate.clone());
                    break candidate;
                }
            },
        };
        if let Some(rid) = rid {
            self.reserve(rid);
        }
        self.ambiguous_by_sent.clear();
        self.unowned.clear();
        self.sent.push(Sent {
            id: id.clone(),
            echoed_id: None,
            send: send.to_string(),
            number,
            to: to.map(str::to_string),
            via: None,
            open,
            rid: rid.map(str::to_string),
            x_request_id_unselected: to.is_some(),
        });
        id
    }

    pub fn set_via(&mut self, send: &str, number: u32, via: Option<&str>) {
        if let Some(entry) = self
            .sent
            .iter_mut()
            .find(|entry| entry.send == send && entry.number == number)
        {
            entry.via = via.map(str::to_string);
        }
    }

    pub fn set_x_request_id_selected(&mut self, send: &str, number: u32, selected: bool) {
        if let Some(entry) = self
            .sent
            .iter_mut()
            .find(|entry| entry.send == send && entry.number == number)
        {
            self.ambiguous_by_sent.clear();
            self.unowned.clear();
            entry.x_request_id_unselected = !selected;
        }
    }

    /// Records the gateway-echoed `x-request-id` when it differs from the sent ID,
    /// keeping `Sent.id` stable as the per-request key.
    pub fn rebind(&mut self, send: &str, number: u32, echoed_id: &str) {
        if let Some(entry) = self
            .sent
            .iter_mut()
            .find(|entry| entry.send == send && entry.number == number)
        {
            self.ambiguous_by_sent.clear();
            self.unowned.clear();
            if entry.id == echoed_id {
                entry.echoed_id = None;
            } else {
                entry.echoed_id = Some(echoed_id.to_string());
                self.reserve(echoed_id);
            }
        }
    }

    pub fn ingest(&mut self, receipts: impl IntoIterator<Item = Receipt>) {
        self.by_id.clear();
        self.by_sent.clear();
        self.by_sent.resize_with(self.sent.len(), Vec::new);
        self.unmatched.clear();
        self.ambiguous.clear();
        self.ambiguous_notes.clear();
        self.ambiguous_by_sent.clear();

        let owners = owner_maps(&self.sent);
        for receipt in receipts {
            match resolve(
                &receipt,
                &owners.http,
                &owners.effective,
                &owners.wire,
                self.grpc,
            ) {
                Resolved::Matched(idx) => self.by_sent[idx].push(receipt),
                Resolved::AmbiguousKey(..)
                | Resolved::AmbiguousOverlap { .. }
                | Resolved::Unmatched => self.unmatched.push(receipt),
            }
        }
        self.unmatched
            .sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
        let (notes, by_sent, unowned) = classify_ambiguity(
            &self.sent,
            &owners,
            &self.unmatched,
            self.grpc,
            Some(&mut self.ambiguous),
        );
        self.ambiguous_notes = notes;
        self.ambiguous_by_sent = by_sent;
        self.unowned = unowned;
        for (idx, group) in self.by_sent.iter_mut().enumerate() {
            if group.is_empty() {
                continue;
            }
            group.sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
            let entry = &self.sent[idx];
            let key = if matches!(
                owners.sent.get(entry.id.as_str()),
                Some(Ownership::Unique(_))
            ) {
                entry.id.clone()
            } else {
                unique_bucket_key(entry, idx, &owners.sent, &owners.effective, &self.by_id)
            };
            self.by_id.insert(key, group.clone());
        }
    }

    pub fn ambiguity(&self, id: &str) -> Option<String> {
        if self.ambiguous_by_sent.len() == self.sent.len() {
            let mut first: Option<usize> = None;
            for (idx, entry) in self.sent.iter().enumerate() {
                if entry.id == id {
                    if let Some(first_idx) = first {
                        return self.ambiguous_by_sent[first_idx]
                            .and_then(|note| self.ambiguous_notes.get(note).cloned())
                            .or_else(|| {
                                Some(format!("request id `{id}` is shared by multiple requests"))
                            });
                    }
                    first = Some(idx);
                }
            }
            return match first {
                Some(my_idx) => self.ambiguous_by_sent[my_idx]
                    .and_then(|note| self.ambiguous_notes.get(note).cloned()),
                None => self.ambiguous.get(id).cloned(),
            };
        }
        let mut own = None;
        for (idx, entry) in self.sent.iter().enumerate() {
            if entry.id == id {
                if own.is_some() {
                    return self.ambiguous.get(id).cloned().or_else(|| {
                        Some(format!("request id `{id}` is shared by multiple requests"))
                    });
                }
                own = Some((idx, entry));
            }
        }
        let (my_idx, entry) = own?;
        let effective = entry.effective_id();
        let shared = self
            .sent
            .iter()
            .enumerate()
            .any(|(idx, other)| idx != my_idx && other.effective_id() == effective);
        if shared {
            return self.ambiguous.get(effective).cloned().or_else(|| {
                Some(format!(
                    "effective request id `{effective}` is shared by multiple requests"
                ))
            });
        }
        self.ambiguous.get(id).cloned()
    }

    pub fn of(&self, id: &str) -> &[Receipt] {
        self.by_id.get(id).map_or(&[], Vec::as_slice)
    }

    /// Unowned receipts that could belong to `id`; empty if `id` already has one.
    pub fn unowned_for(&self, id: &str) -> impl Iterator<Item = &Receipt> {
        let idx = self.of(id).is_empty().then_some(self.unowned.as_slice());
        idx.into_iter()
            .flatten()
            .filter_map(|&i| self.unmatched.get(i))
    }

    pub fn attempts(&self, id: &str) -> usize {
        self.of(id).len()
    }

    pub fn workers_of(&self, id: &str) -> Vec<&str> {
        self.of(id)
            .iter()
            .map(|receipt| receipt.worker.as_str())
            .collect()
    }

    pub fn receipts_of_sent(&self, idx: usize) -> &[Receipt] {
        if self.by_sent.len() == self.sent.len() {
            self.by_sent.get(idx).map_or(&[], Vec::as_slice)
        } else {
            self.sent.get(idx).map_or(&[], |entry| self.of(&entry.id))
        }
    }

    /// Counts unmatched receipts for `worker` accepted by `keep_receipt` whose every
    /// candidate send accepted by `include_send` satisfies `pred`.
    pub(crate) fn count_unmatched_where(
        &self,
        worker: &str,
        include_send: impl Fn(usize, &Sent) -> bool,
        mut keep_receipt: impl FnMut(&Receipt) -> bool,
        pred: impl Fn(usize) -> bool,
    ) -> u64 {
        if !self.unmatched.iter().any(|r| r.worker == worker) {
            return 0;
        }
        let (mut http, mut eff, mut wire) = (HashMap::new(), HashMap::new(), HashMap::new());
        let (mut http_ok, mut eff_ok, mut wire_ok) =
            (HashMap::new(), HashMap::new(), HashMap::new());
        for (idx, entry) in self.sent.iter().enumerate() {
            if !include_send(idx, entry) {
                continue;
            }
            let ok = pred(idx);
            each_http_key(entry, |k| {
                record_owner(&mut http, k, idx);
                *http_ok.entry(k).or_insert(true) &= ok;
            });
            record_owner(&mut eff, entry.effective_id(), idx);
            *eff_ok.entry(entry.effective_id()).or_insert(true) &= ok;
            if let Some(k) = entry.wire_key() {
                record_owner(&mut wire, k, idx);
                *wire_ok.entry(k).or_insert(true) &= ok;
            }
        }
        self.unmatched
            .iter()
            .filter(|r| r.worker == worker && keep_receipt(r))
            .filter(|r| match resolve(r, &http, &eff, &wire, self.grpc) {
                Resolved::Matched(i) => pred(i),
                Resolved::AmbiguousKey(k, _, AmbiguousKind::Http) => http_ok.get(k) == Some(&true),
                Resolved::AmbiguousKey(k, _, AmbiguousKind::Effective) => {
                    eff_ok.get(k) == Some(&true)
                }
                Resolved::AmbiguousKey(k, _, AmbiguousKind::Wire) => wire_ok.get(k) == Some(&true),
                Resolved::AmbiguousOverlap {
                    uniques, shared, ..
                } => {
                    (!uniques.is_empty() || !shared.is_empty())
                        && uniques.iter().all(|&i| pred(i))
                        && shared.iter().all(|(k, _)| wire_ok.get(k) == Some(&true))
                }
                Resolved::Unmatched => false,
            })
            .count() as u64
    }

    /// A request's receipts, or an error when they cannot be correlated (stale index,
    /// ambiguity, empty gRPC `body.rid`, or an ID the gateway replaces).
    pub(crate) fn correlation_of(&self, send: &str, number: u32) -> Result<&[Receipt], String> {
        let n = self.sent.len();
        if self.by_sent.len() != n || self.ambiguous_by_sent.len() != n {
            return Err("receipts are not indexed".into());
        }
        let i = self
            .sent
            .iter()
            .position(|e| e.send == send && e.number == number)
            .ok_or_else(|| format!("request {} was not recorded", number + 1))?;
        if let Some(note) = self.ambiguous_by_sent[i] {
            return Err(self.ambiguous_notes[note].clone());
        }
        let entry = &self.sent[i];
        let id = entry.effective_id();
        if self.grpc && entry.rid.as_deref() == Some("") {
            return Err("empty `body.rid`".into());
        }
        if !is_acceptable_inbound_id(id) {
            return Err(format!("request id `{id}` is replaced by the gateway"));
        }
        Ok(self.by_sent[i].as_slice())
    }

    pub fn of_send<'a>(&'a self, send: &'a str) -> impl Iterator<Item = (&'a Sent, &'a [Receipt])> {
        self.sent
            .iter()
            .enumerate()
            .filter(move |(_, entry)| entry.send == send)
            .map(move |(idx, entry)| (entry, self.receipts_of_sent(idx)))
    }

    pub fn gateway_sent(&self) -> impl Iterator<Item = &Sent> {
        self.sent.iter().filter(|entry| entry.to.is_none())
    }

    pub fn gateway_sent_via<'a>(
        &'a self,
        gateway: &'a str,
        is_first: bool,
    ) -> impl Iterator<Item = &'a Sent> {
        self.gateway_sent()
            .filter(move |entry| match entry.via.as_deref() {
                Some(via) => via == gateway,
                None => is_first,
            })
    }

    pub fn total_received(&self) -> usize {
        let matched: usize = self.by_id.values().map(Vec::len).sum();
        matched + self.unmatched.len()
    }
}

fn generated_id(seq: u64, send: &str) -> String {
    let slug: String = send
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(MAX_SLUG_BYTES)
        .collect();
    if slug.is_empty() {
        format!("e2e-{seq}")
    } else {
        format!("e2e-{seq}-{slug}")
    }
}

struct OwnerMaps<'a> {
    sent: HashMap<&'a str, Ownership>,
    effective: HashMap<&'a str, Ownership>,
    http: HashMap<&'a str, Ownership>,
    wire: HashMap<&'a str, Ownership>,
}

fn each_http_key<'a>(entry: &'a Sent, mut f: impl FnMut(&'a str)) {
    f(entry.id.as_str());
    let trimmed = entry.id.trim_matches([' ', '\t']);
    if trimmed != entry.id && (!entry.rewrites_x_request_id() || is_acceptable_inbound_id(trimmed))
    {
        f(trimmed);
    } else if entry.rewrites_x_request_id() && !is_acceptable_inbound_id(trimmed) {
        if let Some(echoed) = entry.echoed_id.as_deref() {
            f(echoed);
        }
    }
}

fn owner_maps(sent: &[Sent]) -> OwnerMaps<'_> {
    let mut owners = OwnerMaps {
        sent: HashMap::new(),
        effective: HashMap::new(),
        http: HashMap::new(),
        wire: HashMap::new(),
    };
    for (idx, entry) in sent.iter().enumerate() {
        record_owner(&mut owners.sent, entry.id.as_str(), idx);
        record_owner(&mut owners.effective, entry.effective_id(), idx);
        each_http_key(entry, |k| record_owner(&mut owners.http, k, idx));
        if let Some(wire_key) = entry.wire_key() {
            record_owner(&mut owners.wire, wire_key, idx);
        }
    }
    owners
}

fn classify_ambiguity(
    sent: &[Sent],
    owners: &OwnerMaps<'_>,
    unmatched: &[Receipt],
    grpc: bool,
    mut public_map: Option<&mut BTreeMap<String, String>>,
) -> (Vec<String>, Vec<Option<usize>>, Vec<usize>) {
    let mut notes = Vec::new();
    let mut by_sent = vec![None; sent.len()];
    let mut unowned = Vec::new();
    let mut ambiguous_sent_keys: HashMap<&str, usize> = HashMap::new();
    let mut ambiguous_effective_keys: HashMap<&str, usize> = HashMap::new();
    let mut ambiguous_http_keys: HashMap<&str, usize> = HashMap::new();
    let mut ambiguous_wire_keys: HashMap<&str, usize> = HashMap::new();

    for (&key, &ownership) in &owners.sent {
        if let Ownership::Shared {
            first,
            shown,
            total,
            ..
        } = ownership
        {
            let note = format_shared_note("request id", key, sent, &first[..shown], total);
            let note_idx = notes.len();
            notes.push(note.clone());
            if let Some(map) = public_map.as_deref_mut() {
                map.entry(key.to_string()).or_insert(note);
            }
            ambiguous_sent_keys.insert(key, note_idx);
        }
    }
    for (&key, &ownership) in &owners.effective {
        if let Ownership::Shared {
            first,
            shown,
            total,
            ..
        } = ownership
        {
            let note =
                format_shared_note("effective request id", key, sent, &first[..shown], total);
            let note_idx = notes.len();
            notes.push(note.clone());
            if let Some(map) = public_map.as_deref_mut() {
                map.entry(key.to_string()).or_insert(note);
            }
            ambiguous_effective_keys.insert(key, note_idx);
        }
    }

    for (idx, receipt) in unmatched.iter().enumerate() {
        match resolve(receipt, &owners.http, &owners.effective, &owners.wire, grpc) {
            Resolved::AmbiguousKey(key, ownership, kind) => {
                let target = match kind {
                    AmbiguousKind::Http => &mut ambiguous_http_keys,
                    AmbiguousKind::Effective => &mut ambiguous_effective_keys,
                    AmbiguousKind::Wire => &mut ambiguous_wire_keys,
                };
                if !target.contains_key(key) {
                    if let Ownership::Shared {
                        first,
                        shown,
                        total,
                        ..
                    } = ownership
                    {
                        let note =
                            format_shared_note(kind.label(), key, sent, &first[..shown], total);
                        let note_idx = notes.len();
                        notes.push(note.clone());
                        if let Some(map) = public_map.as_deref_mut() {
                            map.entry(key.to_string()).or_insert(note);
                        }
                        target.insert(key, note_idx);
                    }
                }
            }
            Resolved::AmbiguousOverlap {
                wire,
                uniques,
                shared,
            } => {
                for (key, ownership) in &shared {
                    if !ambiguous_wire_keys.contains_key(key) {
                        if let Ownership::Shared {
                            first,
                            shown,
                            total,
                            ..
                        } = *ownership
                        {
                            let note = format_shared_note(
                                "gRPC wire id",
                                key,
                                sent,
                                &first[..shown],
                                total,
                            );
                            let note_idx = notes.len();
                            notes.push(note.clone());
                            if let Some(map) = public_map.as_deref_mut() {
                                map.entry((*key).to_string()).or_insert(note);
                            }
                            ambiguous_wire_keys.insert(key, note_idx);
                        }
                    }
                }
                if uniques.iter().any(|&idx| by_sent[idx].is_none()) {
                    let note = format_overlap_note(wire, sent, &uniques, &shared);
                    let note_idx = notes.len();
                    notes.push(note.clone());
                    for &idx in &uniques {
                        by_sent[idx].get_or_insert(note_idx);
                        if let Some(map) = public_map.as_deref_mut() {
                            map.entry(sent[idx].id.clone())
                                .or_insert_with(|| note.clone());
                        }
                    }
                }
            }
            Resolved::Unmatched => unowned.push(idx),
            Resolved::Matched(_) => {}
        }
    }

    for (idx, entry) in sent.iter().enumerate() {
        if by_sent[idx].is_some() {
            continue;
        }
        let mut http_note = None;
        each_http_key(entry, |k| {
            if http_note.is_none() {
                http_note = ambiguous_http_keys.get(k);
            }
        });
        let note_idx = ambiguous_sent_keys
            .get(entry.id.as_str())
            .or_else(|| ambiguous_effective_keys.get(entry.effective_id()))
            .or(http_note)
            .or_else(|| {
                entry
                    .wire_key()
                    .and_then(|key| ambiguous_wire_keys.get(key))
            });
        if let Some(&note_idx) = note_idx {
            by_sent[idx] = Some(note_idx);
        }
    }

    (notes, by_sent, unowned)
}

#[derive(Clone, Copy)]
enum Ownership {
    Unique(usize),
    Shared {
        first: [usize; MAX_AMBIGUOUS_IDS_SHOWN],
        shown: usize,
        total: usize,
        last: usize,
    },
}

fn record_owner<'a>(map: &mut HashMap<&'a str, Ownership>, key: &'a str, idx: usize) {
    map.entry(key)
        .and_modify(|entry| match entry {
            Ownership::Unique(existing) if *existing == idx => {}
            Ownership::Unique(existing) => {
                let mut first = [0; MAX_AMBIGUOUS_IDS_SHOWN];
                first[0] = *existing;
                first[1] = idx;
                *entry = Ownership::Shared {
                    first,
                    shown: 2,
                    total: 2,
                    last: idx,
                };
            }
            Ownership::Shared {
                first,
                shown,
                total,
                last,
            } => {
                if *last != idx {
                    if *shown < MAX_AMBIGUOUS_IDS_SHOWN {
                        first[*shown] = idx;
                        *shown += 1;
                    }
                    *total += 1;
                    *last = idx;
                }
            }
        })
        .or_insert(Ownership::Unique(idx));
}

fn format_shared_note(
    kind: &str,
    key: &str,
    sent: &[Sent],
    first: &[usize],
    total: usize,
) -> String {
    let sample: Vec<&str> = first.iter().map(|&idx| sent[idx].id.as_str()).collect();
    if total > sample.len() {
        format!(
            "{kind} `{key}` is shared by {total} requests ({}, +{} more)",
            sample.join(", "),
            total - sample.len()
        )
    } else {
        format!(
            "{kind} `{key}` is shared by {total} requests ({})",
            sample.join(", ")
        )
    }
}

fn format_overlap_note(
    wire: &str,
    sent: &[Sent],
    uniques: &[usize],
    shared: &[(&str, Ownership)],
) -> String {
    let mut sample: Vec<usize> = Vec::with_capacity(MAX_AMBIGUOUS_IDS_SHOWN);
    let mut total = uniques.len();
    for &idx in uniques {
        if sample.len() < MAX_AMBIGUOUS_IDS_SHOWN && !sample.contains(&idx) {
            sample.push(idx);
        }
    }
    for &(_, ownership) in shared {
        if let Ownership::Shared {
            first,
            shown,
            total: group_total,
            ..
        } = ownership
        {
            total += group_total;
            for &idx in &first[..shown] {
                if sample.len() < MAX_AMBIGUOUS_IDS_SHOWN && !sample.contains(&idx) {
                    sample.push(idx);
                }
            }
        }
    }
    let ids: Vec<&str> = sample.iter().map(|&idx| sent[idx].id.as_str()).collect();
    if total > ids.len() {
        format!(
            "receipt `{wire}` matches {total} requests ({}, +{} more)",
            ids.join(", "),
            total - ids.len()
        )
    } else {
        format!(
            "receipt `{wire}` matches multiple requests ({})",
            ids.join(", ")
        )
    }
}

#[derive(Clone, Copy)]
enum AmbiguousKind {
    Http,
    Effective,
    Wire,
}

impl AmbiguousKind {
    fn label(self) -> &'static str {
        match self {
            Self::Http => "request id",
            Self::Effective => "effective request id",
            Self::Wire => "gRPC wire id",
        }
    }
}

fn unique_bucket_key(
    entry: &Sent,
    idx: usize,
    sent_id_owners: &HashMap<&str, Ownership>,
    effective_id_owners: &HashMap<&str, Ownership>,
    by_id: &BTreeMap<String, Vec<Receipt>>,
) -> String {
    let taken = |candidate: &str| {
        sent_id_owners.contains_key(candidate)
            || effective_id_owners.contains_key(candidate)
            || by_id.contains_key(candidate)
    };
    let base = format!("{}#{}", entry.send, entry.number);
    if !taken(&base) {
        return base;
    }
    let indexed = format!("{base}@{idx}");
    if !taken(&indexed) {
        return indexed;
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{indexed}-{suffix}");
        if !taken(&candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

enum Resolved<'s, 'r> {
    Matched(usize),
    AmbiguousKey(&'s str, Ownership, AmbiguousKind),
    AmbiguousOverlap {
        wire: &'r str,
        uniques: Vec<usize>,
        shared: Vec<(&'s str, Ownership)>,
    },
    Unmatched,
}

fn resolve<'s, 'r>(
    receipt: &'r Receipt,
    http_owners: &HashMap<&'s str, Ownership>,
    effective_id_owners: &HashMap<&'s str, Ownership>,
    wire_owners: &HashMap<&'s str, Ownership>,
    grpc: bool,
) -> Resolved<'s, 'r> {
    if let Some(id) = receipt.x_request_id.as_deref() {
        if let Some((&key, &ownership)) = http_owners.get_key_value(id) {
            return match ownership {
                Ownership::Unique(one) => Resolved::Matched(one),
                shared @ Ownership::Shared { .. } => {
                    Resolved::AmbiguousKey(key, shared, AmbiguousKind::Http)
                }
            };
        }
        if let Some((&key, &ownership)) = effective_id_owners.get_key_value(id) {
            return match ownership {
                Ownership::Unique(one) => Resolved::Matched(one),
                shared @ Ownership::Shared { .. } => {
                    Resolved::AmbiguousKey(key, shared, AmbiguousKind::Effective)
                }
            };
        }
    }
    if !grpc && receipt.request_id.is_empty() {
        return Resolved::Unmatched;
    }
    resolve_wire_id(&receipt.request_id, wire_owners)
}

// gRPC routers append `-{uuid}` (and pair/encode/batch suffixes) to inbound IDs.
fn resolve_wire_id<'s, 'r>(
    wire: &'r str,
    wire_owners: &HashMap<&'s str, Ownership>,
) -> Resolved<'s, 'r> {
    let mut uniques = Vec::new();
    let mut shared = Vec::new();
    for candidate in std::iter::once(wire).chain(wire_bases(wire, true)) {
        if let Some((&key, &ownership)) = wire_owners.get_key_value(candidate) {
            match ownership {
                Ownership::Unique(idx) => {
                    if !uniques.contains(&idx) {
                        uniques.push(idx);
                    }
                }
                Ownership::Shared { .. } => {
                    if !shared.iter().any(|(seen, _)| *seen == key) {
                        shared.push((key, ownership));
                    }
                }
            }
        }
    }
    if shared.is_empty() {
        match uniques.as_slice() {
            [] => Resolved::Unmatched,
            [one] => Resolved::Matched(*one),
            _ => {
                uniques.sort_unstable();
                Resolved::AmbiguousOverlap {
                    wire,
                    uniques,
                    shared,
                }
            }
        }
    } else if shared.len() == 1 && uniques.is_empty() {
        Resolved::AmbiguousKey(shared[0].0, shared[0].1, AmbiguousKind::Wire)
    } else {
        uniques.sort_unstable();
        Resolved::AmbiguousOverlap {
            wire,
            uniques,
            shared,
        }
    }
}

/// Non-empty base IDs that SMG's gRPC routers turn into `text` by appending pair, sub-request,
/// UUID, encode or batch suffixes; `resolve_wire_id` also tries the empty base.
pub(crate) fn derived_bases(text: &str) -> Vec<&str> {
    wire_bases(text, false)
}

fn wire_bases<'a>(text: &'a str, empty: bool) -> Vec<&'a str> {
    let mut bases = Vec::new();
    let mut push = |candidate: &'a str| {
        if (empty || !candidate.is_empty()) && candidate != text && !bases.contains(&candidate) {
            bases.push(candidate);
        }
    };
    let mut current = text;
    if let Some(stripped) = current
        .strip_suffix("-prefill")
        .or_else(|| current.strip_suffix("-decode"))
    {
        push(stripped);
        current = stripped;
    }
    if let Some(before_sub) = strip_digits_suffix(current) {
        if let Some(base) = strip_uuid_suffix(before_sub) {
            push(base);
            if let Some(before_batch) = strip_batch_suffix(base) {
                push(before_batch);
            }
        }
    }
    if let Some(base) = strip_uuid_suffix(current) {
        push(base);
        current = base;
    }
    if let Some(before_encode) = current.strip_suffix("-encode") {
        push(before_encode);
        if let Some(base) = strip_uuid_suffix(before_encode) {
            push(base);
            if let Some(before_batch) = strip_batch_suffix(base) {
                push(before_batch);
            }
        } else if let Some(before_batch) = strip_batch_suffix(before_encode) {
            push(before_batch);
        }
    }
    if let Some(before_batch) = strip_batch_suffix(current) {
        push(before_batch);
    }
    bases
}

fn strip_uuid_suffix(text: &str) -> Option<&str> {
    let prefix_len = text.len().checked_sub(UUID_LEN + 1)?;
    let (base, tail) = text.split_at_checked(prefix_len)?;
    let uuid = tail.strip_prefix('-')?;
    is_uuid(uuid).then_some(base)
}

fn is_uuid(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != UUID_LEN {
        return false;
    }
    bytes.iter().enumerate().all(|(index, byte)| match index {
        8 | 13 | 18 | 23 => *byte == b'-',
        _ => byte.is_ascii_hexdigit(),
    })
}

fn strip_digits_suffix(text: &str) -> Option<&str> {
    let (base, digits) = text.rsplit_once('-')?;
    (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())).then_some(base)
}

fn strip_batch_suffix(text: &str) -> Option<&str> {
    let (base, sub) = text.rsplit_once("-p")?;
    (!sub.is_empty() && sub.bytes().all(|byte| byte.is_ascii_digit())).then_some(base)
}

#[cfg(test)]
#[path = "../tests/unit/receipts/tests.rs"]
mod tests;
