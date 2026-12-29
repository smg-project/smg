//! Reads the video stream metadata the probe tool reports for an MP4 / MOV from the container's
//! tables; any shape not checked to match the probe returns `None` and keeps the probe process.

use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

const MAX_MOOV_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ADMISSION_MOOV_BYTES: usize = 1024 * 1024;
const MAX_ADMISSION_FRAMES: usize = MAX_ADMISSION_MOOV_BYTES * 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContainerVideoInfo {
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The track's media duration, in `timescale` units per second.
    pub(crate) duration_ts: u64,
    pub(crate) timescale: u32,
    pub(crate) frame_rate: (u64, u64),
    pub(crate) frame_count: u64,
    pub(crate) movie_duration_ts: u64,
    pub(crate) movie_timescale: u32,
    pub(crate) single_h264_track: bool,
}

impl ContainerVideoInfo {
    /// Seconds as the probe tool prints a time: the ticks times the time
    /// base, written with six decimals and read back.
    fn seconds(ticks: u64, timescale: u32) -> Option<f64> {
        if timescale == 0 {
            return None;
        }
        let value = ticks as f64 * (1.0 / f64::from(timescale));
        let printed = format!("{value:.6}");
        printed
            .parse::<f64>()
            .ok()
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
    }

    pub(crate) fn stream_duration_seconds(&self) -> Option<f64> {
        Self::seconds(self.duration_ts, self.timescale)
    }

    pub(crate) fn movie_duration_seconds(&self) -> Option<f64> {
        Self::seconds(self.movie_duration_ts, self.movie_timescale)
    }

    pub(crate) fn frames_per_second(&self) -> Option<f64> {
        let (num, den) = self.frame_rate;
        let ratio = num as f64 / den as f64;
        (ratio.is_finite() && ratio > 0.0).then_some(ratio)
    }
}

pub(crate) fn read(path: &Path) -> io::Result<Option<ContainerVideoInfo>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut offset = 0u64;
    let mut first = true;
    while offset + 8 <= len {
        file.seek(SeekFrom::Start(offset))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8])?;
        let mut size = u64::from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        let kind = [header[4], header[5], header[6], header[7]];
        let mut header_len = 8u64;
        if size == 1 {
            file.read_exact(&mut header[8..16])?;
            size = u64::from_be_bytes([
                header[8], header[9], header[10], header[11], header[12], header[13], header[14],
                header[15],
            ]);
            header_len = 16;
        } else if size == 0 {
            size = len - offset;
        }
        // `checked_add`: a crafted 64-bit size that wraps the sum would otherwise
        // pass the bound and send the walk back to the start, forever.
        if size < header_len || offset.checked_add(size).is_none_or(|end| end > len) {
            return Ok(None);
        }
        if first {
            if &kind != b"ftyp" {
                return Ok(None);
            }
            first = false;
        }
        if &kind == b"moov" {
            let payload = size - header_len;
            if payload > MAX_MOOV_BYTES {
                return Ok(None);
            }
            let mut moov = vec![0u8; payload as usize];
            file.read_exact(&mut moov)?;
            return Ok(parse_moov(&moov));
        }
        offset += size;
    }
    Ok(None)
}

fn parse_boxes(data: &[u8], strict: bool) -> Option<Vec<([u8; 4], &[u8])>> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset + 8 <= data.len() {
        let mut size = u32::from_be_bytes(data[offset..offset + 4].try_into().ok()?) as usize;
        let kind: [u8; 4] = data[offset + 4..offset + 8].try_into().ok()?;
        let mut header = 8usize;
        if size == 1 {
            let large = u64::from_be_bytes(data.get(offset + 8..offset + 16)?.try_into().ok()?);
            size = usize::try_from(large).ok()?;
            header = 16;
        } else if size == 0 {
            if strict {
                return None;
            }
            size = data.len() - offset;
        }
        if size < header || offset.checked_add(size).is_none_or(|end| end > data.len()) {
            return None;
        }
        out.push((kind, &data[offset + header..offset + size]));
        offset += size;
    }
    (!strict || offset == data.len()).then_some(out)
}

fn boxes(data: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    parse_boxes(data, false)
}

fn strict_boxes(data: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    parse_boxes(data, true)
}

fn child<'a>(list: &[([u8; 4], &'a [u8])], kind: [u8; 4]) -> Option<&'a [u8]> {
    list.iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, payload)| *payload)
}

/// The `kind` box of `list` if it holds at most one: `Some(None)` when it
/// holds none, `None` when it holds several.
fn sole_child<'a>(list: &[([u8; 4], &'a [u8])], kind: [u8; 4]) -> Option<Option<&'a [u8]>> {
    let mut found = list
        .iter()
        .filter(|(k, _)| *k == kind)
        .map(|(_, payload)| *payload);
    let first = found.next();
    found.next().is_none().then_some(first)
}

fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    data.get(at..at + 4)
        .map(|bytes| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn be_u64(data: &[u8], at: usize) -> Option<u64> {
    data.get(at..at + 8).map(|bytes| {
        u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    })
}

fn be_u16(data: &[u8], at: usize) -> Option<u16> {
    data.get(at..at + 2)
        .map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn header_timescale_duration(payload: &[u8]) -> Option<(u32, u64)> {
    match payload.first()? {
        0 => Some((be_u32(payload, 12)?, u64::from(be_u32(payload, 16)?))),
        1 => Some((be_u32(payload, 20)?, be_u64(payload, 24)?)),
        _ => None,
    }
}

/// The demuxer holds a time scale in a signed 32-bit integer and puts 1 in place of one that is not
/// positive (zero, or past `i32::MAX`).
fn time_scale_kept(time_scale: u32) -> bool {
    i32::try_from(time_scale).is_ok_and(|time_scale| time_scale > 0)
}

/// Only an audio handler stops the demuxer from reading a video sample entry as a video stream.
fn sole_audio_handler(trak: &[u8]) -> bool {
    let Some(trak) = boxes(trak) else {
        return false;
    };
    if trak.iter().any(|(kind, _)| kind == b"trak") {
        return false;
    }
    let Some(Some(mdia)) = sole_child(&trak, *b"mdia") else {
        return false;
    };
    let Some(mdia) = boxes(mdia) else {
        return false;
    };
    let Some(Some(hdlr)) = sole_child(&mdia, *b"hdlr") else {
        return false;
    };
    hdlr.get(8..12) == Some(b"soun")
}

/// Bounded video track summary parsed from an ISO BMFF `moov` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionTrack {
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    timescale: u32,
    durations: [u64; 3],
}

impl AdmissionTrack {
    /// Deduplicated candidate FPS from `stts`, `stts`+`ctts` span, and `mdhd`.
    pub fn frame_rates(&self) -> impl Iterator<Item = f64> + '_ {
        self.durations
            .iter()
            .enumerate()
            .filter(|&(i, ticks)| !self.durations[..i].contains(ticks))
            .map(|(_, &ticks)| {
                let num = u128::from(self.timescale) * self.frames as u128;
                let ticks = u128::from(ticks);
                let g = gcd_u128(num, ticks);
                (num / g) as f64 / (ticks / g) as f64
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackTiming {
    samples: u64,
    first: i128,
    last_start: i128,
    last: i128,
    span: u64,
    max_delta: u64,
}

fn sample_runs(table: &[u8]) -> Option<std::slice::Iter<'_, [u8; 8]>> {
    let entries = be_u32(table, 4)? as usize;
    let (runs, tail) = table.get(8..)?.as_chunks::<8>();
    (entries != 0 && entries == runs.len() && tail.is_empty()).then(|| runs.iter())
}

// Walk the intersections of the decode-time and composition-offset runs.
// No allocation or loop is proportional to a declared sample count.
fn track_timing(stts: &[u8], ctts: Option<&[u8]>, frames: usize) -> Option<TrackTiming> {
    if stts.first() != Some(&0) {
        return None;
    }
    let (mut offsets, signed) = match ctts {
        Some(table) if matches!(table.first(), Some(0 | 1)) => {
            (Some(sample_runs(table)?), table[0] == 1)
        }
        Some(_) => return None,
        None => (None, false),
    };
    let mut left = 0;
    let mut offset = 0i64;
    let mut count = 0usize;
    let mut ticks = 0u64;
    let mut max_delta = 0;
    let mut first = i128::MAX;
    let mut last_start = i128::MIN;
    let mut last = i128::MIN;
    for run in sample_runs(stts)? {
        let mut n = be_u32(run, 0)? as usize;
        let delta = u64::from(be_u32(run, 4)?);
        count = count.checked_add(n)?;
        if n == 0 || count > frames || delta == 0 || delta > i32::MAX as u64 {
            return None;
        }
        max_delta = max_delta.max(delta);
        while n > 0 {
            if left == 0 {
                if let Some(runs) = &mut offsets {
                    let entry = runs.next()?;
                    left = be_u32(entry, 0)? as usize;
                    if left == 0 {
                        return None;
                    }
                    let raw = be_u32(entry, 4)?;
                    offset = if signed {
                        i64::from(raw as i32)
                    } else if raw <= i32::MAX as u32 {
                        i64::from(raw)
                    } else {
                        return None;
                    };
                } else {
                    left = n;
                }
            }
            let len = n.min(left);
            first = first.min(i128::from(ticks) + i128::from(offset));
            ticks = ticks.checked_add((len as u64).checked_mul(delta)?)?;
            let end = i128::from(ticks) + i128::from(offset);
            last_start = last_start.max(end - i128::from(delta));
            last = last.max(end);
            n -= len;
            left -= len;
        }
    }
    if count != frames || left != 0 || offsets.is_some_and(|mut it| it.next().is_some()) {
        return None;
    }
    Some(TrackTiming {
        samples: ticks,
        first,
        last_start,
        last,
        span: u64::try_from(last - first).ok()?,
        max_delta,
    })
}

fn sample_count(stsz: Option<&[u8]>, stz2: Option<&[u8]>) -> Option<usize> {
    let (table, bits) = match (stsz, stz2) {
        (Some(table), None) => (table, if be_u32(table, 4)? == 0 { 32 } else { 0 }),
        (None, Some(table)) => (
            table,
            match table.get(7)? {
                4 | 8 | 16 => usize::from(table[7]),
                _ => return None,
            },
        ),
        _ => return None,
    };
    if table.first() != Some(&0) {
        return None;
    }
    let frames = be_u32(table, 8)? as usize;
    (frames > 0
        && frames <= MAX_ADMISSION_FRAMES
        && table.len() == 12 + (frames * bits).div_ceil(8))
    .then_some(frames)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanParent {
    Moov,
    Trak,
    Edts,
    Mdia,
    Minf,
    Stbl,
    Other,
}

const AUDIO_SAMPLE_ENTRIES: &[[u8; 4]] = &[
    *b"mp4a", *b"Opus", *b"ac-3", *b"ec-3", *b"fLaC", *b"alac", *b"lpcm", *b"sowt", *b"twos",
    *b"in24", *b"in32", *b"fl32", *b"fl64", *b"raw ", *b"ulaw", *b"alaw", *b"samr", *b"sawb",
    *b"mlpa", *b"dtsc", *b"dtse", *b"dtsh", *b"dtsl",
];

fn strict_meta_children(payload: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    let (children, qt) = if let Some(rest) = payload.strip_prefix(&[0, 0, 0, 0]) {
        (strict_boxes(rest)?, false)
    } else {
        (strict_boxes(payload)?, true)
    };
    if children.is_empty() {
        return Some(children);
    }
    // FFmpeg's mov_read_meta scans forward for `hdlr`; require it first for identical framing.
    let (first_kind, first_payload) = children[0];
    if first_kind != *b"hdlr"
        || first_payload.first() != Some(&0)
        || !matches!(first_payload.get(8..12), Some(b"mdir" | b"mdta"))
    {
        return None;
    }
    if qt
        && !children.iter().all(|(kind, _)| {
            matches!(
                kind,
                b"hdlr" | b"ilst" | b"mdta" | b"ctry" | b"lang" | b"free" | b"skip"
            )
        })
    {
        return None;
    }
    Some(children)
}

fn has_nested_movie_box(kind: [u8; 4], payload: &[u8], parent: ScanParent, depth: usize) -> bool {
    if depth == 0
        || matches!(
            &kind,
            b"trak"
                | b"moov"
                | b"hoov"
                | b"cmov"
                | b"mvex"
                | b"moof"
                | b"traf"
                | b"trex"
                | b"tfhd"
                | b"tfdt"
                | b"trun"
                | b"sidx"
                | b"wave"
                | b"iinf"
                | b"infe"
                | b"iloc"
                | b"pitm"
                | b"iref"
                | b"covr"
                | b"keys"
        )
    {
        return true;
    }
    let misplaced = match &kind {
        b"mvhd" => parent != ScanParent::Moov,
        b"edts" | b"mdia" => parent != ScanParent::Trak,
        b"elst" => parent != ScanParent::Edts,
        b"mdhd" | b"hdlr" | b"minf" => parent != ScanParent::Mdia,
        b"stbl" | b"vmhd" => parent != ScanParent::Minf,
        b"stsd" | b"stts" | b"ctts" | b"stsz" | b"stz2" => parent != ScanParent::Stbl,
        _ => false,
    };
    if misplaced {
        return true;
    }
    if kind == *b"meta" {
        return strict_meta_children(payload).is_none_or(|sub| {
            !sub.is_empty() && contains_nested_movie_box(&sub[1..], ScanParent::Other, depth - 1)
        });
    }
    let next_parent = match &kind {
        b"edts" => Some(ScanParent::Edts),
        b"mdia" => Some(ScanParent::Mdia),
        b"minf" => Some(ScanParent::Minf),
        b"stbl" => Some(ScanParent::Stbl),
        b"udta" | b"dinf" | b"ilst" | b"sinf" | b"schi" | b"tref" | b"rmra" | b"rmda" | b"gmhd"
        | b"strk" | b"clip" | b"matt" | b"tapt" | b"rinf" | b"iprp" | b"ipco" | b"meco"
        | b"mfra" => Some(ScanParent::Other),
        _ => None,
    };
    next_parent.is_some_and(|next| {
        strict_boxes(payload).is_none_or(|sub| contains_nested_movie_box(&sub, next, depth - 1))
    })
}

fn contains_nested_movie_box(
    children: &[([u8; 4], &[u8])],
    parent: ScanParent,
    depth: usize,
) -> bool {
    depth == 0
        || children
            .iter()
            .any(|&(kind, payload)| has_nested_movie_box(kind, payload, parent, depth))
}

fn audio_stsd_has_nested_movie_box(mdia: &[([u8; 4], &[u8])]) -> bool {
    let Some(minf) = sole_child(mdia, *b"minf") else {
        return true;
    };
    let Some(minf) = minf else {
        return false;
    };
    let Some(minf) = strict_boxes(minf) else {
        return true;
    };
    if child(&minf, *b"vmhd").is_some() {
        return true;
    }
    let Some(stbl) = sole_child(&minf, *b"stbl") else {
        return true;
    };
    let Some(stbl) = stbl else {
        return false;
    };
    let Some(stbl) = strict_boxes(stbl) else {
        return true;
    };
    let Some(stsd) = sole_child(&stbl, *b"stsd") else {
        return true;
    };
    let Some(stsd) = stsd else {
        return false;
    };
    if stsd.first() != Some(&0) {
        return true;
    }
    let Some(entries) = stsd.get(8..).and_then(strict_boxes) else {
        return true;
    };
    if !(1..=1024).contains(&entries.len())
        || be_u32(stsd, 4).is_none_or(|n| n as usize != entries.len())
    {
        return true;
    }
    entries.into_iter().any(|(fourcc, entry)| {
        if !AUDIO_SAMPLE_ENTRIES.contains(&fourcc) {
            return true;
        }
        let hdr = match be_u16(entry, 8) {
            Some(0) => 28,
            Some(1) => 44,
            Some(2) => 64,
            _ => return true,
        };
        entry
            .get(hdr..)
            .and_then(strict_boxes)
            .is_none_or(|ext| contains_nested_movie_box(&ext, ScanParent::Other, 8))
    })
}

/// Parse all H.264/HEVC/AV1 video tracks from a `moov` box (at most 1 MiB) for pre-decode admission.
/// Returns `None` when the container exceeds bounds or uses an unsupported layout (such as non-audio
/// auxiliary tracks), signaling callers to fall back to decode-time limits. Callers must pass the
/// file's first `moov` and reject files with top-level `trak`, `hoov`, `cmov`, fragment boxes
/// (`mvex`/`moof`/`trex`/`tfhd`/`tfdt`/`trun`/`sidx`), HEIF items (`iinf`/`iloc`), or sibling containers.
pub fn admission_tracks(moov: &[u8]) -> Option<Vec<AdmissionTrack>> {
    if moov.len() > MAX_ADMISSION_MOOV_BYTES {
        return None;
    }
    let top = strict_boxes(moov)?;
    let (movie_scale, movie_ticks) = header_timescale_duration(sole_child(&top, *b"mvhd")??)?;
    if !time_scale_kept(movie_scale) || movie_ticks == 0 {
        return None;
    }
    if top
        .iter()
        .filter(|(kind, _)| kind != b"trak")
        .any(|&(kind, payload)| has_nested_movie_box(kind, payload, ScanParent::Moov, 8))
    {
        return None;
    }
    let mut tracks = Vec::new();
    for (_, trak) in top.iter().filter(|(kind, _)| kind == b"trak") {
        let trak = strict_boxes(trak)?;
        if contains_nested_movie_box(&trak, ScanParent::Trak, 8) {
            return None;
        }
        let mdia = strict_boxes(sole_child(&trak, *b"mdia")??)?;
        let hdlr = sole_child(&mdia, *b"hdlr")??;
        if hdlr.first() != Some(&0) {
            return None;
        }
        match hdlr.get(8..12)? {
            b"soun" => {
                if audio_stsd_has_nested_movie_box(&mdia) {
                    return None;
                }
                continue;
            }
            b"vide" if tracks.len() < 16 => {}
            _ => return None,
        }
        let (timescale, duration) = header_timescale_duration(sole_child(&mdia, *b"mdhd")??)?;
        if !time_scale_kept(timescale) || duration == 0 {
            return None;
        }
        let minf = strict_boxes(sole_child(&mdia, *b"minf")??)?;
        let stbl = strict_boxes(sole_child(&minf, *b"stbl")??)?;
        let stsd = sole_child(&stbl, *b"stsd")??;
        let (width, height, _) = sample_entry_info(stsd)?;
        if stsd.first() != Some(&0)
            || be_u32(stsd, 4)? != 1
            || be_u32(stsd, 8)? as usize != stsd.len() - 8
            || stsd.len() - 8 < 86
            || !matches!(
                &stsd[12..16],
                b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"av01"
            )
        {
            return None;
        }
        let depth = be_u16(stsd, 8 + 82)?;
        let color_table_id = be_u16(stsd, 8 + 84)?;
        if color_table_id == 0 && matches!(depth & 0x1F, 1 | 2 | 4 | 8) {
            return None;
        }
        let ext_bytes = &stsd[8 + 86..];
        let ext = strict_boxes(ext_bytes)
            .or_else(|| ext_bytes.strip_suffix(&[0, 0, 0, 0]).and_then(strict_boxes))?;
        if contains_nested_movie_box(&ext, ScanParent::Other, 8) {
            return None;
        }
        let frames = sample_count(sole_child(&stbl, *b"stsz")?, sole_child(&stbl, *b"stz2")?)?;
        let timing = track_timing(
            sole_child(&stbl, *b"stts")??,
            sole_child(&stbl, *b"ctts")?,
            frames,
        )?;
        let durations = [timing.samples, timing.span, duration];
        let rate_num = u128::from(timescale) * frames as u128;
        if durations.iter().any(|&d| {
            let d = u128::from(d);
            let g = gcd_u128(rate_num, d);
            rate_num / g > i32::MAX as u128 || d / g > i32::MAX as u128
        }) {
            return None;
        }
        let reorder = timing.max_delta * MAX_REORDER_FRAMES;
        if durations
            .iter()
            .any(|d| d.abs_diff(timing.samples) > reorder)
        {
            return None;
        }
        if let Some(edts) = sole_child(&trak, *b"edts")? {
            let elst = sole_child(&strict_boxes(edts)?, *b"elst")??;
            let expected_elst_len = match elst.first()? {
                0 => 20,
                1 => 28,
                _ => return None,
            };
            if elst.len() != expected_elst_len {
                return None;
            }
            let (segment, start) = single_edit(elst)?;
            let start = u64::try_from(start).ok()?;
            let movie = i128::from(movie_scale);
            let scaled_segment = i128::from(segment) * i128::from(timescale);
            let edit_end_scaled = i128::from(start) * movie + scaled_segment;
            let rounded_end = i128::from(start) + (scaled_segment + movie / 2) / movie;
            let last_start_scaled = timing.last_start * movie;
            let last_scaled = timing.last * movie;
            // Whole-track edit must cover every sample's PTS (exact and av_rescale-rounded).
            if segment == 0
                || segment > i64::MAX as u64
                || segment > movie_ticks
                || start > reorder
                || i128::from(start) > timing.first
                || edit_end_scaled <= last_start_scaled
                || rounded_end <= timing.last_start
                || edit_end_scaled + i128::from(timescale) <= last_scaled
                || ![timing.samples, timing.span].iter().any(|&ticks| {
                    let scaled = u128::from(ticks) * u128::from(movie_scale);
                    scaled.abs_diff(u128::from(segment) * u128::from(timescale))
                        < u128::from(timescale)
                })
            {
                return None;
            }
        } else if duration != timing.samples && duration != timing.span {
            return None;
        }
        tracks.push(AdmissionTrack {
            width,
            height,
            frames,
            timescale,
            durations,
        });
    }
    (!tracks.is_empty()).then_some(tracks)
}

fn parse_moov(moov: &[u8]) -> Option<ContainerVideoInfo> {
    let top = boxes(moov)?;
    let (movie_timescale, movie_duration_ts) = header_timescale_duration(child(&top, *b"mvhd")?)?;
    // Against a zero movie time scale a zero-length edit would pass for the track.
    if !time_scale_kept(movie_timescale) {
        return None;
    }
    for (index, (kind, trak)) in top.iter().enumerate() {
        if kind != b"trak" {
            continue;
        }
        let trak = boxes(trak)?;
        let mdia = boxes(child(&trak, *b"mdia")?)?;
        let hdlr = child(&mdia, *b"hdlr")?;
        if hdlr.get(8..12)? != b"vide" {
            continue;
        }
        let (timescale, duration_ts) = header_timescale_duration(child(&mdia, *b"mdhd")?)?;
        if !time_scale_kept(timescale) || duration_ts == 0 {
            return None;
        }
        let stbl = boxes(child(&boxes(child(&mdia, *b"minf")?)?, *b"stbl")?)?;
        let (width, height, is_h264) = sample_entry_info(child(&stbl, *b"stsd")?)?;
        let stts = child(&stbl, *b"stts")?;
        if be_u32(stts, 4)? != 1 {
            return None;
        }
        let (count, delta) = (u64::from(be_u32(stts, 8)?), u64::from(be_u32(stts, 12)?));
        if count == 0 || delta == 0 || count.checked_mul(delta)? != duration_ts {
            return None;
        }
        // At most one edit list in at most one `edts`: of several, the demuxer reads the last that
        // has entries.
        if let Some(edts) = sole_child(&trak, *b"edts")? {
            if !edit_list_is_whole_track(
                sole_child(&boxes(edts)?, *b"elst")??,
                duration_ts,
                timescale,
                movie_timescale,
                delta,
            ) {
                return None;
            }
        }
        let sample_count = match (child(&stbl, *b"stsz"), child(&stbl, *b"stz2")) {
            (Some(stsz), _) => u64::from(be_u32(stsz, 8)?),
            (None, Some(stz2)) => u64::from(be_u32(stz2, 8)?),
            (None, None) => return None,
        };
        if sample_count != count {
            return None;
        }
        let single_h264_track = is_h264
            && !trak.iter().any(|(kind, _)| kind == b"trak")
            && sole_child(&trak, *b"mdia").is_some_and(|m| m.is_some())
            && sole_child(&mdia, *b"hdlr").is_some_and(|h| h.is_some())
            && top
                .iter()
                .enumerate()
                .filter(|&(i, (kind, _))| i != index && kind == b"trak")
                .all(|(_, (_, other))| sole_audio_handler(other));
        let num = u64::from(timescale).checked_mul(count)?;
        let g = gcd(num, duration_ts);
        return Some(ContainerVideoInfo {
            width,
            height,
            duration_ts,
            timescale,
            frame_rate: (num / g, duration_ts / g),
            frame_count: count,
            movie_duration_ts,
            movie_timescale,
            single_h264_track,
        });
    }
    None
}

/// The decoded picture buffer bounds the reorder delay (16 in H.264, 15 in HEVC).
const MAX_REORDER_FRAMES: u64 = 16;

/// A negative start is no reorder delay: `-1` is an empty edit, which presents nothing.
fn is_codec_reorder_delay(media_time: i64, delta: u64) -> bool {
    let Ok(media_time) = u64::try_from(media_time) else {
        return false;
    };
    delta != 0 && media_time % delta == 0 && media_time / delta <= MAX_REORDER_FRAMES
}

/// The start is in none of the demuxer's numbers; it is held to what a muxer writes so a shape
/// never compared with the probe keeps the probe.
fn edit_list_is_whole_track(
    elst: &[u8],
    duration_ts: u64,
    timescale: u32,
    movie_timescale: u32,
    delta: u64,
) -> bool {
    let Some((segment_duration, media_time)) = single_edit(elst) else {
        return false;
    };
    // The edit's duration is in the movie time scale, the track's in the media time scale.
    is_codec_reorder_delay(media_time, delta)
        && u128::from(segment_duration) * u128::from(timescale)
            == u128::from(duration_ts) * u128::from(movie_timescale)
}

fn single_edit(elst: &[u8]) -> Option<(u64, i64)> {
    if be_u32(elst, 4)? != 1 {
        return None;
    }
    // The rate is 16.16 fixed point.
    match *elst.first()? {
        0 if be_u32(elst, 16)? == 1 << 16 => Some((
            u64::from(be_u32(elst, 8)?),
            i64::from(be_u32(elst, 12)? as i32),
        )),
        1 if be_u32(elst, 24)? == 1 << 16 => Some((be_u64(elst, 8)?, be_u64(elst, 16)? as i64)),
        _ => None,
    }
}

fn sample_entry_info(stsd: &[u8]) -> Option<(u32, u32, bool)> {
    let entry_count = be_u32(stsd, 4)?;
    if entry_count == 0 {
        return None;
    }
    let entry = &stsd[8..];
    let size = be_u32(entry, 0)? as usize;
    if size < 8 + 28 || size > entry.len() {
        return None;
    }
    let is_h264 = entry_count == 1 && matches!(&entry[4..8], b"avc1" | b"avc3");
    let payload = &entry[8..size];
    let width = u32::from(be_u16(payload, 24)?);
    let height = u32::from(be_u16(payload, 26)?);
    (width > 0 && height > 0).then_some((width, height, is_h264))
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(&kind);
        out.extend_from_slice(payload);
        out
    }

    fn full(version: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![version, 0, 0, 0];
        out.extend_from_slice(body);
        out
    }

    fn movie(
        timescale: u32,
        delta: u32,
        frames: u32,
        width: u16,
        height: u16,
        edit: Option<Vec<u8>>,
        stts_entries: Vec<(u32, u32)>,
    ) -> Vec<u8> {
        let edts = edit
            .map(|elst| boxed(*b"edts", &boxed(*b"elst", &elst)))
            .unwrap_or_default();
        movie_with_edts(timescale, delta, frames, width, height, &edts, stts_entries)
    }

    fn movie_with_edts(
        timescale: u32,
        delta: u32,
        frames: u32,
        width: u16,
        height: u16,
        edts: &[u8],
        stts_entries: Vec<(u32, u32)>,
    ) -> Vec<u8> {
        let duration = u64::from(delta) * u64::from(frames);
        let movie_timescale = 1000u32;
        let movie_duration = (duration * u64::from(movie_timescale) / u64::from(timescale)) as u32;
        let mut mvhd = Vec::new();
        mvhd.extend_from_slice(&[0u8; 8]);
        mvhd.extend_from_slice(&movie_timescale.to_be_bytes());
        mvhd.extend_from_slice(&movie_duration.to_be_bytes());
        mvhd.extend_from_slice(&[0u8; 80]);
        let mut mdhd = Vec::new();
        mdhd.extend_from_slice(&[0u8; 8]);
        mdhd.extend_from_slice(&timescale.to_be_bytes());
        mdhd.extend_from_slice(&(duration as u32).to_be_bytes());
        mdhd.extend_from_slice(&[0u8; 4]);
        let mut hdlr = vec![0u8; 4];
        hdlr.extend_from_slice(b"vide");
        hdlr.extend_from_slice(&[0u8; 13]);
        let mut avc1 = vec![0u8; 24];
        avc1.extend_from_slice(&width.to_be_bytes());
        avc1.extend_from_slice(&height.to_be_bytes());
        avc1.extend_from_slice(&[0u8; 50]);
        let mut stsd = 1u32.to_be_bytes().to_vec();
        stsd.extend_from_slice(&boxed(*b"avc1", &avc1));
        let mut stts = (stts_entries.len() as u32).to_be_bytes().to_vec();
        for (count, d) in &stts_entries {
            stts.extend_from_slice(&count.to_be_bytes());
            stts.extend_from_slice(&d.to_be_bytes());
        }
        let mut stsz = 0u32.to_be_bytes().to_vec();
        stsz.extend_from_slice(&frames.to_be_bytes());
        let stbl = [
            boxed(*b"stsd", &full(0, &stsd)),
            boxed(*b"stts", &full(0, &stts)),
            boxed(*b"stsz", &full(0, &stsz)),
        ]
        .concat();
        let minf = boxed(*b"stbl", &stbl);
        let mdia = [
            boxed(*b"mdhd", &full(0, &mdhd)),
            boxed(*b"hdlr", &full(0, &hdlr)),
            boxed(*b"minf", &minf),
        ]
        .concat();
        let mut trak = edts.to_vec();
        trak.extend_from_slice(&boxed(*b"mdia", &mdia));
        let moov = [boxed(*b"mvhd", &full(0, &mvhd)), boxed(*b"trak", &trak)].concat();
        let mut file = boxed(*b"ftyp", b"isom\0\0\0\0isom");
        file.extend_from_slice(&boxed(*b"mdat", &[7u8; 40]));
        file.extend_from_slice(&boxed(*b"moov", &moov));
        file
    }

    fn whole_track_edit(movie_duration_ms: u32) -> Vec<u8> {
        let mut elst = full(0, &1u32.to_be_bytes());
        elst.extend_from_slice(&movie_duration_ms.to_be_bytes());
        elst.extend_from_slice(&0u32.to_be_bytes());
        elst.extend_from_slice(&1u16.to_be_bytes());
        elst.extend_from_slice(&0u16.to_be_bytes());
        elst
    }

    fn edit_starting_at(movie_duration_ms: u32, media_time: i32) -> Vec<u8> {
        let mut elst = whole_track_edit(movie_duration_ms);
        elst[12..16].copy_from_slice(&media_time.to_be_bytes());
        elst
    }

    fn written(bytes: &[u8]) -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        file.write_all(bytes).expect("write");
        file
    }

    #[test]
    fn a_box_size_that_wraps_the_offset_is_rejected_not_walked() {
        let mut bytes = boxed(*b"ftyp", &[0u8; 8]);
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(b"free");
        bytes.extend_from_slice(&(u64::MAX - 15).to_be_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        let file = written(&bytes);
        assert!(read(file.path()).expect("readable").is_none());

        // The same wrap inside a payload: an empty box first, so the 64-bit
        // size starts at offset 8 and `8 + (2^64 - 8)` wraps to zero.
        let mut payload = boxed(*b"free", &[]);
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(b"free");
        payload.extend_from_slice(&(u64::MAX - 7).to_be_bytes());
        assert!(boxes(&payload).is_none());
    }

    #[test]
    fn an_edit_at_a_fractional_rate_keeps_the_probe() {
        let mut elst = whole_track_edit(1000);
        let end = elst.len();
        elst[end - 2..].copy_from_slice(&0x8000u16.to_be_bytes());
        let file = written(&movie(
            12288,
            512,
            24,
            320,
            240,
            Some(elst),
            vec![(24, 512)],
        ));
        assert!(read(file.path()).expect("readable").is_none());
    }

    #[test]
    fn a_constant_rate_track_is_read_like_the_probe() {
        let file = written(&movie(
            12288,
            512,
            24,
            320,
            240,
            Some(whole_track_edit(1000)),
            vec![(24, 512)],
        ));
        let info = read(file.path()).expect("read").expect("accepted");
        assert_eq!((info.width, info.height), (320, 240));
        assert_eq!((info.duration_ts, info.timescale), (12288, 12288));
        assert_eq!(info.frame_rate, (24, 1));
        assert_eq!(info.frame_count, 24);
        assert_eq!(info.stream_duration_seconds(), Some(1.0));
        assert_eq!(info.movie_duration_seconds(), Some(1.0));
        assert_eq!(info.frames_per_second(), Some(24.0));
    }

    #[test]
    fn fractional_rates_reduce_and_round_like_the_tool() {
        let file = written(&movie(30000, 1001, 300, 1280, 720, None, vec![(300, 1001)]));
        let info = read(file.path()).expect("read").expect("accepted");
        assert_eq!(info.frame_rate, (30000, 1001));
        assert_eq!(info.stream_duration_seconds(), Some(10.01));
        assert_eq!(info.frames_per_second(), Some(30000.0 / 1001.0));
    }

    #[test]
    fn a_codec_delay_edit_is_read_like_the_probe() {
        let undelayed = written(&movie(
            12288,
            512,
            24,
            320,
            240,
            Some(whole_track_edit(1000)),
            vec![(24, 512)],
        ));
        let undelayed = read(undelayed.path()).expect("readable");
        assert!(undelayed.is_some());
        for frames in [1, 2, 4, 16] {
            let file = written(&movie(
                12288,
                512,
                24,
                320,
                240,
                Some(edit_starting_at(1000, 512 * frames)),
                vec![(24, 512)],
            ));
            assert_eq!(
                read(file.path()).expect("readable"),
                undelayed,
                "a {frames}-frame codec delay"
            );
        }
    }

    #[test]
    fn an_edit_that_is_no_codec_delay_keeps_the_probe() {
        for media_time in [512 * 17, 700, -1, -512] {
            let file = written(&movie(
                12288,
                512,
                24,
                320,
                240,
                Some(edit_starting_at(1000, media_time)),
                vec![(24, 512)],
            ));
            assert_eq!(
                read(file.path()).expect("readable"),
                None,
                "an edit list starting at {media_time}"
            );
        }
    }

    #[test]
    fn an_edit_that_is_not_the_whole_track_keeps_the_probe() {
        let shortened = edit_starting_at(900, 1024);
        let mut doubled = edit_starting_at(1000, 1024);
        doubled[16..18].copy_from_slice(&2u16.to_be_bytes());
        let two_entries = |entries: [(u32, i32); 2]| {
            let mut elst = full(0, &2u32.to_be_bytes());
            for (duration, start) in entries {
                elst.extend_from_slice(&duration.to_be_bytes());
                elst.extend_from_slice(&start.to_be_bytes());
                elst.extend_from_slice(&[0, 1, 0, 0]);
            }
            elst
        };
        let cases = [
            ("shortened", shortened),
            ("rate 2", doubled),
            ("an empty edit first", two_entries([(83, -1), (1000, 1024)])),
            ("a second edit", two_entries([(1000, 1024), (500, 1024)])),
        ];
        for (case, elst) in cases {
            let file = written(&movie(
                12288,
                512,
                24,
                320,
                240,
                Some(elst),
                vec![(24, 512)],
            ));
            assert_eq!(read(file.path()).expect("readable"), None, "{case}");
        }
    }

    #[test]
    fn a_media_header_past_the_samples_keeps_the_probe() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4");
        assert_eq!(read(&fixture).expect("readable"), None);
        let mut bytes = std::fs::read(&fixture).expect("fixture bytes");
        let elst = bytes
            .windows(4)
            .position(|kind| kind == b"elst")
            .expect("elst")
            + 4;
        assert_eq!(&bytes[elst + 8..elst + 12], &1000u32.to_be_bytes());
        bytes[elst + 8..elst + 12].copy_from_slice(&1125u32.to_be_bytes());
        assert_eq!(read(written(&bytes).path()).expect("readable"), None);
    }

    #[test]
    fn a_track_with_two_edit_lists_keeps_the_probe() {
        let whole = boxed(*b"elst", &edit_starting_at(1000, 512));
        let half = boxed(*b"elst", &edit_starting_at(500, 512));
        let cases = [
            (
                "one edts",
                boxed(*b"edts", &[whole.clone(), half.clone()].concat()),
            ),
            (
                "two edts",
                [boxed(*b"edts", &whole), boxed(*b"edts", &half)].concat(),
            ),
        ];
        for (case, edts) in cases {
            let file = written(&movie_with_edts(
                12288,
                512,
                24,
                320,
                240,
                &edts,
                vec![(24, 512)],
            ));
            assert_eq!(read(file.path()).expect("readable"), None, "{case}");
        }
    }

    #[test]
    fn a_time_scale_the_demuxer_replaces_keeps_the_probe() {
        let cases = [
            (*b"mvhd", 0, Some(edit_starting_at(0, 512))),
            (*b"mvhd", 0x8000_0000, None),
            (*b"mdhd", 0x8000_0000, None),
        ];
        for (header, time_scale, edit) in cases {
            let mut bytes = movie(12288, 512, 24, 320, 240, edit, vec![(24, 512)]);
            let at = bytes
                .windows(4)
                .position(|kind| kind == header)
                .expect("header")
                + 4;
            bytes[at + 12..at + 16].copy_from_slice(&u32::to_be_bytes(time_scale));
            assert_eq!(
                read(written(&bytes).path()).expect("readable"),
                None,
                "{} time scale {time_scale}",
                String::from_utf8_lossy(&header)
            );
        }
    }

    #[test]
    fn other_shapes_are_declined() {
        let vfr = movie(12288, 512, 25, 320, 240, None, vec![(24, 512), (1, 1024)]);
        assert_eq!(read(written(&vfr).path()).expect("read"), None);
        assert_eq!(
            read(written(b"RIFF\0\0\0\0WEBPVP8 ").path()).expect("read"),
            None
        );
        assert_eq!(read(written(&[]).path()).expect("read"), None);
    }

    #[test]
    fn sample_entry_fourcc_identifies_h264_only() {
        for (fourcc, want) in [
            (*b"avc1", true),
            (*b"avc3", true),
            (*b"hvc1", false),
            (*b"vp09", false),
            (*b"av01", false),
        ] {
            let mut bytes = movie(12288, 512, 24, 320, 240, None, vec![(24, 512)]);
            let at = bytes
                .windows(4)
                .position(|kind| kind == b"avc1")
                .expect("avc1 sample entry");
            bytes[at..at + 4].copy_from_slice(&fourcc);
            let info = read(written(&bytes).path())
                .expect("readable")
                .expect("accepted");
            assert_eq!(
                info.single_h264_track,
                want,
                "fourcc={}",
                String::from_utf8_lossy(&fourcc)
            );
        }

        // Multiple sample entries leave the stream codec ambiguous.
        let mut entry = vec![0u8; 24];
        entry.extend_from_slice(&320u16.to_be_bytes());
        entry.extend_from_slice(&240u16.to_be_bytes());
        entry.extend_from_slice(&[0u8; 50]);
        let mut stsd = 2u32.to_be_bytes().to_vec();
        stsd.extend_from_slice(&boxed(*b"avc1", &entry));
        stsd.extend_from_slice(&boxed(*b"hvc1", &entry));
        let stsd_full = full(0, &stsd);
        assert_eq!(sample_entry_info(&stsd_full), Some((320, 240, false)));
    }

    #[test]
    fn multiple_video_tracks_disable_the_h264_sizing_hint() {
        let video_trak = |fourcc: [u8; 4], width: u16, height: u16| {
            let mut mdhd = vec![0u8; 8];
            mdhd.extend_from_slice(&12288u32.to_be_bytes());
            mdhd.extend_from_slice(&(512u32 * 24).to_be_bytes());
            mdhd.extend_from_slice(&[0u8; 4]);
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"vide");
            hdlr.extend_from_slice(&[0u8; 13]);
            let mut sample = vec![0u8; 24];
            sample.extend_from_slice(&width.to_be_bytes());
            sample.extend_from_slice(&height.to_be_bytes());
            sample.extend_from_slice(&[0u8; 50]);
            let mut stsd = 1u32.to_be_bytes().to_vec();
            stsd.extend_from_slice(&boxed(fourcc, &sample));
            let mut stts = 1u32.to_be_bytes().to_vec();
            stts.extend_from_slice(&24u32.to_be_bytes());
            stts.extend_from_slice(&512u32.to_be_bytes());
            let mut stsz = 0u32.to_be_bytes().to_vec();
            stsz.extend_from_slice(&24u32.to_be_bytes());
            let stbl = [
                boxed(*b"stsd", &full(0, &stsd)),
                boxed(*b"stts", &full(0, &stts)),
                boxed(*b"stsz", &full(0, &stsz)),
            ]
            .concat();
            let mdia = [
                boxed(*b"mdhd", &full(0, &mdhd)),
                boxed(*b"hdlr", &full(0, &hdlr)),
                boxed(*b"minf", &boxed(*b"stbl", &stbl)),
            ]
            .concat();
            boxed(*b"trak", &boxed(*b"mdia", &mdia))
        };
        let audio_trak = || {
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"soun");
            hdlr.extend_from_slice(&[0u8; 13]);
            boxed(
                *b"trak",
                &boxed(*b"mdia", &boxed(*b"hdlr", &full(0, &hdlr))),
            )
        };
        let wrap_moov = |traks: &[Vec<u8>]| {
            let mut mvhd = vec![0u8; 8];
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&[0u8; 80]);
            let mut moov = boxed(*b"mvhd", &full(0, &mvhd));
            for trak in traks {
                moov.extend_from_slice(trak);
            }
            let mut file = boxed(*b"ftyp", b"isom\0\0\0\0isom");
            file.extend_from_slice(&boxed(*b"moov", &moov));
            file
        };

        let with_audio = wrap_moov(&[video_trak(*b"avc1", 320, 240), audio_trak()]);
        let audio_info = read(written(&with_audio).path())
            .expect("readable")
            .expect("accepted");
        assert!(audio_info.single_h264_track);

        let audio_first = wrap_moov(&[audio_trak(), video_trak(*b"avc1", 320, 240)]);
        let audio_first_info = read(written(&audio_first).path())
            .expect("readable")
            .expect("accepted");
        assert_eq!(
            (audio_first_info.width, audio_first_info.height),
            (320, 240)
        );
        assert!(audio_first_info.single_h264_track);

        let hdlr_box = |kind: &[u8; 4]| {
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(kind);
            hdlr.extend_from_slice(&[0u8; 13]);
            boxed(*b"hdlr", &full(0, &hdlr))
        };
        let dual_hdlr_trak = boxed(
            *b"trak",
            &boxed(*b"mdia", &[hdlr_box(b"soun"), hdlr_box(b"vide")].concat()),
        );
        let dual_mdia_trak = boxed(
            *b"trak",
            &[
                boxed(*b"mdia", &hdlr_box(b"soun")),
                boxed(*b"mdia", &hdlr_box(b"vide")),
            ]
            .concat(),
        );
        let malformed_trak = boxed(*b"trak", b"bad");
        let malformed_inner_box_trak = boxed(*b"trak", b"\x00\x00\x00\x04free");
        let nested_trak = {
            let mut t = video_trak(*b"avc1", 320, 240);
            let inner = audio_trak();
            let new_size = (t.len() + inner.len()) as u32;
            t[0..4].copy_from_slice(&new_size.to_be_bytes());
            t.extend_from_slice(&inner);
            t
        };

        let companion_trak = |kind: &[u8; 4], sample_fourcc: Option<[u8; 4]>| {
            let mut mdia = hdlr_box(kind);
            if let Some(fourcc) = sample_fourcc {
                let mut sample = vec![0u8; 24];
                sample.extend_from_slice(&1920u16.to_be_bytes());
                sample.extend_from_slice(&1080u16.to_be_bytes());
                sample.extend_from_slice(&[0u8; 50]);
                let mut stsd = 1u32.to_be_bytes().to_vec();
                stsd.extend_from_slice(&boxed(fourcc, &sample));
                let stbl = boxed(*b"stsd", &full(0, &stsd));
                mdia.extend_from_slice(&boxed(*b"minf", &boxed(*b"stbl", &stbl)));
            }
            boxed(*b"trak", &boxed(*b"mdia", &mdia))
        };

        for handler in [b"pict", b"auxv", b"meta", b"tmcd", b"sbtl"] {
            for sample_fourcc in [None, Some(*b"hvc1")] {
                let bytes = wrap_moov(&[
                    video_trak(*b"avc1", 320, 240),
                    companion_trak(handler, sample_fourcc),
                ]);
                let info = read(written(&bytes).path())
                    .expect("readable")
                    .expect("accepted");
                assert_eq!((info.width, info.height), (320, 240));
                assert!(
                    !info.single_h264_track,
                    "handler={} sample={sample_fourcc:?}: non-audio companion must disable hint",
                    String::from_utf8_lossy(handler)
                );
            }
        }

        for (label, traks) in [
            (
                "h264_then_hevc",
                vec![
                    video_trak(*b"avc1", 320, 240),
                    video_trak(*b"hvc1", 1920, 1080),
                ],
            ),
            (
                "hevc_then_h264",
                vec![
                    video_trak(*b"hvc1", 320, 240),
                    video_trak(*b"avc1", 1920, 1080),
                ],
            ),
            (
                "two_h264",
                vec![
                    video_trak(*b"avc1", 320, 240),
                    video_trak(*b"avc1", 1920, 1080),
                ],
            ),
            (
                "dual_hdlr_second",
                vec![video_trak(*b"avc1", 320, 240), dual_hdlr_trak.clone()],
            ),
            (
                "dual_hdlr_first",
                vec![dual_hdlr_trak, video_trak(*b"avc1", 320, 240)],
            ),
            (
                "dual_mdia_second",
                vec![video_trak(*b"avc1", 320, 240), dual_mdia_trak],
            ),
            (
                "malformed_second_trak",
                vec![video_trak(*b"avc1", 320, 240), malformed_trak],
            ),
            (
                "malformed_inner_box_second_trak",
                vec![video_trak(*b"avc1", 320, 240), malformed_inner_box_trak],
            ),
            ("nested_trak", vec![nested_trak]),
        ] {
            let bytes = wrap_moov(&traks);
            let info = read(written(&bytes).path())
                .expect("readable")
                .expect("accepted");
            assert_eq!((info.width, info.height), (320, 240), "{label}");
            assert!(!info.single_h264_track, "{label}: expected hint disabled");
        }
    }

    fn admission_movie(codec: [u8; 4], side: u16, runs: Vec<(u32, u32)>) -> Vec<u8> {
        let file = movie(8, 2, 12, side, side, Some(whole_track_edit(3000)), runs);
        let mut moov = child(&boxes(&file).unwrap(), *b"moov").unwrap().to_vec();
        let sample = moov.windows(4).position(|k| k == b"avc1").unwrap();
        moov[sample..sample + 4].copy_from_slice(&codec);
        // Constant-size samples require no per-sample array in the movie.
        let sz = moov.windows(4).position(|k| k == b"stsz").unwrap();
        moov[sz + 8..sz + 12].copy_from_slice(&1u32.to_be_bytes());
        moov
    }

    #[test]
    fn admission_parses_codecs_vfr_multitrack_and_reorder_rates() {
        for codec in [*b"avc1", *b"avc3", *b"hvc1", *b"hev1", *b"av01"] {
            for runs in [vec![(12, 2)], vec![(6, 1), (6, 3)]] {
                let tracks = admission_tracks(&admission_movie(codec, 448, runs)).unwrap();
                assert_eq!(tracks.len(), 1);
                let t = tracks[0];
                assert_eq!((t.width, t.height, t.frames), (448, 448, 12));
                assert_eq!(t.frame_rates().collect::<Vec<_>>(), [4.0]);
            }
        }
        let small = admission_movie(*b"avc1", 224, vec![(12, 2)]);
        let large = admission_movie(*b"hvc1", 448, vec![(6, 1), (6, 3)]);
        for (a, b, sides) in [
            (&small, &large, [224u32, 448]),
            (&large, &small, [448, 224]),
        ] {
            let mut combined = a.clone();
            let track = boxed(*b"trak", child(&boxes(b).unwrap(), *b"trak").unwrap());
            combined.extend_from_slice(&track);
            let tracks = admission_tracks(&combined).unwrap();
            assert_eq!(tracks.iter().map(|t| t.width).collect::<Vec<_>>(), sides);
            for _ in 2..17 {
                combined.extend_from_slice(&track);
            }
            assert!(admission_tracks(&combined).is_none());
        }
        let unknown = admission_movie(*b"xxxx", 224, vec![(12, 2)]);
        let bad_trak = boxed(
            *b"trak",
            child(&boxes(&unknown).unwrap(), *b"trak").unwrap(),
        );
        let mut with_unknown = large;
        with_unknown.extend_from_slice(&bad_trak);
        assert!(admission_tracks(&with_unknown).is_none());
        let mut tailed = admission_movie(*b"hev1", 448, vec![(6, 1), (6, 3)]);
        let mdhd = tailed.windows(4).position(|k| k == b"mdhd").unwrap();
        tailed[mdhd + 20..mdhd + 24].copy_from_slice(&28u32.to_be_bytes());
        let tracks = admission_tracks(&tailed).unwrap();
        assert_eq!(
            tracks[0].frame_rates().collect::<Vec<_>>(),
            [4.0, 12.0 / 3.5]
        );
    }

    #[test]
    fn admission_vfr_ctts_and_malformed_table_rejection() {
        let table = |version, entries: &[u32]| {
            let mut data = ((entries.len() / 2) as u32).to_be_bytes().to_vec();
            data.extend(entries.iter().flat_map(|v| v.to_be_bytes()));
            full(version, &data)
        };
        let times = table(0, &[2, 1, 1, 2]);
        let u_ctts = table(0, &[1, 0, 2, 1]);
        let s_ctts = table(1, &[1, u32::MAX, 2, 0]);
        assert_eq!(
            track_timing(&times, Some(&u_ctts), 3),
            Some(TrackTiming {
                samples: 4,
                first: 0,
                last_start: 3,
                last: 5,
                span: 5,
                max_delta: 2,
            })
        );
        assert_eq!(
            track_timing(&times, Some(&s_ctts), 3),
            Some(TrackTiming {
                samples: 4,
                first: -1,
                last_start: 2,
                last: 4,
                span: 5,
                max_delta: 2,
            })
        );
        let bad_ctts = [
            table(0, &[2, 1]),
            table(0, &[4, 1]),
            table(0, &[0, 1, 3, 1]),
            table(2, &[3, 1]),
            table(0, &[3, 0x8000_0000]),
        ];
        assert!(bad_ctts
            .iter()
            .all(|b| track_timing(&times, Some(b), 3).is_none()));
        assert_eq!(track_timing(&times[..times.len() - 1], None, 3), None);
        let bad_runs = [
            vec![],
            vec![(12, 0)],
            vec![(11, 2)],
            vec![(6, 2), (0, 4)],
            vec![(u32::MAX, u32::MAX)],
        ];
        for runs in bad_runs {
            assert!(admission_tracks(&admission_movie(*b"av01", 448, runs)).is_none());
        }
        let moov = admission_movie(*b"hev1", 448, vec![(12, 2)]);
        let corruptions = [
            (*b"stsd", 8, 2u32),
            (*b"stsz", 8, 0),
            (*b"stsz", 12, u32::MAX),
            (*b"stts", 8, 2),
            (*b"elst", 12, 1500),
            (*b"elst", 16, u32::MAX),
            (*b"elst", 20, 0),
        ];
        for (name, offset, val) in corruptions {
            let mut bad = moov.clone();
            let start = bad.windows(4).position(|k| k == name).unwrap() + offset;
            bad[start..start + 4].copy_from_slice(&val.to_be_bytes());
            assert!(admission_tracks(&bad).is_none(), "{name:?} at {offset}");
        }
        assert!((0..moov.len()).all(|n| admission_tracks(&moov[..n]).is_none()));
    }

    #[test]
    fn admission_enforces_moov_cap_edit_bounds_and_exact_fps() {
        let moov = admission_movie(*b"avc1", 448, vec![(12, 2)]);

        let pad_exact = MAX_ADMISSION_MOOV_BYTES - moov.len() - 8;
        let mut at_cap = moov.clone();
        at_cap.extend_from_slice(&boxed(*b"free", &vec![0u8; pad_exact]));
        assert_eq!(at_cap.len(), MAX_ADMISSION_MOOV_BYTES);
        assert!(admission_tracks(&at_cap).is_some());

        let mut over_cap = moov.clone();
        over_cap.extend_from_slice(&boxed(*b"free", &vec![0u8; pad_exact + 1]));
        assert_eq!(over_cap.len(), MAX_ADMISSION_MOOV_BYTES + 1);
        assert!(admission_tracks(&over_cap).is_none());

        for media_time in [2u32, 24] {
            let mut shifted = moov.clone();
            let elst = shifted.windows(4).position(|k| k == b"elst").unwrap();
            shifted[elst + 16..elst + 20].copy_from_slice(&media_time.to_be_bytes());
            assert!(
                admission_tracks(&shifted).is_none(),
                "media_time={media_time}"
            );
        }

        let mut short_mdhd_edit = moov.clone();
        let mdhd = short_mdhd_edit
            .windows(4)
            .position(|k| k == b"mdhd")
            .unwrap();
        short_mdhd_edit[mdhd + 20..mdhd + 24].copy_from_slice(&12u32.to_be_bytes());
        let elst = short_mdhd_edit
            .windows(4)
            .position(|k| k == b"elst")
            .unwrap();
        short_mdhd_edit[elst + 12..elst + 16].copy_from_slice(&1500u32.to_be_bytes());
        assert!(admission_tracks(&short_mdhd_edit).is_none());

        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4");
        let fixture_bytes = std::fs::read(&fixture).expect("fixture");
        let fixture_moov = child(&boxes(&fixture_bytes).unwrap(), *b"moov")
            .unwrap()
            .to_vec();
        let fixture_tracks = admission_tracks(&fixture_moov).expect("real ctts+elst fixture");
        assert_eq!(fixture_tracks.len(), 1);
        assert_eq!(
            (
                fixture_tracks[0].width,
                fixture_tracks[0].height,
                fixture_tracks[0].frames
            ),
            (128, 96, 8)
        );
        let mut tail_cut = fixture_moov;
        let elst = tail_cut.windows(4).position(|k| k == b"elst").unwrap();
        tail_cut[elst + 16..elst + 20].copy_from_slice(&0u32.to_be_bytes());
        assert!(admission_tracks(&tail_cut).is_none());

        let exact_file = movie(205, 12, 41, 320, 240, None, vec![(41, 12)]);
        let reader_fps = read(written(&exact_file).path())
            .expect("readable")
            .expect("reader accepts")
            .frames_per_second()
            .expect("fps");
        let mut exact_moov = child(&boxes(&exact_file).unwrap(), *b"moov")
            .unwrap()
            .to_vec();
        let sz = exact_moov.windows(4).position(|k| k == b"stsz").unwrap();
        exact_moov[sz + 8..sz + 12].copy_from_slice(&1u32.to_be_bytes());
        let tracks = admission_tracks(&exact_moov).expect("admission accepts");
        let rates: Vec<f64> = tracks[0].frame_rates().collect();
        assert_eq!(rates.len(), 1);
        assert_eq!(rates[0].to_bits(), reader_fps.to_bits());
        assert!(41.0 / rates[0] * 5.0 >= 12.0);
    }

    #[test]
    fn admission_rejects_trailing_bytes_truncated_stsd_and_covers_stz2_soun_mvex_nested() {
        let moov = admission_movie(*b"avc1", 448, vec![(12, 2)]);

        for tail in 1..8usize {
            let mut with_tail = moov.clone();
            with_tail.extend_from_slice(&b"\x00\x00\x00\x08trak"[..tail]);
            assert!(admission_tracks(&with_tail).is_none(), "moov tail={tail}");
        }
        let mut trak_tail = moov.clone();
        let trak_pos = trak_tail.windows(4).position(|k| k == b"trak").unwrap() - 4;
        let trak_len = u32::from_be_bytes(trak_tail[trak_pos..trak_pos + 4].try_into().unwrap());
        trak_tail[trak_pos..trak_pos + 4].copy_from_slice(&(trak_len + 5).to_be_bytes());
        trak_tail.extend_from_slice(b"\x00\x00\x00\x08x");
        assert!(admission_tracks(&trak_tail).is_none());

        let build_moov = |sample_tail_len: usize, size_box: Vec<u8>| {
            let mut mvhd = vec![0u8; 8];
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&3000u32.to_be_bytes());
            mvhd.extend_from_slice(&[0u8; 80]);
            let mut mdhd = vec![0u8; 8];
            mdhd.extend_from_slice(&8u32.to_be_bytes());
            mdhd.extend_from_slice(&24u32.to_be_bytes());
            mdhd.extend_from_slice(&[0u8; 4]);
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"vide");
            hdlr.extend_from_slice(&[0u8; 13]);
            let mut avc1 = vec![0u8; 24];
            avc1.extend_from_slice(&320u16.to_be_bytes());
            avc1.extend_from_slice(&240u16.to_be_bytes());
            avc1.extend_from_slice(&vec![0u8; sample_tail_len]);
            let mut stsd = 1u32.to_be_bytes().to_vec();
            stsd.extend_from_slice(&boxed(*b"avc1", &avc1));
            let mut stts = 1u32.to_be_bytes().to_vec();
            stts.extend_from_slice(&12u32.to_be_bytes());
            stts.extend_from_slice(&2u32.to_be_bytes());
            let stbl = [
                boxed(*b"stsd", &full(0, &stsd)),
                boxed(*b"stts", &full(0, &stts)),
                size_box,
            ]
            .concat();
            let mdia = [
                boxed(*b"mdhd", &full(0, &mdhd)),
                boxed(*b"hdlr", &full(0, &hdlr)),
                boxed(*b"minf", &boxed(*b"stbl", &stbl)),
            ]
            .concat();
            [
                boxed(*b"mvhd", &full(0, &mvhd)),
                boxed(*b"trak", &boxed(*b"mdia", &mdia)),
            ]
            .concat()
        };

        let const_stsz = || {
            let mut body = 1u32.to_be_bytes().to_vec();
            body.extend_from_slice(&12u32.to_be_bytes());
            boxed(*b"stsz", &full(0, &body))
        };
        assert!(admission_tracks(&build_moov(0, const_stsz())).is_none());
        assert!(admission_tracks(&build_moov(50, const_stsz())).is_some());

        for (bits, payload_len, ok) in [
            (4u8, 6usize, true),
            (8, 12, true),
            (16, 24, true),
            (4, 5, false),
            (12, 18, false),
        ] {
            let mut body = vec![0, 0, 0, bits];
            body.extend_from_slice(&12u32.to_be_bytes());
            body.extend_from_slice(&vec![0u8; payload_len]);
            let stz2 = boxed(*b"stz2", &full(0, &body));
            assert_eq!(
                admission_tracks(&build_moov(50, stz2)).is_some(),
                ok,
                "stz2 bits={bits} len={payload_len}"
            );
        }

        let handler_trak = |kind: &[u8; 4]| {
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(kind);
            hdlr.extend_from_slice(&[0u8; 13]);
            boxed(
                *b"trak",
                &boxed(*b"mdia", &boxed(*b"hdlr", &full(0, &hdlr))),
            )
        };
        let mut with_soun = moov.clone();
        with_soun.extend_from_slice(&handler_trak(b"soun"));
        assert_eq!(admission_tracks(&with_soun).unwrap().len(), 1);

        let mut with_meta = moov.clone();
        with_meta.extend_from_slice(&handler_trak(b"meta"));
        assert!(admission_tracks(&with_meta).is_none());

        let mut with_mvex = moov.clone();
        with_mvex.extend_from_slice(&boxed(*b"mvex", &[]));
        assert!(admission_tracks(&with_mvex).is_none());

        let mut with_udta_trak = moov.clone();
        with_udta_trak.extend_from_slice(&boxed(*b"udta", &handler_trak(b"soun")));
        assert!(admission_tracks(&with_udta_trak).is_none());

        let mut nested_direct = moov.clone();
        let inner = handler_trak(b"soun");
        let trak_pos = nested_direct.windows(4).position(|k| k == b"trak").unwrap() - 4;
        let trak_len =
            u32::from_be_bytes(nested_direct[trak_pos..trak_pos + 4].try_into().unwrap());
        nested_direct[trak_pos..trak_pos + 4]
            .copy_from_slice(&(trak_len + inner.len() as u32).to_be_bytes());
        nested_direct.extend_from_slice(&inner);
        assert!(admission_tracks(&nested_direct).is_none());

        let mut malformed_udta_hiding_trak = moov.clone();
        let mut udta_body = handler_trak(b"soun");
        udta_body.extend_from_slice(b"\x00\x00\x00\x04free");
        malformed_udta_hiding_trak.extend_from_slice(&boxed(*b"udta", &udta_body));
        assert!(admission_tracks(&malformed_udta_hiding_trak).is_none());

        let mut trailing_udta = moov.clone();
        trailing_udta.extend_from_slice(&boxed(*b"udta", b"\x00\x00\x00\x08x"));
        assert!(admission_tracks(&trailing_udta).is_none());

        let mut valid_udta = moov.clone();
        valid_udta.extend_from_slice(&boxed(*b"udta", &boxed(*b"meta", &full(0, &[]))));
        assert!(admission_tracks(&valid_udta).is_some());

        let mut malformed_dinf_moov = {
            let mut mvhd = vec![0u8; 8];
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&3000u32.to_be_bytes());
            mvhd.extend_from_slice(&[0u8; 80]);
            let mut mdhd = vec![0u8; 8];
            mdhd.extend_from_slice(&8u32.to_be_bytes());
            mdhd.extend_from_slice(&24u32.to_be_bytes());
            mdhd.extend_from_slice(&[0u8; 4]);
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"vide");
            hdlr.extend_from_slice(&[0u8; 13]);
            let mut avc1 = vec![0u8; 24];
            avc1.extend_from_slice(&320u16.to_be_bytes());
            avc1.extend_from_slice(&240u16.to_be_bytes());
            avc1.extend_from_slice(&[0u8; 50]);
            let mut stsd = 1u32.to_be_bytes().to_vec();
            stsd.extend_from_slice(&boxed(*b"avc1", &avc1));
            let mut stts = 1u32.to_be_bytes().to_vec();
            stts.extend_from_slice(&12u32.to_be_bytes());
            stts.extend_from_slice(&2u32.to_be_bytes());
            let stbl = [
                boxed(*b"stsd", &full(0, &stsd)),
                boxed(*b"stts", &full(0, &stts)),
                const_stsz(),
            ]
            .concat();
            let minf = [
                boxed(*b"dinf", b"\x00\x00\x00\x04free"),
                boxed(*b"stbl", &stbl),
            ]
            .concat();
            let mdia = [
                boxed(*b"mdhd", &full(0, &mdhd)),
                boxed(*b"hdlr", &full(0, &hdlr)),
                boxed(*b"minf", &minf),
            ]
            .concat();
            [
                boxed(*b"mvhd", &full(0, &mvhd)),
                boxed(*b"trak", &boxed(*b"mdia", &mdia)),
            ]
            .concat()
        };
        assert!(admission_tracks(&malformed_dinf_moov).is_none());
        let bad_dinf = malformed_dinf_moov
            .windows(8)
            .position(|w| w == b"\x00\x00\x00\x04free")
            .unwrap();
        malformed_dinf_moov[bad_dinf..bad_dinf + 8].copy_from_slice(b"\x00\x00\x00\x08dref");
        assert!(admission_tracks(&malformed_dinf_moov).is_some());

        for kind in [*b"stts", *b"stsz", *b"stsd", *b"hdlr"] {
            let mut bad_ver = moov.clone();
            let pos = bad_ver.windows(4).position(|k| k == kind).unwrap();
            bad_ver[pos + 4] = 2;
            assert!(
                admission_tracks(&bad_ver).is_none(),
                "version=2 on {}",
                String::from_utf8_lossy(&kind)
            );
        }
        let mut stz2_body = vec![0, 0, 0, 8];
        stz2_body.extend_from_slice(&12u32.to_be_bytes());
        stz2_body.extend_from_slice(&[0u8; 12]);
        let bad_stz2 = boxed(*b"stz2", &full(2, &stz2_body));
        assert!(admission_tracks(&build_moov(50, bad_stz2)).is_none());

        let build_coarse_edit_moov = |movie_scale: u32,
                                      movie_dur: u32,
                                      media_scale: u32,
                                      frames: u32,
                                      delta: u32,
                                      ctts_offset: Option<u32>,
                                      elst_seg: u32,
                                      elst_start: i32| {
            let mut mvhd = vec![0u8; 8];
            mvhd.extend_from_slice(&movie_scale.to_be_bytes());
            mvhd.extend_from_slice(&movie_dur.to_be_bytes());
            mvhd.extend_from_slice(&[0u8; 80]);
            let mut mdhd = vec![0u8; 8];
            mdhd.extend_from_slice(&media_scale.to_be_bytes());
            mdhd.extend_from_slice(&(frames * delta).to_be_bytes());
            mdhd.extend_from_slice(&[0u8; 4]);
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"vide");
            hdlr.extend_from_slice(&[0u8; 13]);
            let mut avc1 = vec![0u8; 24];
            avc1.extend_from_slice(&320u16.to_be_bytes());
            avc1.extend_from_slice(&240u16.to_be_bytes());
            avc1.extend_from_slice(&[0u8; 50]);
            let mut stsd = 1u32.to_be_bytes().to_vec();
            stsd.extend_from_slice(&boxed(*b"avc1", &avc1));
            let mut stts = 1u32.to_be_bytes().to_vec();
            stts.extend_from_slice(&frames.to_be_bytes());
            stts.extend_from_slice(&delta.to_be_bytes());
            let mut stsz_body = 1u32.to_be_bytes().to_vec();
            stsz_body.extend_from_slice(&frames.to_be_bytes());
            let mut stbl = [
                boxed(*b"stsd", &full(0, &stsd)),
                boxed(*b"stts", &full(0, &stts)),
                boxed(*b"stsz", &full(0, &stsz_body)),
            ]
            .concat();
            if let Some(off) = ctts_offset {
                let mut ctts = 1u32.to_be_bytes().to_vec();
                ctts.extend_from_slice(&frames.to_be_bytes());
                ctts.extend_from_slice(&off.to_be_bytes());
                stbl.extend_from_slice(&boxed(*b"ctts", &full(0, &ctts)));
            }
            let mdia = [
                boxed(*b"mdhd", &full(0, &mdhd)),
                boxed(*b"hdlr", &full(0, &hdlr)),
                boxed(*b"minf", &boxed(*b"stbl", &stbl)),
            ]
            .concat();
            let edts = boxed(
                *b"edts",
                &boxed(*b"elst", &edit_starting_at(elst_seg, elst_start)),
            );
            [
                boxed(*b"mvhd", &full(0, &mvhd)),
                boxed(*b"trak", &[edts, boxed(*b"mdia", &mdia)].concat()),
            ]
            .concat()
        };
        assert!(
            admission_tracks(&build_coarse_edit_moov(1, 1, 30, 12, 2, Some(32), 1, 0)).is_none()
        );
        assert!(
            admission_tracks(&build_coarse_edit_moov(1, 1, 30, 12, 2, Some(32), 1, 32)).is_some()
        );
        assert!(admission_tracks(&build_coarse_edit_moov(
            1000, 667, 30000, 20, 1001, None, 667, 0
        ))
        .is_some());
        // FFmpeg av_rescale rounds 9*25/20 = 11.25 -> 11 and 1*25/20 = 1.25 -> 1, dropping last_start.
        assert!(admission_tracks(&build_coarse_edit_moov(20, 9, 25, 12, 1, None, 9, 0)).is_none());
        assert!(
            admission_tracks(&build_coarse_edit_moov(20, 1, 25, 1, 1, Some(1), 1, 0)).is_none()
        );

        let hidden_moov = boxed(*b"moov", &handler_trak(b"vide"));
        let hidden_cmov = boxed(*b"cmov", &[]);
        for (label, extra) in [
            ("moov->moov->trak", hidden_moov.clone()),
            ("moov->cmov", hidden_cmov.clone()),
            ("moov->edts->moov", boxed(*b"edts", &hidden_moov)),
            (
                "moov->meta(v0)->moov",
                boxed(*b"meta", &full(0, &hidden_moov)),
            ),
            ("moov->meta(qt)->moov", boxed(*b"meta", &hidden_moov)),
            (
                "moov->udta->meta->moov",
                boxed(*b"udta", &boxed(*b"meta", &full(0, &hidden_moov))),
            ),
            (
                "moov->udta->meta->ilst->moov",
                boxed(
                    *b"udta",
                    &boxed(*b"meta", &full(0, &boxed(*b"ilst", &hidden_moov))),
                ),
            ),
            (
                "moov->udta->meta->cmov",
                boxed(*b"udta", &boxed(*b"meta", &full(0, &hidden_cmov))),
            ),
            ("moov->wave->moov", boxed(*b"wave", &hidden_moov)),
            (
                "moov->sinf->schi->moov",
                boxed(*b"sinf", &boxed(*b"schi", &hidden_moov)),
            ),
            ("moov->size0_free", b"\x00\x00\x00\x00free".to_vec()),
        ] {
            let mut crafted = moov.clone();
            crafted.extend_from_slice(&extra);
            assert!(admission_tracks(&crafted).is_none(), "{label}");
        }
        let mut trak_with_moov = moov.clone();
        let trak_pos = trak_with_moov
            .windows(4)
            .position(|k| k == b"trak")
            .unwrap()
            - 4;
        let trak_len =
            u32::from_be_bytes(trak_with_moov[trak_pos..trak_pos + 4].try_into().unwrap());
        trak_with_moov[trak_pos..trak_pos + 4]
            .copy_from_slice(&(trak_len + hidden_moov.len() as u32).to_be_bytes());
        trak_with_moov.extend_from_slice(&hidden_moov);
        assert!(admission_tracks(&trak_with_moov).is_none());

        let elst_moov = |elst: Vec<u8>, movie_dur: u32| {
            let mut mvhd = vec![0u8; 8];
            mvhd.extend_from_slice(&1000u32.to_be_bytes());
            mvhd.extend_from_slice(&movie_dur.to_be_bytes());
            mvhd.extend_from_slice(&[0u8; 80]);
            let mut mdhd = vec![0u8; 8];
            mdhd.extend_from_slice(&8u32.to_be_bytes());
            mdhd.extend_from_slice(&24u32.to_be_bytes());
            mdhd.extend_from_slice(&[0u8; 4]);
            let mut hdlr = vec![0u8; 4];
            hdlr.extend_from_slice(b"vide");
            hdlr.extend_from_slice(&[0u8; 13]);
            let mut avc1 = vec![0u8; 24];
            avc1.extend_from_slice(&320u16.to_be_bytes());
            avc1.extend_from_slice(&240u16.to_be_bytes());
            avc1.extend_from_slice(&[0u8; 50]);
            let mut stsd = 1u32.to_be_bytes().to_vec();
            stsd.extend_from_slice(&boxed(*b"avc1", &avc1));
            let mut stts = 1u32.to_be_bytes().to_vec();
            stts.extend_from_slice(&12u32.to_be_bytes());
            stts.extend_from_slice(&2u32.to_be_bytes());
            let stbl = [
                boxed(*b"stsd", &full(0, &stsd)),
                boxed(*b"stts", &full(0, &stts)),
                const_stsz(),
            ]
            .concat();
            let mdia = [
                boxed(*b"mdhd", &full(0, &mdhd)),
                boxed(*b"hdlr", &full(0, &hdlr)),
                boxed(*b"minf", &boxed(*b"stbl", &stbl)),
            ]
            .concat();
            let edts = boxed(*b"edts", &boxed(*b"elst", &elst));
            [
                boxed(*b"mvhd", &full(0, &mvhd)),
                boxed(*b"trak", &[edts, boxed(*b"mdia", &mdia)].concat()),
            ]
            .concat()
        };
        let mut elst_v0_two = whole_track_edit(3000);
        elst_v0_two.extend_from_within(8..20);
        assert!(admission_tracks(&elst_moov(elst_v0_two, 6000)).is_none());
        let mut elst_v0_tail = whole_track_edit(3000);
        elst_v0_tail.push(0);
        assert!(admission_tracks(&elst_moov(elst_v0_tail, 3000)).is_none());

        let mut elst_v1 = full(1, &1u32.to_be_bytes());
        elst_v1.extend_from_slice(&3000u64.to_be_bytes());
        elst_v1.extend_from_slice(&0i64.to_be_bytes());
        elst_v1.extend_from_slice(&1u16.to_be_bytes());
        elst_v1.extend_from_slice(&0u16.to_be_bytes());
        assert!(admission_tracks(&elst_moov(elst_v1.clone(), 3000)).is_some());
        let mut elst_v1_two = elst_v1.clone();
        elst_v1_two.extend_from_slice(&elst_v1[8..28]);
        assert!(admission_tracks(&elst_moov(elst_v1_two, 6000)).is_none());
        let mut elst_v1_tail = elst_v1;
        elst_v1_tail.push(0);
        assert!(admission_tracks(&elst_moov(elst_v1_tail, 3000)).is_none());

        let mut stsd_ext_moov = build_moov(50, const_stsz());
        let avc1_pos = stsd_ext_moov.windows(4).position(|k| k == b"avc1").unwrap();
        let stsd_pos = stsd_ext_moov.windows(4).position(|k| k == b"stsd").unwrap();
        let stbl_pos = stsd_ext_moov.windows(4).position(|k| k == b"stbl").unwrap();
        let minf_pos = stsd_ext_moov.windows(4).position(|k| k == b"minf").unwrap();
        let mdia_pos = stsd_ext_moov.windows(4).position(|k| k == b"mdia").unwrap();
        let trak_pos = stsd_ext_moov.windows(4).position(|k| k == b"trak").unwrap();
        let add_len = hidden_moov.len() as u32;
        for pos in [avc1_pos, stsd_pos, stbl_pos, minf_pos, mdia_pos, trak_pos] {
            let cur = u32::from_be_bytes(stsd_ext_moov[pos - 4..pos].try_into().unwrap());
            stsd_ext_moov[pos - 4..pos].copy_from_slice(&(cur + add_len).to_be_bytes());
        }
        let insert_at = avc1_pos - 4 + 86;
        stsd_ext_moov.splice(insert_at..insert_at, hidden_moov.iter().copied());
        assert!(admission_tracks(&stsd_ext_moov).is_none());

        // Reject hoov boxes and meta hdlr resynchronization hidden inside free.
        let mut with_hoov = moov.clone();
        with_hoov.extend_from_slice(&boxed(*b"hoov", &hidden_moov));
        assert!(admission_tracks(&with_hoov).is_none());

        let meta_hdlr = |subtype: &[u8; 4]| {
            let mut body = vec![0u8; 4];
            body.extend_from_slice(subtype);
            body.extend_from_slice(&[0u8; 13]);
            boxed(*b"hdlr", &full(0, &body))
        };
        let mut meta_free_resync = moov.clone();
        let fake_free = boxed(
            *b"free",
            &[meta_hdlr(b"mdir"), hidden_moov.clone()].concat(),
        );
        meta_free_resync
            .extend_from_slice(&boxed(*b"udta", &boxed(*b"meta", &full(0, &fake_free))));
        assert!(admission_tracks(&meta_free_resync).is_none());

        let mut qt_meta_valid = moov.clone();
        let qt_meta = boxed(
            *b"meta",
            &[
                meta_hdlr(b"mdta"),
                boxed(*b"ctry", &[]),
                boxed(*b"lang", &[]),
            ]
            .concat(),
        );
        qt_meta_valid.extend_from_slice(&boxed(*b"udta", &qt_meta));
        assert!(admission_tracks(&qt_meta_valid).is_some());

        // Misplaced elst/stts/hdlr inside udta or minf must be rejected.
        let append_to_trak = |base: &[u8], extra: &[u8]| {
            let mut out = base.to_vec();
            let pos = out.windows(4).position(|k| k == b"trak").unwrap() - 4;
            let len = u32::from_be_bytes(out[pos..pos + 4].try_into().unwrap());
            out[pos..pos + 4].copy_from_slice(&(len + extra.len() as u32).to_be_bytes());
            out.extend_from_slice(extra);
            out
        };
        let misplaced_elst = boxed(*b"udta", &boxed(*b"elst", &whole_track_edit(1500)));
        assert!(admission_tracks(&append_to_trak(&moov, &misplaced_elst)).is_none());
        let misplaced_stts = boxed(
            *b"udta",
            &boxed(*b"stts", &full(0, &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])),
        );
        assert!(admission_tracks(&append_to_trak(&moov, &misplaced_stts)).is_none());

        // Audio stsd validation, conflicting minf/hdlr, and QuickTime visual palette.
        let audio_entry = |fourcc: [u8; 4], qt_ver: u16, ext: &[u8]| {
            let hdr_len = match qt_ver {
                0 => 28,
                1 => 44,
                2 => 64,
                _ => 28,
            };
            let mut body = vec![0u8; hdr_len];
            body[8..10].copy_from_slice(&qt_ver.to_be_bytes());
            body.extend_from_slice(ext);
            boxed(fourcc, &body)
        };
        let audio_trak_with_stsd = |entries: Vec<Vec<u8>>, extra_minf: &[u8]| {
            let mut stsd = (entries.len() as u32).to_be_bytes().to_vec();
            for e in entries {
                stsd.extend_from_slice(&e);
            }
            let mut minf = extra_minf.to_vec();
            minf.extend_from_slice(&boxed(*b"stbl", &boxed(*b"stsd", &full(0, &stsd))));
            let mdia = [meta_hdlr(b"soun"), boxed(*b"minf", &minf)].concat();
            boxed(*b"trak", &boxed(*b"mdia", &mdia))
        };
        for (fourcc, ver, ext) in [
            (*b"mp4a", 0u16, boxed(*b"esds", &[0u8; 8])),
            (*b"ac-3", 1, boxed(*b"dac3", &[0u8; 4])),
            (*b"Opus", 2, boxed(*b"dOps", &[0u8; 8])),
        ] {
            let mut ok_audio = moov.clone();
            ok_audio.extend_from_slice(&audio_trak_with_stsd(
                vec![audio_entry(fourcc, ver, &ext)],
                &[],
            ));
            assert!(
                admission_tracks(&ok_audio).is_some(),
                "valid audio {}",
                String::from_utf8_lossy(&fourcc)
            );
        }
        let mut conflicting_minf_hdlr = moov.clone();
        conflicting_minf_hdlr.extend_from_slice(&audio_trak_with_stsd(
            vec![audio_entry(*b"mp4a", 0, &[])],
            &meta_hdlr(b"vide"),
        ));
        assert!(admission_tracks(&conflicting_minf_hdlr).is_none());

        let mut video_in_soun_stsd = moov.clone();
        video_in_soun_stsd.extend_from_slice(&audio_trak_with_stsd(
            vec![audio_entry(*b"avc1", 0, &[])],
            &[],
        ));
        assert!(admission_tracks(&video_in_soun_stsd).is_none());

        let mut second_audio_hidden = moov.clone();
        second_audio_hidden.extend_from_slice(&audio_trak_with_stsd(
            vec![
                audio_entry(*b"mp4a", 0, &[]),
                audio_entry(*b"mp4a", 0, &hidden_moov),
            ],
            &[],
        ));
        assert!(admission_tracks(&second_audio_hidden).is_none());

        let mut bad_audio_trunc = moov.clone();
        bad_audio_trunc.extend_from_slice(&audio_trak_with_stsd(
            vec![boxed(*b"mp4a", &[0u8; 16])],
            &[],
        ));
        assert!(admission_tracks(&bad_audio_trunc).is_none());

        let mut bad_audio_tail = moov.clone();
        bad_audio_tail.extend_from_slice(&audio_trak_with_stsd(
            vec![audio_entry(*b"mp4a", 0, &[0u8; 3])],
            &[],
        ));
        assert!(admission_tracks(&bad_audio_tail).is_none());

        let mut empty_audio_stsd = moov.clone();
        empty_audio_stsd.extend_from_slice(&audio_trak_with_stsd(vec![], &[]));
        assert!(admission_tracks(&empty_audio_stsd).is_none());

        let mut vmhd_in_audio = moov.clone();
        vmhd_in_audio.extend_from_slice(&audio_trak_with_stsd(
            vec![audio_entry(*b"mp4a", 0, &[])],
            &boxed(*b"vmhd", &full(0, &[0u8; 8])),
        ));
        assert!(admission_tracks(&vmhd_in_audio).is_none());

        let mut alac_wave = moov.clone();
        let wave_free = boxed(*b"wave", &boxed(*b"free", &hidden_moov));
        alac_wave.extend_from_slice(&audio_trak_with_stsd(
            vec![audio_entry(
                *b"alac",
                0,
                &[boxed(*b"alac", &[0u8; 28]), wave_free].concat(),
            )],
            &[],
        ));
        assert!(admission_tracks(&alac_wave).is_none());

        for frag_box in [*b"trex", *b"tfhd", *b"tfdt", *b"trun", *b"sidx"] {
            let mut top_frag = moov.clone();
            top_frag.extend_from_slice(&boxed(frag_box, &full(0, &[])));
            assert!(
                admission_tracks(&top_frag).is_none(),
                "top-level {}",
                String::from_utf8_lossy(&frag_box)
            );
            let mut udta_frag = moov.clone();
            udta_frag.extend_from_slice(&boxed(*b"udta", &boxed(frag_box, &full(0, &[]))));
            assert!(
                admission_tracks(&udta_frag).is_none(),
                "udta->{}",
                String::from_utf8_lossy(&frag_box)
            );
        }

        for heif_tag in [*b"iinf", *b"infe", *b"iloc", *b"pitm", *b"iref"] {
            let mut heif_meta = moov.clone();
            heif_meta.extend_from_slice(&boxed(
                *b"udta",
                &boxed(
                    *b"meta",
                    &full(
                        0,
                        &[meta_hdlr(b"mdir"), boxed(heif_tag, &full(0, &[]))].concat(),
                    ),
                ),
            ));
            assert!(
                admission_tracks(&heif_meta).is_none(),
                "heif tag {}",
                String::from_utf8_lossy(&heif_tag)
            );
        }

        let covr_udta = boxed(
            *b"udta",
            &boxed(
                *b"meta",
                &full(
                    0,
                    &[
                        meta_hdlr(b"mdir"),
                        boxed(
                            *b"ilst",
                            &boxed(
                                *b"covr",
                                &boxed(*b"data", &[0, 0, 0, 13, 0, 0, 0, 0, 0xFF, 0xD8]),
                            ),
                        ),
                    ]
                    .concat(),
                ),
            ),
        );
        let trak_at = moov.windows(4).position(|k| k == b"trak").unwrap() - 4;
        let mut covr_before_trak = moov.clone();
        covr_before_trak.splice(trak_at..trak_at, covr_udta);
        assert!(admission_tracks(&covr_before_trak).is_none());

        for qt_keys in [
            boxed(
                *b"meta",
                &full(
                    0,
                    &[
                        meta_hdlr(b"mdta"),
                        boxed(*b"keys", &full(0, &[])),
                        boxed(*b"ilst", &[]),
                    ]
                    .concat(),
                ),
            ),
            boxed(
                *b"meta",
                &[
                    meta_hdlr(b"mdta"),
                    boxed(*b"keys", &full(0, &[])),
                    boxed(*b"ilst", &[]),
                ]
                .concat(),
            ),
        ] {
            let mut with_keys = moov.clone();
            with_keys.extend_from_slice(&boxed(*b"udta", &qt_keys));
            assert!(admission_tracks(&with_keys).is_none());
        }

        let mut mere_leaf = moov.clone();
        mere_leaf.extend_from_slice(&boxed(*b"mere", &full(0, &[0u8; 12])));
        assert!(admission_tracks(&mere_leaf).is_some());

        for depth in [8u16, 0x0041, 0x0042, 0x0044, 0x0048] {
            let mut palette_video = build_moov(50, const_stsz());
            let stsd_p = palette_video.windows(4).position(|k| k == b"stsd").unwrap() + 4;
            palette_video[stsd_p + 8 + 82..stsd_p + 8 + 84].copy_from_slice(&depth.to_be_bytes());
            palette_video[stsd_p + 8 + 84..stsd_p + 8 + 86].copy_from_slice(&0u16.to_be_bytes());
            assert!(
                admission_tracks(&palette_video).is_none(),
                "depth={depth:#x}"
            );
        }

        // FFmpeg av_reduce(..., INT_MAX) snaps 24_000_000_048 / 1_600_000_003 to 15/1; reject oversized reduced rationals.
        let mut big_ratio_mvhd = vec![0u8; 8];
        big_ratio_mvhd.extend_from_slice(&1000u32.to_be_bytes());
        big_ratio_mvhd.extend_from_slice(&1600u32.to_be_bytes());
        big_ratio_mvhd.extend_from_slice(&[0u8; 80]);
        let mut big_ratio_mdhd = vec![0u8; 8];
        big_ratio_mdhd.extend_from_slice(&1_000_000_002u32.to_be_bytes());
        big_ratio_mdhd.extend_from_slice(&1_600_000_003u32.to_be_bytes());
        big_ratio_mdhd.extend_from_slice(&[0u8; 4]);
        let mut big_ratio_avc1 = vec![0u8; 24];
        big_ratio_avc1.extend_from_slice(&320u16.to_be_bytes());
        big_ratio_avc1.extend_from_slice(&240u16.to_be_bytes());
        big_ratio_avc1.extend_from_slice(&[0u8; 50]);
        let mut big_ratio_stsd = 1u32.to_be_bytes().to_vec();
        big_ratio_stsd.extend_from_slice(&boxed(*b"avc1", &big_ratio_avc1));
        let mut big_ratio_stts = 2u32.to_be_bytes().to_vec();
        for (count, d) in [(23u32, 66_666_667u32), (1, 66_666_662)] {
            big_ratio_stts.extend_from_slice(&count.to_be_bytes());
            big_ratio_stts.extend_from_slice(&d.to_be_bytes());
        }
        let mut big_ratio_stsz = 1u32.to_be_bytes().to_vec();
        big_ratio_stsz.extend_from_slice(&24u32.to_be_bytes());
        let big_ratio_stbl = [
            boxed(*b"stsd", &full(0, &big_ratio_stsd)),
            boxed(*b"stts", &full(0, &big_ratio_stts)),
            boxed(*b"stsz", &full(0, &big_ratio_stsz)),
        ]
        .concat();
        let big_ratio_mdia = [
            boxed(*b"mdhd", &full(0, &big_ratio_mdhd)),
            meta_hdlr(b"vide"),
            boxed(*b"minf", &boxed(*b"stbl", &big_ratio_stbl)),
        ]
        .concat();
        let big_ratio_moov = [
            boxed(*b"mvhd", &full(0, &big_ratio_mvhd)),
            boxed(*b"trak", &boxed(*b"mdia", &big_ratio_mdia)),
        ]
        .concat();
        assert!(admission_tracks(&big_ratio_moov).is_none());

        // QuickTime 4-byte zero terminator on visual sample entry stays accepted.
        let mut qt_term_video = build_moov(50, const_stsz());
        for tag in [*b"avc1", *b"stsd", *b"stbl", *b"minf", *b"mdia", *b"trak"] {
            let pos = qt_term_video.windows(4).position(|k| k == tag).unwrap();
            let cur = u32::from_be_bytes(qt_term_video[pos - 4..pos].try_into().unwrap());
            qt_term_video[pos - 4..pos].copy_from_slice(&(cur + 4).to_be_bytes());
        }
        let term_at = qt_term_video.windows(4).position(|k| k == b"avc1").unwrap() - 4 + 86;
        qt_term_video.splice(term_at..term_at, [0u8; 4]);
        assert!(admission_tracks(&qt_term_video).is_some());

        // Reject v1 elst segment > i64::MAX and ensure mutated frames do not overflow frame_rates.
        let big_seg = 11_529_215_040_699_760_640u64;
        let mut big_mvhd = vec![0u8; 16];
        big_mvhd.extend_from_slice(&2_147_483_647u32.to_be_bytes());
        big_mvhd.extend_from_slice(&big_seg.to_be_bytes());
        big_mvhd.extend_from_slice(&[0u8; 80]);
        let mut big_mdhd = vec![0u8; 16];
        big_mdhd.extend_from_slice(&1u32.to_be_bytes());
        big_mdhd.extend_from_slice(&(5u64 * 1_073_741_824).to_be_bytes());
        big_mdhd.extend_from_slice(&[0u8; 4]);
        let mut big_avc1 = vec![0u8; 24];
        big_avc1.extend_from_slice(&320u16.to_be_bytes());
        big_avc1.extend_from_slice(&240u16.to_be_bytes());
        big_avc1.extend_from_slice(&[0u8; 50]);
        let mut big_stsd = 1u32.to_be_bytes().to_vec();
        big_stsd.extend_from_slice(&boxed(*b"avc1", &big_avc1));
        let mut big_stts = 1u32.to_be_bytes().to_vec();
        big_stts.extend_from_slice(&5u32.to_be_bytes());
        big_stts.extend_from_slice(&1_073_741_824u32.to_be_bytes());
        let mut big_stsz = 1u32.to_be_bytes().to_vec();
        big_stsz.extend_from_slice(&5u32.to_be_bytes());
        let mut big_elst_v1 = full(1, &1u32.to_be_bytes());
        big_elst_v1.extend_from_slice(&big_seg.to_be_bytes());
        big_elst_v1.extend_from_slice(&0i64.to_be_bytes());
        big_elst_v1.extend_from_slice(&1u16.to_be_bytes());
        big_elst_v1.extend_from_slice(&0u16.to_be_bytes());
        let big_stbl = [
            boxed(*b"stsd", &full(0, &big_stsd)),
            boxed(*b"stts", &full(0, &big_stts)),
            boxed(*b"stsz", &full(0, &big_stsz)),
        ]
        .concat();
        let big_mdia = [
            boxed(*b"mdhd", &full(1, &big_mdhd)),
            meta_hdlr(b"vide"),
            boxed(*b"minf", &boxed(*b"stbl", &big_stbl)),
        ]
        .concat();
        let big_moov = [
            boxed(*b"mvhd", &full(1, &big_mvhd)),
            boxed(
                *b"trak",
                &[
                    boxed(*b"edts", &boxed(*b"elst", &big_elst_v1)),
                    boxed(*b"mdia", &big_mdia),
                ]
                .concat(),
            ),
        ]
        .concat();
        assert!(admission_tracks(&big_moov).is_none());

        let mut track = admission_tracks(&moov).unwrap()[0];
        track.frames = usize::MAX;
        assert!(track.frame_rates().all(f64::is_finite));
    }
}
