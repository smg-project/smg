//! Plans one decoder run per keyframe that owns picks, used only where it clearly beats the
//! sequential decode; a seek that misses a pick leaves it out, and the caller falls back to the
//! sequential decode.

/// What one decoder run costs besides the frames it decodes (starting the
/// process, reading the container's tables, seeking), in source frames.
pub(crate) const RUN_OVERHEAD_FRAMES: usize = 64;

pub(crate) const MAX_SEGMENTS: usize = 1024;

/// A time base finer than this makes the microsecond seek position of a
/// frame ambiguous between two ticks; such streams keep the sequential decode.
const MAX_TIME_BASE_DEN: u64 = 500_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FrameTable {
    frames: Vec<(i64, bool)>,
    time_base: (u64, u64),
    /// The container's start time in microseconds, which the decoder tool
    /// measures its seek position from.
    start_time_us: i64,
}

impl FrameTable {
    /// Packets the demuxer flags for discard (edit list lead-in) are not frames the decoder outputs
    /// and are left out.
    pub(crate) fn parse(listing: &[u8]) -> Option<Self> {
        let listing = std::str::from_utf8(listing).ok()?;
        let mut frames = Vec::new();
        let mut time_base = None;
        let mut start_time_us = None;
        for line in listing.lines() {
            let line = line.trim_end_matches(',');
            let mut fields = line.split(',');
            match fields.next()? {
                "packet" => {
                    let pts = fields.next()?.parse::<i64>().ok()?;
                    let flags = fields.next()?;
                    if flags.contains('C') {
                        return None;
                    }
                    if flags.contains('D') {
                        continue;
                    }
                    frames.push((pts, flags.contains('K')));
                }
                "stream" => {
                    let (num, den) = fields.next()?.split_once('/')?;
                    let parsed = (num.parse::<u64>().ok()?, den.parse::<u64>().ok()?);
                    if parsed.0 == 0 || parsed.1 == 0 {
                        return None;
                    }
                    // A container with programs lists its stream twice.
                    match time_base {
                        None => time_base = Some(parsed),
                        Some(seen) if seen == parsed => {}
                        Some(_) => return None,
                    }
                }
                "format" => {
                    let start = fields.next()?;
                    // No start time: the decoder tool measures from zero.
                    start_time_us = Some(if start == "N/A" {
                        0
                    } else {
                        parse_start_time_us(start)?
                    });
                }
                _ => {}
            }
        }
        let time_base = time_base?;
        if time_base.1 > MAX_TIME_BASE_DEN {
            return None;
        }
        frames.sort_by_key(|(pts, _)| *pts);
        if frames.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return None;
        }
        if !matches!(frames.first(), Some((_, true))) {
            return None;
        }
        let start_time_us = start_time_us.unwrap_or(0);
        // Sorted by `pts` with `num > 0`, so bounding the endpoints bounds every frame.
        relative_us(frames.first()?.0, time_base, start_time_us)?;
        relative_us(frames.last()?.0, time_base, start_time_us)?;
        Some(Self {
            frames,
            time_base,
            start_time_us,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.frames.len()
    }

    fn keyframes_before<'a>(
        &'a self,
        picks: &'a [usize],
    ) -> impl Iterator<Item = (usize, usize, i64)> + 'a {
        let mut keyframe = 0usize;
        let mut cursor = 0usize;
        picks.iter().map(move |&pick| {
            while cursor <= pick {
                if self.frames[cursor].1 {
                    keyframe = cursor;
                }
                cursor += 1;
            }
            (pick, keyframe, self.frames[pick].0)
        })
    }

    fn seek_seconds(&self, index: usize) -> Option<String> {
        let relative_us = relative_us(self.frames[index].0, self.time_base, self.start_time_us)?;
        let sign = if relative_us < 0 { "-" } else { "" };
        let magnitude = relative_us.unsigned_abs();
        let out = format!(
            "{sign}{}.{:06}",
            magnitude / 1_000_000,
            magnitude % 1_000_000
        );
        Some(out)
    }
}

/// Parses fixed-point decimal seconds into exact signed microseconds without `f64` precision loss.
fn parse_start_time_us(start: &str) -> Option<i64> {
    let (negative, unsigned) = match start.as_bytes().first()? {
        b'-' => (true, &start[1..]),
        b'+' => (false, &start[1..]),
        _ => (false, start),
    };
    let (whole, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if (whole.is_empty() && frac.is_empty())
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let secs: i128 = if whole.is_empty() {
        0
    } else {
        whole.parse().ok()?
    };
    let mut us = secs.checked_mul(1_000_000)?;
    let mut scale = 100_000i128;
    for byte in frac.bytes().take(6) {
        us = us.checked_add(i128::from(byte - b'0') * scale)?;
        scale /= 10;
    }
    if frac.as_bytes().get(6).is_some_and(|&digit| digit >= b'5') {
        us = us.checked_add(1)?;
    }
    let signed = if negative { us.checked_neg()? } else { us };
    i64::try_from(signed).ok()
}

/// Round half up to microseconds, for negative timestamps as well.
fn absolute_us(pts: i64, (num, den): (u64, u64)) -> Option<i128> {
    let doubled = i128::from(pts)
        .checked_mul(i128::from(num))?
        .checked_mul(2_000_000)?;
    let den = i128::from(den);
    Some(doubled.checked_add(den)?.div_euclid(2 * den))
}

fn relative_us(pts: i64, time_base: (u64, u64), start_time_us: i64) -> Option<i64> {
    let abs = absolute_us(pts, time_base)?;
    i64::try_from(abs.checked_sub(i128::from(start_time_us))?).ok()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeekSegment {
    pub(crate) seek_seconds: String,
    pub(crate) pts: Vec<i64>,
    pub(crate) decoded_frames: usize,
}

impl SeekSegment {
    /// The trim ends the run once the decoder is past the last pick; `select` alone would run to
    /// the end of the stream looking for a pick the seek missed.
    pub(crate) fn frame_filter(&self) -> String {
        format!("trim=end_pts={},{}", self.end_pts(), self.select_filter())
    }

    pub(crate) fn end_pts(&self) -> i64 {
        self.pts.last().map_or(0, |pts| pts.saturating_add(1))
    }

    /// `\,` keeps the filtergraph parser from splitting the expression.
    pub(crate) fn select_filter(&self) -> String {
        let terms: Vec<String> = self
            .pts
            .iter()
            .map(|pts| format!("eq(pts\\,{pts})"))
            .collect();
        format!("select='{}'", terms.join("+"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeekPlan {
    pub(crate) segments: Vec<SeekSegment>,
    last_pick: usize,
}

impl SeekPlan {
    pub(crate) fn build(table: &FrameTable, total_frames: usize, picks: &[usize]) -> Option<Self> {
        if table.len() != total_frames || picks.is_empty() {
            return None;
        }
        let last_pick = *picks.last()?;
        if last_pick >= total_frames {
            return None;
        }
        let mut segments: Vec<SeekSegment> = Vec::new();
        let mut segment_keyframe = None;
        for (pick, keyframe, pts) in table.keyframes_before(picks) {
            match segments.last_mut() {
                Some(segment) if segment_keyframe == Some(keyframe) => {
                    segment.pts.push(pts);
                    segment.decoded_frames = pick - keyframe + 1;
                }
                _ => {
                    if segments.len() == MAX_SEGMENTS {
                        return None;
                    }
                    segment_keyframe = Some(keyframe);
                    segments.push(SeekSegment {
                        seek_seconds: table.seek_seconds(keyframe)?,
                        pts: vec![pts],
                        decoded_frames: pick - keyframe + 1,
                    });
                }
            }
        }
        Some(Self {
            segments,
            last_pick,
        })
    }

    pub(crate) fn decoded_frames(&self) -> usize {
        self.segments
            .iter()
            .map(|segment| segment.decoded_frames)
            .sum()
    }

    pub(crate) fn sequential_frames(&self) -> usize {
        self.last_pick + 1
    }

    pub(crate) fn cost(&self) -> usize {
        self.decoded_frames()
            .saturating_add(self.segments.len().saturating_mul(RUN_OVERHEAD_FRAMES))
    }

    /// `true` when the plan is at most half the work of the sequential decode.
    pub(crate) fn pays_off(&self) -> bool {
        self.cost().saturating_mul(2) <= self.sequential_frames()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(total: usize, gop: usize, start_time: &str) -> String {
        let mut lines = vec![format!("format,{start_time}")];
        let mut pts: Vec<usize> = (0..total).collect();
        for chunk in pts.chunks_mut(gop) {
            let rest = &mut chunk[1..];
            for pair in rest.chunks_mut(2) {
                if pair.len() == 2 {
                    pair.swap(0, 1);
                }
            }
        }
        for index in pts {
            let key = if index % gop == 0 { "K__" } else { "___" };
            lines.push(format!("packet,{},{key}", index * 512));
        }
        lines.push("stream,1/15360".to_string());
        lines.join("\n")
    }

    #[test]
    fn the_listing_is_read_in_presentation_order() {
        let table = FrameTable::parse(listing(600, 48, "0.000000").as_bytes()).expect("a table");
        assert_eq!(table.len(), 600);
        assert_eq!(table.time_base, (1, 15360));
        assert_eq!(table.start_time_us, 0);
        assert!(table.frames.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(
            table
                .frames
                .iter()
                .enumerate()
                .filter(|(_, (_, key))| *key)
                .map(|(index, _)| index)
                .collect::<Vec<_>>(),
            (0..600).step_by(48).collect::<Vec<_>>()
        );
        assert_eq!(table.seek_seconds(0).as_deref(), Some("0.000000"));
        assert_eq!(table.seek_seconds(48).as_deref(), Some("1.600000"));
        assert_eq!(table.seek_seconds(1).as_deref(), Some("0.033333"));
    }

    #[test]
    fn the_seek_position_is_measured_from_the_container_start() {
        // The listing's timestamps are absolute: a container that starts at
        // 7 s lists its first frame at 7 s, and the decoder tool wants 0.
        let mut shifted = String::new();
        for line in listing(600, 48, "7.000000").lines() {
            if let Some(rest) = line.strip_prefix("packet,") {
                let (pts, flags) = rest.split_once(',').expect("pts and flags");
                let pts: i64 = pts.parse().expect("ticks");
                shifted.push_str(&format!("packet,{},{flags}\n", pts + 7 * 15360));
            } else {
                shifted.push_str(line);
                shifted.push('\n');
            }
        }
        let table = FrameTable::parse(shifted.as_bytes()).expect("a table");
        assert_eq!(table.seek_seconds(0).as_deref(), Some("0.000000"));
        assert_eq!(table.seek_seconds(48).as_deref(), Some("1.600000"));
        assert_eq!(table.seek_seconds(599).as_deref(), Some("19.966667"));
    }

    #[test]
    fn listings_the_plan_cannot_trust_are_declined() {
        let good = listing(96, 48, "0.000000");
        assert!(FrameTable::parse(good.as_bytes()).is_some());
        assert!(FrameTable::parse(good.replace("packet,512,", "packet,N/A,").as_bytes()).is_none());
        assert!(FrameTable::parse(good.replace("512,___", "512,__C").as_bytes()).is_none());
        assert!(
            FrameTable::parse(good.replace("packet,1024,", "packet,512,").as_bytes()).is_none()
        );
        assert!(FrameTable::parse(good.replace("stream,1/15360", "").as_bytes()).is_none());
        assert!(
            FrameTable::parse(good.replace("stream,1/15360", "stream,1/600000").as_bytes())
                .is_none()
        );
        let twice = format!("{good}\nstream,1/15360");
        assert!(FrameTable::parse(twice.as_bytes()).is_some());
        let disagreeing = format!("{good}\nstream,1/90000");
        assert!(FrameTable::parse(disagreeing.as_bytes()).is_none());
        assert!(
            FrameTable::parse(good.replace("packet,0,K__", "packet,0,___").as_bytes()).is_none()
        );
        let with_lead_in = format!("packet,-1024,_D_,\npacket,-512,_D_,\n{good}")
            .replace("format,0.000000", "format,N/A");
        let table = FrameTable::parse(with_lead_in.as_bytes()).expect("a table");
        assert_eq!(table.len(), 96);
        assert_eq!(table.start_time_us, 0);
    }

    #[test]
    fn picks_are_grouped_behind_their_keyframes_and_the_work_is_counted() {
        let table = FrameTable::parse(listing(600, 48, "0.000000").as_bytes()).expect("a table");
        let picks = [0, 37, 48, 49, 101, 250, 598, 599];
        let plan = SeekPlan::build(&table, 600, &picks).expect("a plan");
        let segments: Vec<(&str, Vec<i64>, usize)> = plan
            .segments
            .iter()
            .map(|segment| {
                (
                    segment.seek_seconds.as_str(),
                    segment.pts.clone(),
                    segment.decoded_frames,
                )
            })
            .collect();
        assert_eq!(
            segments,
            vec![
                ("0.000000", vec![0, 37 * 512], 38),
                ("1.600000", vec![48 * 512, 49 * 512], 2),
                ("3.200000", vec![101 * 512], 6),
                ("8.000000", vec![250 * 512], 11),
                ("19.200000", vec![598 * 512, 599 * 512], 24),
            ]
        );
        assert_eq!(plan.decoded_frames(), 38 + 2 + 6 + 11 + 24);
        assert_eq!(plan.sequential_frames(), 600);
        assert_eq!(plan.cost(), 81 + 5 * RUN_OVERHEAD_FRAMES);
        assert!(!plan.pays_off());
        assert_eq!(
            plan.segments[1].select_filter(),
            r"select='eq(pts\,24576)+eq(pts\,25088)'"
        );
        assert_eq!(plan.segments[1].end_pts(), 25089);
        assert_eq!(
            plan.segments[1].frame_filter(),
            r"trim=end_pts=25089,select='eq(pts\,24576)+eq(pts\,25088)'"
        );
        assert_eq!(plan.segments[0].end_pts(), 37 * 512 + 1);
    }

    #[test]
    fn a_long_clip_sampled_sparsely_is_a_clear_win() {
        let total = 54_000;
        let table = FrameTable::parse(listing(total, 250, "0.000000").as_bytes()).expect("a table");
        let picks: Vec<usize> = (0..32).map(|i| i * (total - 1) / 31).collect();
        let plan = SeekPlan::build(&table, total, &picks).expect("a plan");
        assert_eq!(plan.segments.len(), 32);
        assert_eq!(plan.sequential_frames(), total);
        let decoded = plan.decoded_frames();
        assert!(decoded <= 32 * 250, "{decoded}");
        assert!(plan.cost() * 2 <= total, "{}", plan.cost());
        assert!(plan.pays_off());
        let last = plan.segments.last().expect("a run");
        assert_eq!(last.decoded_frames, 250);
        assert_eq!(last.seek_seconds, "1791.666667");
        assert_eq!(last.pts, vec![(total as i64 - 1) * 512]);
    }

    #[test]
    fn a_plan_that_is_no_clear_win_does_not_pay_off() {
        let table = FrameTable::parse(listing(600, 48, "0.000000").as_bytes()).expect("a table");
        let picks: Vec<usize> = (0..600)
            .step_by(48)
            .map(|key| (key + 47).min(599))
            .collect();
        let plan = SeekPlan::build(&table, 600, &picks).expect("a plan");
        assert_eq!(plan.segments.len(), 13);
        assert_eq!(plan.decoded_frames(), 12 * 48 + 24);
        assert!(!plan.pays_off());
        let plan = SeekPlan::build(&table, 600, &[599]).expect("a plan");
        assert_eq!(plan.decoded_frames(), 24);
        assert!(plan.pays_off());
        let plan = SeekPlan::build(&table, 600, &[100]).expect("a plan");
        assert_eq!(plan.decoded_frames(), 5);
        assert!(!plan.pays_off(), "{} frames of work for 101", plan.cost());
    }

    #[test]
    fn a_table_of_another_stream_makes_no_plan() {
        let table = FrameTable::parse(listing(600, 48, "0.000000").as_bytes()).expect("a table");
        assert!(SeekPlan::build(&table, 601, &[0, 599]).is_none());
        assert!(SeekPlan::build(&table, 600, &[0, 600]).is_none());
        assert!(SeekPlan::build(&table, 600, &[]).is_none());
    }

    #[test]
    fn non_finite_or_out_of_range_start_time_is_declined() {
        for bad in [
            "",
            "-",
            "+",
            ".",
            "-.",
            "NaN",
            "inf",
            "-inf",
            "1e20",
            "-1e20",
            "1.2.3",
            " 0.0",
            "9223372036854.775808",
            "9223372036854.7758075",
            "-9223372036854.775809",
            "-9223372036854.7758085",
        ] {
            assert_eq!(
                parse_start_time_us(bad),
                None,
                "start_time={bad:?} must be declined"
            );
            let input = listing(48, 48, bad);
            assert!(
                FrameTable::parse(input.as_bytes()).is_none(),
                "listing with start_time={bad:?} must be declined"
            );
        }

        // Exact i64 microsecond bounds and decimal/rounding forms.
        assert_eq!(parse_start_time_us("9223372036854.775807"), Some(i64::MAX));
        assert_eq!(parse_start_time_us("-9223372036854.775808"), Some(i64::MIN));
        assert_eq!(parse_start_time_us("+1.25"), Some(1_250_000));
        assert_eq!(parse_start_time_us(".5"), Some(500_000));
        assert_eq!(parse_start_time_us("7"), Some(7_000_000));
        assert_eq!(parse_start_time_us("0.120000"), Some(120_000));
        assert_eq!(parse_start_time_us("0.0000004"), Some(0));
        assert_eq!(parse_start_time_us("0.0000005"), Some(1));
        assert_eq!(parse_start_time_us("0.0000006"), Some(1));
        assert_eq!(parse_start_time_us("-0.0000005"), Some(-1));

        let max_start = "format,9223372036854.775807\npacket,0,K__\nstream,1/1";
        let max_table = FrameTable::parse(max_start.as_bytes()).expect("exact i64::MAX start");
        assert_eq!(max_table.start_time_us, i64::MAX);
        assert_eq!(
            max_table.seek_seconds(0).as_deref(),
            Some("-9223372036854.775807")
        );

        let min_start = "format,-9223372036854.775808\npacket,-1,K__\nstream,1/1";
        let min_table = FrameTable::parse(min_start.as_bytes()).expect("exact i64::MIN start");
        assert_eq!(min_table.start_time_us, i64::MIN);
        assert_eq!(
            min_table.seek_seconds(0).as_deref(),
            Some("9223372036853.775808")
        );

        let negative_start = "format,-1.500000\npacket,-30720,K__\npacket,0,___\nstream,1/15360";
        let table = FrameTable::parse(negative_start.as_bytes()).expect("valid negative start");
        assert_eq!(table.start_time_us, -1_500_000);
        let plan = SeekPlan::build(&table, 2, &[0]).expect("plan for negative start");
        assert_eq!(plan.segments[0].seek_seconds, "-0.500000");
    }

    #[test]
    fn overflowing_pts_and_relative_seek_times_are_declined_without_panic() {
        for bad in [
            // i128 multiplication overflow on single frame, last frame, and first frame.
            "format,0.000000\npacket,9223372036854775807,K__\nstream,18446744073709551615/1",
            "format,0.000000\npacket,0,K__\npacket,9223372036854775807,___\nstream,18446744073709551615/1",
            "format,0.000000\npacket,-9223372036854775808,K__\npacket,0,___\nstream,18446744073709551615/1",
            // checked_mul(2_000_000) succeeds (gap 105_727 to i128::MAX) but checked_add(500_000) overflows.
            "format,0.000000\npacket,7112818931059,K__\nstream,11960179579261240338/500000",
            // Valid absolute_us and start_time_us, but relative_us exceeds i64 (ffmpeg int64_t).
            "format,-9223372036854.775808\npacket,0,K__\nstream,1/1",
            "format,9223372036854.775807\npacket,-2,K__\nstream,1/1",
        ] {
            assert!(
                FrameTable::parse(bad.as_bytes()).is_none(),
                "overflowing listing must be declined: {bad}"
            );
        }

        let direct = FrameTable {
            frames: vec![(i64::MAX, true)],
            time_base: (u64::MAX, 1),
            start_time_us: 0,
        };
        assert_eq!(direct.seek_seconds(0), None);
        assert!(SeekPlan::build(&direct, 1, &[0]).is_none());

        // Exact half-microsecond rounding: +1562.5 -> +1563, -1562.5 -> -1562 (half toward +inf).
        assert_eq!(absolute_us(24, (1, 15_360)), Some(1_563));
        assert_eq!(absolute_us(-24, (1, 15_360)), Some(-1_562));
    }
}
