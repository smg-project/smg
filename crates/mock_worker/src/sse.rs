//! Byte-level SSE line splitter shared by the crate's streaming clients.

use std::{error::Error, fmt};

/// Maximum byte size of one SSE line or one assembled SSE event payload (1 MiB).
pub const MAX_SSE_EVENT_BYTES: usize = 1024 * 1024;

/// Error returned when splitting an SSE byte stream into lines.
#[derive(Debug, PartialEq, Eq)]
pub enum SplitError<E> {
    /// A line exceeded the configured byte limit.
    LineTooLong { limit: usize },
    /// The caller's line callback returned an error.
    Callback(E),
}

impl<E: fmt::Display> fmt::Display for SplitError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineTooLong { limit } => write!(f, "SSE line exceeded {limit} bytes"),
            Self::Callback(err) => err.fmt(f),
        }
    }
}

impl<E: Error + 'static> Error for SplitError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::LineTooLong { .. } => None,
            Self::Callback(err) => err.source(),
        }
    }
}

/// Splits a chunked SSE byte stream on `\n`, `\r\n`, and bare `\r`.
#[derive(Debug, Default)]
pub struct LineSplitter {
    line_buf: Vec<u8>,
    skip_lf: bool,
    max_line_bytes: Option<usize>,
    exceeded: Option<usize>,
}

impl LineSplitter {
    /// Creates a splitter with an optional per-line byte limit.
    pub fn new(max_line_bytes: Option<usize>) -> Self {
        Self {
            max_line_bytes,
            ..Self::default()
        }
    }

    /// Feeds a chunk of bytes and hands each completed line to `on_line`.
    ///
    /// # Errors
    ///
    /// `LineTooLong` is sticky: every later `try_feed` and `finish` returns it
    /// again without calling `on_line`, and the over-long line is never handed
    /// over. After `Callback`, the failed line is dropped and the rest of
    /// `bytes` is not read, so the caller stops feeding.
    pub fn try_feed<E>(
        &mut self,
        bytes: &[u8],
        mut on_line: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), SplitError<E>> {
        if let Some(limit) = self.exceeded {
            return Err(SplitError::LineTooLong { limit });
        }
        for &b in bytes {
            if std::mem::take(&mut self.skip_lf) && b == b'\n' {
                continue;
            }
            if b == b'\r' || b == b'\n' {
                self.skip_lf = b == b'\r';
                let res = on_line(&self.line_buf);
                self.line_buf.clear();
                res.map_err(SplitError::Callback)?;
            } else {
                if let Some(limit) = self.max_line_bytes.filter(|&n| self.line_buf.len() >= n) {
                    self.exceeded = Some(limit);
                    return Err(SplitError::LineTooLong { limit });
                }
                self.line_buf.push(b);
            }
        }
        Ok(())
    }

    /// Hands any pending non-empty trailing line to `on_line` at end of stream.
    ///
    /// # Errors
    ///
    /// Returns `LineTooLong` if a prior `try_feed` exceeded the limit, or
    /// `Callback` if `on_line` fails.
    pub fn finish<E>(
        &mut self,
        mut on_line: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), SplitError<E>> {
        if let Some(limit) = self.exceeded {
            return Err(SplitError::LineTooLong { limit });
        }
        self.skip_lf = false;
        if self.line_buf.is_empty() {
            return Ok(());
        }
        let res = on_line(&self.line_buf);
        self.line_buf.clear();
        res.map_err(SplitError::Callback)
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    fn try_collect(
        splitter: &mut LineSplitter,
        bytes: &[u8],
        out: &mut Vec<Vec<u8>>,
    ) -> Result<(), SplitError<Infallible>> {
        splitter.try_feed(bytes, |line| {
            out.push(line.to_vec());
            Ok(())
        })
    }

    fn feed_all(splitter: &mut LineSplitter, bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        try_collect(splitter, bytes, &mut out).expect("feed succeeds");
        out
    }

    fn finish_all(splitter: &mut LineSplitter) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        splitter
            .finish(|line| -> Result<(), Infallible> {
                out.push(line.to_vec());
                Ok(())
            })
            .expect("finish succeeds");
        out
    }

    fn lines(slices: &[&[u8]]) -> Vec<Vec<u8>> {
        slices.iter().map(|s| s.to_vec()).collect()
    }

    #[test]
    fn splits_lf_crlf_cr_and_cross_chunk_boundaries_immediately() {
        let mut s = LineSplitter::default();
        assert_eq!(feed_all(&mut s, b"a\nb\n"), lines(&[b"a", b"b"]));
        assert_eq!(feed_all(&mut s, b"c\r\nd\r\n"), lines(&[b"c", b"d"]));
        assert_eq!(feed_all(&mut s, b"e\rf\r"), lines(&[b"e", b"f"]));

        let mut split_crlf = LineSplitter::default();
        assert_eq!(feed_all(&mut split_crlf, b"one\r"), lines(&[b"one"]));
        assert!(feed_all(&mut split_crlf, b"\n").is_empty());
        assert_eq!(feed_all(&mut split_crlf, b"two\r"), lines(&[b"two"]));
        assert_eq!(feed_all(&mut split_crlf, b"three\n"), lines(&[b"three"]));

        let mut clear_skip = LineSplitter::default();
        assert_eq!(
            feed_all(&mut clear_skip, b"a\rb\nc\n"),
            lines(&[b"a", b"b", b"c"])
        );
    }

    #[test]
    fn mixed_stream_matches_uncut_at_every_split_offset_and_single_bytes() {
        let stream =
            b": ping\r\ndata: 1\n\ndata: 2\r\ndata: 3\r\r\n\r\rdata: 4\r\n\r\ndata: 5\r\n\ntail";
        let expected_fed = lines(&[
            b": ping", b"data: 1", b"", b"data: 2", b"data: 3", b"", b"", b"", b"data: 4", b"",
            b"data: 5", b"",
        ]);
        let mut expected_all = expected_fed.clone();
        expected_all.push(b"tail".to_vec());

        let mut whole = LineSplitter::default();
        let mut whole_lines = feed_all(&mut whole, stream);
        assert_eq!(whole_lines, expected_fed);
        whole_lines.extend(finish_all(&mut whole));
        assert_eq!(whole_lines, expected_all);

        for split in 0..=stream.len() {
            let mut s = LineSplitter::default();
            let mut got = feed_all(&mut s, &stream[..split]);
            got.extend(feed_all(&mut s, &stream[split..]));
            assert_eq!(got, expected_fed, "fed lines differed at split {split}");
            got.extend(finish_all(&mut s));
            assert_eq!(
                got, expected_all,
                "finished lines differed at split {split}"
            );
        }

        let mut byte_by_byte = LineSplitter::default();
        let mut got: Vec<Vec<u8>> = stream
            .chunks(1)
            .flat_map(|c| feed_all(&mut byte_by_byte, c))
            .collect();
        assert_eq!(got, expected_fed);
        got.extend(finish_all(&mut byte_by_byte));
        assert_eq!(got, expected_all);
    }

    #[test]
    fn emits_empty_lines_for_each_line_ending() {
        for raw in [&b"\n"[..], b"\r\n", b"\r"] {
            assert_eq!(feed_all(&mut LineSplitter::default(), raw), lines(&[b""]));
        }
        for raw in [&b"\n\n"[..], b"\r\n\r\n", b"\r\r"] {
            assert_eq!(
                feed_all(&mut LineSplitter::default(), raw),
                lines(&[b"", b""])
            );
        }
        for raw in [&b"a\n\n"[..], b"a\r\n\r\n", b"a\r\r"] {
            assert_eq!(
                feed_all(&mut LineSplitter::default(), raw),
                lines(&[b"a", b""])
            );
        }
    }

    #[test]
    fn enforces_line_limit_before_push_and_rejects_further_calls() {
        let mut s = LineSplitter::new(Some(4));
        let mut got = Vec::new();
        try_collect(&mut s, b"abc\nabcd\n", &mut got).expect("limit - 1 and limit pass");
        assert_eq!(got, lines(&[b"abc", b"abcd"]));

        try_collect(&mut s, b"abcd", &mut got).expect("limit pending bytes pass before EOL");
        assert_eq!(s.line_buf.len(), 4);

        let err = try_collect(&mut s, b"e\nnext\n", &mut got).unwrap_err();
        assert_eq!(err, SplitError::LineTooLong { limit: 4 });
        assert_eq!(err.to_string(), "SSE line exceeded 4 bytes");
        assert_eq!(s.line_buf.len(), 4);
        assert_eq!(got.len(), 2);

        assert_eq!(
            try_collect(&mut s, b"\nnext\n", &mut got),
            Err(SplitError::LineTooLong { limit: 4 })
        );
        assert_eq!(
            s.finish(|line| -> Result<(), Infallible> {
                got.push(line.to_vec());
                Ok(())
            }),
            Err(SplitError::LineTooLong { limit: 4 })
        );
        assert_eq!(got.len(), 2);

        let mut mid = LineSplitter::new(Some(4));
        let mut before = Vec::new();
        assert_eq!(
            try_collect(&mut mid, b"ok\nabcde\nafter\n", &mut before),
            Err(SplitError::LineTooLong { limit: 4 })
        );
        assert_eq!(before, lines(&[b"ok"]));
        assert_eq!(mid.line_buf, b"abcd");

        let mut zero = LineSplitter::new(Some(0));
        let mut empty = Vec::new();
        try_collect(&mut zero, b"\n", &mut empty).expect("empty line passes with limit 0");
        assert_eq!(empty, lines(&[b""]));
        assert_eq!(
            try_collect(&mut zero, b"a", &mut empty),
            Err(SplitError::LineTooLong { limit: 0 })
        );
        assert_eq!(zero.line_buf.capacity(), 0);
    }

    #[test]
    fn enforces_max_sse_event_bytes_and_bounds_64_mib_without_eol() {
        assert_eq!(MAX_SSE_EVENT_BYTES, 1024 * 1024);
        let mut s = LineSplitter::new(Some(MAX_SSE_EVENT_BYTES));
        let mut got = Vec::new();
        let chunk = vec![b'a'; 64 * 1024];
        let chunks_per_mib = MAX_SSE_EVENT_BYTES / chunk.len();
        for _ in 0..chunks_per_mib {
            try_collect(&mut s, &chunk, &mut got).expect("up to 1 MiB fits");
        }
        assert_eq!(s.line_buf.len(), MAX_SSE_EVENT_BYTES);
        assert_eq!(s.line_buf.capacity(), MAX_SSE_EVENT_BYTES);

        let remaining_chunks = 64 * chunks_per_mib - chunks_per_mib;
        for _ in 0..remaining_chunks {
            assert_eq!(
                try_collect(&mut s, &chunk, &mut got),
                Err(SplitError::LineTooLong {
                    limit: MAX_SSE_EVENT_BYTES
                })
            );
        }
        assert_eq!(s.line_buf.len(), MAX_SSE_EVENT_BYTES);
        assert_eq!(s.line_buf.capacity(), MAX_SSE_EVENT_BYTES);
        assert!(got.is_empty());
    }

    #[test]
    fn finish_emits_pending_non_empty_line_once_only() {
        assert!(finish_all(&mut LineSplitter::default()).is_empty());

        let mut pending = LineSplitter::default();
        assert!(feed_all(&mut pending, b"tail").is_empty());
        assert_eq!(finish_all(&mut pending), lines(&[b"tail"]));
        assert!(finish_all(&mut pending).is_empty());

        for terminated in [&b"a\n"[..], b"a\r\n", b"a\r"] {
            let mut s = LineSplitter::default();
            assert_eq!(feed_all(&mut s, terminated), lines(&[b"a"]));
            assert!(finish_all(&mut s).is_empty());
        }

        let mut failing = LineSplitter::default();
        assert!(feed_all(&mut failing, b"tail").is_empty());
        assert_eq!(
            failing.finish(|_| Err("eof-stop")),
            Err(SplitError::Callback("eof-stop"))
        );
        assert!(finish_all(&mut failing).is_empty());

        let mut after_cr = LineSplitter::default();
        assert_eq!(feed_all(&mut after_cr, b"a\r"), lines(&[b"a"]));
        assert!(finish_all(&mut after_cr).is_empty());
        assert_eq!(feed_all(&mut after_cr, b"\nb\n"), lines(&[b"", b"b"]));
    }

    #[test]
    fn crlf_followed_by_lf_emits_empty_line_across_cuts() {
        assert_eq!(
            feed_all(&mut LineSplitter::default(), b"\r\n\n"),
            lines(&[b"", b""])
        );
        assert_eq!(
            feed_all(&mut LineSplitter::default(), b"a\r\n\nb\n"),
            lines(&[b"a", b"", b"b"])
        );

        let mut cut_after_cr = LineSplitter::default();
        let mut got = feed_all(&mut cut_after_cr, b"a\r");
        got.extend(feed_all(&mut cut_after_cr, b"\n\nb\n"));
        assert_eq!(got, lines(&[b"a", b"", b"b"]));

        let mut cut_after_crlf = LineSplitter::default();
        let mut got = feed_all(&mut cut_after_crlf, b"a\r\n");
        got.extend(feed_all(&mut cut_after_crlf, b"\nb\n"));
        assert_eq!(got, lines(&[b"a", b"", b"b"]));
    }

    #[test]
    fn callback_error_stops_mid_chunk_after_prior_lines() {
        let mut s = LineSplitter::default();
        let mut seen = Vec::new();
        let err = s
            .try_feed(b"one\ntwo\nthree\n", |line| {
                seen.push(line.to_vec());
                (line != b"two").then_some(()).ok_or("stop")
            })
            .unwrap_err();
        assert_eq!(err, SplitError::Callback("stop"));
        assert_eq!(seen, lines(&[b"one", b"two"]));
        assert!(s.line_buf.is_empty());
        assert!(finish_all(&mut s).is_empty());

        let mut cr_stop = LineSplitter::default();
        assert_eq!(
            cr_stop.try_feed(b"one\r\ntwo\n", |_| Err("stop-cr")),
            Err(SplitError::Callback("stop-cr"))
        );
        assert!(cr_stop.skip_lf);
        assert!(cr_stop.line_buf.is_empty());
    }

    #[test]
    fn split_error_source_forwards_inner_source() {
        #[derive(Debug)]
        struct Leaf;
        impl fmt::Display for Leaf {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("leaf")
            }
        }
        impl Error for Leaf {}

        #[derive(Debug)]
        struct Outer(Leaf);
        impl fmt::Display for Outer {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("outer")
            }
        }
        impl Error for Outer {
            fn source(&self) -> Option<&(dyn Error + 'static)> {
                Some(&self.0)
            }
        }

        let chained = SplitError::Callback(Outer(Leaf));
        let mut msgs = vec![chained.to_string()];
        let mut cur: Option<&dyn Error> = chained.source();
        while let Some(err) = cur {
            msgs.push(err.to_string());
            cur = err.source();
        }
        assert_eq!(msgs, vec!["outer", "leaf"]);

        let leaf_only = SplitError::Callback(Leaf);
        assert_eq!(leaf_only.to_string(), "leaf");
        assert!(leaf_only.source().is_none());

        let too_long: SplitError<Leaf> = SplitError::LineTooLong { limit: 4 };
        assert!(too_long.source().is_none());
    }

    #[test]
    fn passes_invalid_utf8_bytes_unchanged() {
        let mut s = LineSplitter::default();
        let raw = b"\xff\xfe\x80\x81\n\xc0\xaf\r\n\xf0\x28\x8c\x28\r\xed\xa0\x80";
        let mut got = feed_all(&mut s, raw);
        got.extend(finish_all(&mut s));
        assert_eq!(
            got,
            lines(&[
                b"\xff\xfe\x80\x81",
                b"\xc0\xaf",
                b"\xf0\x28\x8c\x28",
                b"\xed\xa0\x80"
            ])
        );
    }

    #[test]
    fn reuses_line_buffer_without_leaking_longer_line_tail() {
        let mut s = LineSplitter::default();
        let mut long = vec![b'z'; 256];
        long.push(b'\n');
        assert_eq!(feed_all(&mut s, &long), vec![vec![b'z'; 256]]);
        let (cap, ptr) = (s.line_buf.capacity(), s.line_buf.as_ptr());
        assert!(cap >= 256);

        assert_eq!(feed_all(&mut s, b"abc\n"), lines(&[b"abc"]));
        assert_eq!(s.line_buf.capacity(), cap);
        assert_eq!(s.line_buf.as_ptr(), ptr);
    }
}
