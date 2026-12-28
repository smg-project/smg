//! An output read by its tokens, for the suites that replay text and, by path, for the fuzz crate.

use symphony::quoted::Quoted;

/// `pieces` as a parser is given them, where each begins, and what takes the marks out again. A
/// piece that is a tag's text was the tag's token where `written(at)`; any other tag was spelled.
pub fn quoting(
    tokens: &[&'static str],
    pieces: &[&str],
    written: impl Fn(usize) -> bool,
) -> (String, Vec<usize>, Quoted) {
    let mut quoted = Quoted::new(tokens.iter().map(|token| (0, *token)).collect());
    let (mut text, mut starts, mut read) = (String::new(), Vec::new(), 0);
    for (at, piece) in pieces.iter().enumerate() {
        let from = text.len();
        starts.push(from);
        text.push_str(piece);
        let token = read..read + piece.len();
        read = token.end;
        let is_token = tokens.contains(piece) && written(at);
        quoted.mark(&mut text, from, is_token.then_some(token));
    }
    (text, starts, quoted)
}

/// `text` with each of `tokens` a piece of its own.
pub fn at_tokens<'t>(tokens: &[&str], mut text: &'t str) -> Vec<&'t str> {
    let mut pieces = Vec::new();
    let first = |text: &str| {
        let found = tokens.iter().map(|token| (text.find(token), token.len()));
        found.filter_map(|(at, len)| Some((at?, len))).min()
    };
    while let Some((at, len)) = first(text) {
        pieces.extend([&text[..at], &text[at..at + len]]);
        text = &text[at + len..];
    }
    pieces.push(text);
    pieces.retain(|piece| !piece.is_empty());
    pieces
}
