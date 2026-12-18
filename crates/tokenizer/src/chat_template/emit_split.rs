//! AST-verified, fail-closed load-time splitting of `EmitExpr` `~` concatenation chains.
//!
//! Splits single-line `{{ a ~ b ~ c }}` emits into raw literals and consecutive tags so each
//! operand writes straight to the output buffer once, while the zero-copy `__smg_cat` filter
//! preserves exact `~` Display formatting.

use std::fmt::Write;

use minijinja::{
    machinery::{
        ast::{BinOpKind, Expr, Stmt},
        parse, WhitespaceConfig,
    },
    syntax::SyntaxConfig,
    Environment, Value,
};

use super::spelled_by_python;

const CONCAT_FILTER: &str = "__smg_cat";

/// Registers only the internal emit-split filter when referenced by a lowered `"chat"` template.
pub(super) fn register_filters(env: &mut Environment<'_>) {
    let source = env
        .get_template("chat")
        .ok()
        .map(|template| template.source().to_owned());
    let Some(source) = source else {
        return;
    };
    if source.contains(CONCAT_FILTER) {
        env.add_filter(CONCAT_FILTER, |value: Value| {
            if spelled_by_python(&value) {
                Value::from(value.to_string())
            } else {
                value
            }
        });
    }
}

/// Walks every `Stmt` variant explicitly (no wildcard arms), failing closed on unsupported blocks.
fn collect_stmt<'a>(stmt: &'a Stmt<'a>, emits: &mut Vec<(usize, &'a Expr<'a>)>) -> bool {
    let mut all = |stmts: &'a [Stmt<'a>]| stmts.iter().all(|child| collect_stmt(child, emits));
    match stmt {
        Stmt::Template(template) => all(&template.children),
        Stmt::EmitExpr(emit) => {
            if matches!(
                &emit.expr,
                Expr::BinOp(binop) if matches!(binop.op, BinOpKind::Concat)
            ) {
                emits.push((emit.span().start_offset as usize, &emit.expr));
            }
            true
        }
        Stmt::EmitRaw(_) | Stmt::Set(_) | Stmt::Continue(_) | Stmt::Break(_) => true,
        Stmt::SetBlock(set_block) => all(&set_block.body),
        Stmt::ForLoop(for_loop) if !for_loop.recursive => {
            all(&for_loop.body) && all(&for_loop.else_body)
        }
        Stmt::IfCond(if_cond) => all(&if_cond.true_body) && all(&if_cond.false_body),
        Stmt::Macro(macro_decl) => all(&macro_decl.body),
        Stmt::FilterBlock(filter_block) => all(&filter_block.body),
        Stmt::ForLoop(_)
        | Stmt::AutoEscape(_)
        | Stmt::WithBlock(_)
        | Stmt::CallBlock(_)
        | Stmt::Do(_)
        | Stmt::Block(_)
        | Stmt::Import(_)
        | Stmt::FromImport(_)
        | Stmt::Extends(_)
        | Stmt::Include(_) => false,
    }
}

enum Piece<'a> {
    Lit(String),
    Expr(&'a str, Option<&'static str>),
}

/// Rewrites eligible `EmitExpr` `~` chains using an already-parsed AST.
pub(super) fn split_emit_concats_from_ast(source: &str, ast: &Stmt<'_>) -> Option<String> {
    rewrite_from_ast(source, ast).0
}

pub(super) fn rewrite_from_ast(source: &str, ast: &Stmt<'_>) -> (Option<String>, usize) {
    #[cfg(test)]
    if DISABLE_FOR_TEST.with(std::cell::Cell::get) {
        return (None, 0);
    }
    let mut emits = Vec::new();
    if source.contains("__smg_") || !collect_stmt(ast, &mut emits) || emits.is_empty() {
        return (None, 0);
    }
    let mut edits = Vec::new();
    for &(emit_start, expr) in &emits {
        if let Some((start, end, strip_open, strip_close)) =
            verify_emit_tag(source, emit_start, expr)
        {
            if let Some(pieces) = build_pieces(source, expr) {
                edits.push((start, end, format_tag(strip_open, strip_close, &pieces)));
            }
        }
    }
    if edits.is_empty() {
        return (None, 0);
    }
    let count = edits.len();
    edits.sort_by_key(|(start, _, _)| *start);
    let mut out = String::with_capacity(source.len() + count * 16);
    let mut cursor = 0usize;
    for (start, end, replacement) in edits {
        if start < cursor || end > source.len() {
            return (None, 0);
        }
        out.push_str(&source[cursor..start]);
        out.push_str(&replacement);
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    (Some(out), count)
}

/// Parses `source` and splits eligible `EmitExpr` `~` chains.
pub(super) fn split_emit_concats(source: &str) -> Option<String> {
    if source.contains("__smg_") || !source.contains('~') {
        return None;
    }
    parse(source, "chat", SyntaxConfig {}, WhitespaceConfig::default())
        .ok()
        .and_then(|ast| split_emit_concats_from_ast(source, &ast))
}

/// Verifies `emit` is single-line with no outer parens, returning tag bounds and strip flags.
fn verify_emit_tag(
    source: &str,
    emit_start: usize,
    expr: &Expr<'_>,
) -> Option<(usize, usize, bool, bool)> {
    let (expr_start, expr_end) = balanced_expr_bounds(source, expr)?;
    let head = source.get(emit_start..expr_start)?;
    if head.contains('\n') || source.get(expr_start..expr_end)?.contains('\n') {
        return None;
    }
    let open = head.strip_prefix("{{")?;
    let (strip_open, rest) = match open.strip_prefix('-') {
        Some(trimmed) => (true, trimmed),
        None if open.starts_with('+') => return None,
        None => (false, open),
    };
    if !rest
        .bytes()
        .all(|byte| matches!(byte, b' ' | b'\t' | b'\r'))
    {
        return None;
    }
    let tail = source[expr_end..].trim_start_matches([' ', '\t', '\r']);
    let (strip_close, close_len) = match tail.as_bytes() {
        [b'-', b'}', b'}', ..] => (true, 3),
        [b'}', b'}', ..] => (false, 2),
        _ => return None,
    };
    let end = source.len() - tail.len() + close_len;
    Some((emit_start, end, strip_open, strip_close))
}

/// Computes `(start, end)` from `expr`'s leftmost child to its end, expanding over matched `(...)`.
fn balanced_expr_bounds(source: &str, expr: &Expr<'_>) -> Option<(usize, usize)> {
    let (mut start, mut end) = raw_expr_bounds(expr);
    let (mut need_open, mut need_close) = paren_imbalance(source.get(start..end)?);
    while need_open > 0 {
        start = source[..start]
            .trim_end_matches([' ', '\t', '\r'])
            .strip_suffix('(')?
            .len();
        need_open -= 1;
    }
    while need_close > 0 {
        let after = source[end..].trim_start_matches([' ', '\t', '\r']);
        end = source.len() - after.strip_prefix(')')?.len();
        need_close -= 1;
    }
    (paren_imbalance(source.get(start..end)?) == (0, 0)).then_some((start, end))
}

fn raw_expr_bounds(expr: &Expr<'_>) -> (usize, usize) {
    let span = expr.span();
    let mut start = span.start_offset as usize;
    let end = span.end_offset as usize;
    let left = match expr {
        Expr::BinOp(binop) => Some(&binop.left),
        Expr::Compare(compare) => Some(&compare.expr),
        Expr::IfExpr(if_expr) => Some(&if_expr.true_expr),
        Expr::Filter(filter) => filter.expr.as_ref(),
        Expr::Test(test) => Some(&test.expr),
        Expr::GetAttr(get_attr) => Some(&get_attr.expr),
        Expr::GetItem(get_item) => Some(&get_item.expr),
        Expr::Slice(slice) => Some(&slice.expr),
        Expr::Call(call) => Some(&call.expr),
        Expr::Var(_) | Expr::Const(_) | Expr::UnaryOp(_) | Expr::List(_) | Expr::Map(_) => None,
    };
    if let Some(child) = left {
        start = start.min(raw_expr_bounds(child).0);
    }
    (start, end)
}

fn paren_imbalance(fragment: &str) -> (usize, usize) {
    let bytes = fragment.as_bytes();
    let mut idx = 0usize;
    let mut open = 0usize;
    let mut close = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\'' | b'"' => {
                let quote = bytes[idx];
                idx += 1;
                while idx < bytes.len() && bytes[idx] != quote {
                    idx += if bytes[idx] == b'\\' { 2 } else { 1 };
                }
            }
            b'(' => open += 1,
            b')' if open > 0 => open -= 1,
            b')' => close += 1,
            _ => {}
        }
        idx += 1;
    }
    (close, open)
}

fn push_operand<'a>(
    pieces: &mut Vec<Piece<'a>>,
    source: &'a str,
    expr: &Expr<'_>,
    guard_filter: &'static str,
) -> Option<()> {
    if let Expr::Const(constant) = expr {
        if let Some(literal) = constant.value.as_str() {
            match pieces.last_mut() {
                Some(Piece::Lit(prev)) => prev.push_str(literal),
                _ => pieces.push(Piece::Lit(literal.to_owned())),
            }
            return Some(());
        }
    }
    let (start, end) = balanced_expr_bounds(source, expr)?;
    pieces.push(Piece::Expr(source.get(start..end)?, Some(guard_filter)));
    Some(())
}

fn push_concat<'a>(pieces: &mut Vec<Piece<'a>>, source: &'a str, expr: &Expr<'_>) -> Option<()> {
    match expr {
        Expr::BinOp(binop) if matches!(binop.op, BinOpKind::Concat) => {
            push_concat(pieces, source, &binop.left)?;
            push_concat(pieces, source, &binop.right)
        }
        _ => push_operand(pieces, source, expr, CONCAT_FILTER),
    }
}

fn build_pieces<'a>(source: &'a str, expr: &Expr<'_>) -> Option<Vec<Piece<'a>>> {
    let Expr::BinOp(root) = expr else {
        return None;
    };
    let mut pieces = Vec::new();
    match root.op {
        BinOpKind::Concat => push_concat(&mut pieces, source, expr)?,
        _ => return None,
    }
    if pieces.len() > 1 {
        pieces.retain(|piece| !matches!(piece, Piece::Lit(literal) if literal.is_empty()));
    }
    Some(pieces)
}

fn format_tag(strip_open: bool, strip_close: bool, pieces: &[Piece<'_>]) -> String {
    let mut out = String::new();
    let last = pieces.len() - 1;
    let is_boundary_char = |ch: char| ch.is_whitespace() || matches!(ch, '%' | '#');
    for (idx, piece) in pieces.iter().enumerate() {
        let first = idx == 0;
        let is_last = idx == last;
        let open = if first && strip_open { "{{-" } else { "{{" };
        let close = if is_last && strip_close { "-}}" } else { "}}" };
        let _ = match piece {
            Piece::Lit(literal) => {
                // Non-empty prevents `{#- #}` + `trim_blocks` from eating a trailing `\n` and
                // prevents an empty emit from letting `lstrip_blocks` eat line-leading spaces.
                let raw_ok = !literal.is_empty()
                    && !literal.contains(['{', '}', '\n', '\r'])
                    && !(first && literal.starts_with(is_boundary_char))
                    && !(is_last && (strip_close || literal.ends_with(is_boundary_char)));
                match (raw_ok, first && strip_open) {
                    (true, true) => write!(out, "{{#- #}}{literal}"),
                    (true, false) => write!(out, "{literal}"),
                    (false, _) => write!(
                        out,
                        "{open}{}{close}",
                        serde_json::to_string(literal).unwrap_or_default()
                    ),
                }
            }
            Piece::Expr(raw, Some(filter)) => write!(out, "{open}({raw})|{filter}{close}"),
            Piece::Expr(raw, None) => write!(out, "{open}({raw}){close}"),
        };
    }
    out
}

#[cfg(test)]
std::thread_local! {
    static DISABLE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_emit_split_disabled<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            DISABLE_FOR_TEST.with(|cell| cell.set(self.0));
        }
    }
    let previous = DISABLE_FOR_TEST.with(|cell| cell.replace(true));
    let _guard = Reset(previous);
    f()
}
