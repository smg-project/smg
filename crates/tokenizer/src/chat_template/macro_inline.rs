//! Load-time inlining of standalone calls to table-named macros on verified chat templates.
//! Only templates matching [`KNOWN`] are rewritten; GLM-5.3-Flash v1 (`46a050b`) is omitted
//! because `encoders::glm53` renders it natively. Only forms used by the four templates are
//! supported; a future entry needing another form adds it with its pinned source as the test.
//! Before adding an entry to [`KNOWN`]: vendor its fixture with repo and revision; verify bodies
//! read no `loop`/`caller`/`varargs`/`kwargs` or shadowed/rebound globals, no recursive caller
//! nears recursion limit, and bodies are infallible; run differential parity and pin the
//! post-`emit_split`/`lower` digest (`known_templates_inline_to_pinned_digests_and_render_identically` fails if those change).

use std::mem::discriminant;

use minijinja::{
    machinery::{ast::*, parse, tokenize, Token},
    syntax::SyntaxConfig,
};
use rustc_hash::FxHashMap;

use super::{attr_path, render_whitespace};

const FORBID: &[&str] = &["caller", "varargs", "kwargs", "loop", "self"];

pub(super) struct KnownTemplate {
    pub(super) body_len: usize,
    pub(super) blake3_hex: &'static str,
    pub(super) macros: &'static [&'static str],
}

/// Verified published templates admitted for load-time inlining of standalone macro calls. Each
/// entry specifies the `\n`-stripped source byte length, `blake3` hex digest, and macro names.
pub(super) const KNOWN: &[KnownTemplate] = &[
    KnownTemplate {
        body_len: 10949,
        blake3_hex: "626fe77c14a1ede7c7e3106a24115781f151fee2842ae8791d3ad9c305e7640b",
        macros: &["visible_text"],
    },
    KnownTemplate {
        body_len: 11755,
        blake3_hex: "640c3a98e5fa20e95c9c50b387d7c4a7bdbf1d6d13a2f44c035b39547556ce0c",
        macros: &["visible_text", "build_system_message"],
    },
    KnownTemplate {
        body_len: 11632,
        blake3_hex: "6fe01efcf1904d345c3e18abf6f10743d3a2946cd12eeb83e7c7bc477e62668b",
        macros: &["visible_text"],
    },
    KnownTemplate {
        body_len: 3867,
        blake3_hex: "7c3a29e9d68893e2318c8b534184311799d4c75d0b26ed5474f86cb7581ac981",
        macros: &["render_assistant_message"],
    },
];

struct InlineDef<'a> {
    def_start: usize,
    param: &'a str,
    body: String,
}

pub(super) fn lookup(src: &str) -> Option<&'static KnownTemplate> {
    let body = src.strip_suffix('\n').unwrap_or(src);
    if !KNOWN.iter().any(|entry| entry.body_len == body.len()) {
        return None;
    }
    let hex = blake3::hash(body.as_bytes()).to_hex();
    KNOWN.iter().find(|entry| entry.blake3_hex == hex.as_str())
}

/// Applies table-named macro inlining after `emit_split` and slice `lower` only when `orig`
/// matches [`KNOWN`]. Preserves the `emit_split` filter registration flag untouched.
#[inline(never)]
pub(super) fn apply(orig: &str, prior: Option<(String, bool)>) -> Option<(String, bool)> {
    let Some(entry) = lookup(orig) else {
        return prior;
    };
    prior.map(|(source, reg)| (rewrite(&source, entry.macros).unwrap_or(source), reg))
}

pub(super) fn rewrite(src: &str, target_macros: &[&str]) -> Option<String> {
    // Decline `\r` and explicit `+` whitespace markers so `lstrip_blocks` and `+%}` stay exact.
    if src.contains('\r') || ["+%}", "{%+", "+}}", "{{+"].iter().any(|p| src.contains(p)) {
        return None;
    }
    let parsed = parse(src, "chat", SyntaxConfig, render_whitespace()).ok()?;
    let Stmt::Template(root) = &parsed else {
        return None;
    };
    let mut raw_defs = FxHashMap::default();
    let mut emits = Vec::new();
    if !collect_stmts(
        &root.children,
        true,
        false,
        target_macros,
        &mut raw_defs,
        &mut emits,
    ) {
        return None;
    }
    // Fail closed if a KNOWN entry names a macro absent from the template.
    if raw_defs.len() != target_macros.len() {
        return None;
    }
    let mut defs = FxHashMap::default();
    for (name, (mc, param)) in raw_defs {
        defs.insert(name, extract_def(src, mc, param)?);
    }
    splice_edits(src, &emits, &defs)
}

fn collect_stmts<'a>(
    stmts: &'a [Stmt<'a>],
    at_root: bool,
    in_macro: bool,
    target_macros: &[&str],
    defs: &mut FxHashMap<&'a str, (&'a Spanned<Macro<'a>>, &'a str)>,
    emits: &mut Vec<&'a Spanned<EmitExpr<'a>>>,
) -> bool {
    for st in stmts {
        match st {
            Stmt::EmitExpr(e) => {
                if !in_macro {
                    emits.push(e);
                }
            }
            Stmt::IfCond(ic) => {
                if !collect_stmts(&ic.true_body, false, in_macro, target_macros, defs, emits)
                    || !collect_stmts(&ic.false_body, false, in_macro, target_macros, defs, emits)
                {
                    return false;
                }
            }
            Stmt::ForLoop(f) => {
                if !f.else_body.is_empty()
                    || binds_target(&f.target, target_macros)
                    || !collect_stmts(&f.body, false, in_macro, target_macros, defs, emits)
                {
                    return false;
                }
            }
            Stmt::Set(s) => {
                if binds_target(&s.target, target_macros) {
                    return false;
                }
            }
            Stmt::Macro(mc) => {
                if target_macros.contains(&mc.name) {
                    // Fail closed on a non-root, duplicate, defaulted, or non-unary macro.
                    if !at_root || defs.contains_key(mc.name) || !mc.defaults.is_empty() {
                        return false;
                    }
                    let [Expr::Var(v)] = mc.args.as_slice() else {
                        return false;
                    };
                    if FORBID.contains(&v.id) {
                        return false;
                    }
                    defs.insert(mc.name, (mc, v.id));
                }
                if !collect_stmts(&mc.body, false, true, target_macros, defs, emits) {
                    return false;
                }
            }
            Stmt::EmitRaw(_) | Stmt::Break(_) => {}
            _ => return false,
        }
    }
    true
}

/// True when a `set`/`for` target may rebind a name in `target_macros`. Nested or dotted
/// destructuring counts too: the supported forms stop at one-level lists of plain names.
fn binds_target(expr: &Expr<'_>, target_macros: &[&str]) -> bool {
    match expr {
        Expr::Var(v) => target_macros.contains(&v.id),
        Expr::List(list) => list.items.iter().any(|item| match item {
            Expr::Var(v) => target_macros.contains(&v.id),
            _ => true,
        }),
        Expr::GetAttr(_) => false,
        _ => true,
    }
}

fn extract_def<'a>(
    src: &'a str,
    mc: &'a Spanned<Macro<'a>>,
    param: &'a str,
) -> Option<InlineDef<'a>> {
    let sp = mc.span();
    let def_start = sp.start_offset as usize;
    let def_end = sp.end_offset as usize;
    let slice = src.get(def_start..def_end)?;
    let (head, rest) = slice.split_at(slice.find("%}")? + 2);
    let foot = rest.rfind("{%")?;
    if !head.ends_with("-%}") || !rest[foot..].starts_with("{%-") {
        return None;
    }
    let body = collapse(&rest[..foot])?;
    Some(InlineDef {
        def_start,
        param,
        body,
    })
}

fn splice_edits(
    src: &str,
    emits: &[&Spanned<EmitExpr<'_>>],
    defs: &FxHashMap<&str, InlineDef<'_>>,
) -> Option<String> {
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0;
    let mut replaced = 0;
    for (start, end, rep) in emits.iter().filter_map(|e| inline(src, e, defs)) {
        if start >= cursor && end <= src.len() {
            out += &src[cursor..start];
            out += &rep;
            cursor = end;
            replaced += 1;
        }
    }
    out += &src[cursor..];
    if replaced == 0 {
        return None;
    }
    Some(out)
}

fn collapse(raw: &str) -> Option<String> {
    use Token as T;
    if raw.contains('\t') {
        return None;
    }
    let edge_ws = [' ', '\n'];
    let trimmed = raw.trim_start_matches(edge_ws).trim_end_matches(edge_ws);
    let mut lines = trimmed.split('\n');
    let mut out = String::from(lines.next()?);
    for ln in lines {
        if out.ends_with(' ') {
            return None;
        }
        let next = ln.trim_start_matches(' ');
        let prev_strip = out.ends_with("-%}");
        let next_strip = ["{%-", "{{-", "{#-"].iter().any(|k| next.starts_with(k));
        if !(prev_strip || next_strip) {
            return None;
        }
        out += next;
    }
    let w1 = format!("{{% macro _() -%}}{raw}{{%- endmacro %}}");
    let w2 = format!("{{% macro _() -%}}{out}{{%- endmacro %}}");
    let mut t1 = tokenize(&w1, false, SyntaxConfig, render_whitespace());
    let mut t2 = tokenize(&w2, false, SyntaxConfig, render_whitespace());
    loop {
        match (t1.next(), t2.next()) {
            (None, None) => return Some(out),
            (Some(Ok((a, _))), Some(Ok((b, _)))) => {
                let eq = match (&a, &b) {
                    (T::Int128(_), _) | (T::Float(_), _) => return None,
                    (T::TemplateData(x), T::TemplateData(y)) => x == y,
                    (T::Ident(x), T::Ident(y)) | (T::Str(x), T::Str(y)) => x == y,
                    (T::String(x), T::String(y)) => x == y,
                    (T::Int(x), T::Int(y)) => x == y,
                    _ => discriminant(&a) == discriminant(&b),
                };
                if !eq {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

fn inline<'a>(
    src: &'a str,
    emit: &'a Spanned<EmitExpr<'a>>,
    defs: &FxHashMap<&'a str, InlineDef<'a>>,
) -> Option<(usize, usize, String)> {
    let Expr::Call(c) = &emit.expr else {
        return None;
    };
    let (Expr::Var(v), [CallArg::Pos(ae)]) = (&c.expr, c.args.as_slice()) else {
        return None;
    };
    let def = defs.get(v.id)?;
    let arg = attr_path(ae)?;
    if FORBID.contains(&arg.split('.').next().unwrap_or("")) {
        return None;
    }
    let sp = emit.span();
    let pos = sp.start_offset as usize;
    let expr_end = sp.end_offset as usize;
    let tag = src.get(pos..expr_end + src.get(expr_end..)?.find("}}")? + 2)?;
    let strip_call_open = tag.starts_with("{{-");
    let strip_call_close = tag.ends_with("-}}");
    if !strip_call_open && strip_call_close {
        return None;
    }
    let pre = &src[src[..pos].rfind('\n').map_or(0, |p| p + 1)..pos];
    let indent_ok = strip_call_open || !pre.chars().all(char::is_whitespace);
    if pos < def.def_start || tag.contains('\n') || !indent_ok {
        return None;
    }
    let call_open = if strip_call_open { "-" } else { "" };
    let call_close = if strip_call_close { "-" } else { "+" };
    let rep = format!(
        "{{%{call_open} with {} = ({arg}) -%}}{}{{%- endwith {call_close}%}}",
        def.param, def.body
    );
    Some((pos, pos + tag.len(), rep))
}
