//! AST-verified, fail-closed load-time materialization of loop-indexed slices
//! of `messages`.
//!
//! Binding rule: once `set v = messages[a:b]` is bound, `v` keeps it for the
//! render — one top-level slice binding per name; every other binding is a
//! top-level `set v = messages` before it or in the false arm of an `if` whose
//! true arm holds it; all reads are whitelisted; `v` is loop-indexed after its
//! slice binding or in a macro body (pre-binding macro calls still count).

use std::collections::{HashMap, HashSet};

use minijinja::{
    machinery::{
        ast::{
            Call, CallArg, Compare, CompareOp, EmitExpr, Expr, Filter, ForLoop, GetItem, IfCond,
            IfExpr, List, Macro, Map, Set, SetBlock, Slice, Stmt, Template, Test,
        },
        parse, WhitespaceConfig,
    },
    syntax::SyntaxConfig,
};

use super::{calls_namespace, guard_break};

/// Whole-template binding and usage facts for slice materialization and guard-loop
/// breaking. Any unsupported construct sets `abort` so the template stays untouched.
/// Intentional limits: a name rebound after a reading loop, or a default slice
/// reset in a later `if`/`else` arm, is disqualified and left alone.
#[derive(Default)]
pub(super) struct TemplateFacts<'a> {
    abort: bool,
    pub(super) messages_rebound: bool,
    slice_index: HashMap<&'a str, usize>,
    /// Single `(lo, hi)` candidate range of the active enclosing `if`'s true
    /// arm; nested `if`s with an intervening slice do not stack outer ranges.
    false_arm_slices: (usize, usize),
    disqualified_slice_vars: HashSet<&'a str>,
    loop_indexed_vars: HashSet<&'a str>,
    slice_candidates: Vec<(&'a str, usize, usize)>,
    pub(super) guard: guard_break::GuardFacts<'a>,
}

impl<'a> TemplateFacts<'a> {
    fn visit_getattr_base(&mut self, mut base: &'a Expr<'a>, ctx: (bool, bool)) {
        while let Expr::GetAttr(g) = base {
            self.guard.on_getattr(&g.expr, g.name);
            base = &g.expr;
        }
        if let Expr::Var(v) = base {
            if v.id == "debug" {
                self.abort = true;
            } else {
                self.disqualified_slice_vars.insert(v.id);
            }
        } else {
            self.visit_expr(base, ctx, false);
        }
    }

    fn record_binding(&mut self, name: &'a str, allow_slice: bool, is_ns: bool) {
        if name == "debug" {
            self.abort = true;
        }
        if name == "messages" {
            self.messages_rebound = true;
        }
        if !allow_slice {
            self.disqualified_slice_vars.insert(name);
        }
        self.guard.on_binding(name, is_ns);
    }

    fn record_set(&mut self, v: &'a str, expr: &'a Expr<'a>, top_level: bool) {
        let is_slice = matches!(expr, Expr::Slice(s) if is_const_nonneg_messages_slice(s));
        let is_src = is_slice || matches!(expr, Expr::Var(r) if r.id == "messages");
        let (lo, hi) = self.false_arm_slices;
        let prior = self.slice_index.get(v);
        let ok = top_level && is_src && prior.is_none_or(|&i| !is_slice && (lo..hi).contains(&i));
        self.record_binding(v, ok, calls_namespace(expr));
        if let (true, Expr::Slice(s)) = (ok, expr) {
            self.slice_index.insert(v, self.slice_candidates.len());
            let sp = s.span();
            self.slice_candidates
                .push((v, sp.start_offset as usize, sp.end_offset as usize));
        }
    }

    fn bind_target(&mut self, expr: &'a Expr<'a>, ctx: (bool, bool)) {
        match expr {
            Expr::Var(n) => self.record_binding(n.id, false, false),
            Expr::List(n) => n.items.iter().for_each(|i| self.bind_target(i, ctx)),
            Expr::GetAttr(n) => {
                self.guard.on_bind_getattr(&n.expr, n.name);
                self.visit_getattr_base(&n.expr, ctx);
            }
            _ => self.abort = true,
        }
    }

    fn visit_stmts(&mut self, stmts: &'a [Stmt<'a>], top_level: bool, ctx: (bool, bool)) {
        for stmt in stmts {
            if self.abort {
                return;
            }
            match stmt {
                Stmt::Template(n) => {
                    let Template { children } = &**n;
                    self.visit_stmts(children, top_level, ctx);
                }
                Stmt::EmitExpr(n) => {
                    let EmitExpr { expr } = &**n;
                    self.visit_expr(expr, ctx, false);
                }
                Stmt::EmitRaw(_) | Stmt::Continue(_) | Stmt::Break(_) => {}
                Stmt::Set(n) => {
                    let Set { target, expr } = &**n;
                    self.visit_expr(expr, ctx, false);
                    if let Expr::Var(v) = target {
                        self.record_set(v.id, expr, top_level);
                    } else {
                        self.bind_target(target, ctx);
                    }
                }
                Stmt::SetBlock(n) => {
                    let SetBlock {
                        target,
                        filter,
                        body,
                    } = &**n;
                    self.bind_target(target, ctx);
                    if let Some(filter) = filter {
                        self.visit_expr(filter, ctx, false);
                    }
                    self.visit_stmts(body, false, ctx);
                }
                Stmt::ForLoop(n) => {
                    let ForLoop {
                        target,
                        iter,
                        filter_expr,
                        recursive,
                        body,
                        else_body,
                    } = &**n;
                    if *recursive {
                        self.abort = true;
                        return;
                    }
                    self.visit_expr(iter, ctx, true);
                    if let Some(filter) = filter_expr {
                        self.visit_expr(filter, (true, ctx.1), false);
                    }
                    self.guard.on_loop(None);
                    self.bind_target(target, ctx);
                    self.visit_stmts(body, false, (true, ctx.1));
                    self.guard.on_loop(Some(n));
                    self.visit_stmts(else_body, false, ctx);
                }
                Stmt::IfCond(n) => {
                    let IfCond {
                        expr,
                        true_body,
                        false_body,
                    } = &**n;
                    self.visit_expr(expr, ctx, false);
                    let start = self.slice_candidates.len();
                    self.visit_stmts(true_body, top_level, ctx);
                    let end = self.slice_candidates.len();
                    let saved = self.false_arm_slices;
                    if top_level && start < end {
                        self.false_arm_slices =
                            (if start == saved.1 { saved.0 } else { start }, end);
                    }
                    self.visit_stmts(false_body, top_level, ctx);
                    self.false_arm_slices = saved;
                }
                Stmt::Macro(n) => {
                    self.guard.on_macro();
                    let Macro {
                        name,
                        args,
                        defaults,
                        body,
                    } = &**n;
                    self.record_binding(name, false, false);
                    args.iter()
                        .for_each(|a| self.bind_target(a, (false, false)));
                    defaults
                        .iter()
                        .for_each(|d| self.visit_expr(d, (false, false), false));
                    self.visit_stmts(body, false, (false, true));
                }
                // Fail closed on every other statement kind (no wildcard: any new AST
                // variant added by a dependency bump fails to compile).
                Stmt::WithBlock(_)
                | Stmt::AutoEscape(_)
                | Stmt::FilterBlock(_)
                | Stmt::CallBlock(_)
                | Stmt::Do(_)
                | Stmt::Block(_)
                | Stmt::Extends(_)
                | Stmt::Include(_)
                | Stmt::Import(_)
                | Stmt::FromImport(_) => {
                    self.abort = true;
                    return;
                }
            }
        }
    }

    fn visit_call_args(&mut self, args: &'a [CallArg<'a>], ctx: (bool, bool)) {
        for arg in args {
            match arg {
                CallArg::Pos(expr)
                | CallArg::PosSplat(expr)
                | CallArg::Kwarg(_, expr)
                | CallArg::KwargSplat(expr) => self.visit_expr(expr, ctx, false),
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr<'a>, ctx: (bool, bool), allowed_slice_use: bool) {
        match expr {
            Expr::Var(var) => {
                // `debug()` dumps all frame locals without naming them (`<iterator>` vs `[...]`).
                if var.id == "debug" {
                    self.abort = true;
                    return;
                }
                self.guard.on_var_read(var.id);
                if !allowed_slice_use {
                    self.disqualified_slice_vars.insert(var.id);
                }
            }
            Expr::Const(_) => {}
            Expr::GetAttr(g) => {
                self.guard.on_getattr(&g.expr, g.name);
                self.visit_getattr_base(&g.expr, ctx);
            }
            Expr::GetItem(n) => {
                let GetItem {
                    expr,
                    subscript_expr,
                } = &**n;
                if ctx.0 && !matches!(subscript_expr, Expr::Const(_)) {
                    if let Expr::Var(var) = expr {
                        // Direct reads check `slice_index` without excluding a sibling
                        // `false` arm; a true-arm-only slice indexed only in `else` still
                        // materializes with identical output.
                        if ctx.1 || self.slice_index.contains_key(var.id) {
                            self.loop_indexed_vars.insert(var.id);
                        }
                    }
                }
                self.visit_expr(expr, ctx, true);
                self.visit_expr(subscript_expr, ctx, false);
            }
            Expr::Filter(n) => {
                let Filter { name, expr, args } = &**n;
                let is_length = *name == "length" && args.is_empty();
                if let Some(target) = expr {
                    self.visit_expr(target, ctx, is_length);
                }
                self.visit_call_args(args, ctx);
            }
            Expr::Slice(n) => {
                let Slice {
                    expr,
                    start,
                    stop,
                    step,
                } = &**n;
                self.visit_expr(expr, ctx, false);
                for bound in [start, stop, step].into_iter().flatten() {
                    self.visit_expr(bound, ctx, false);
                }
            }
            Expr::UnaryOp(u) => self.visit_expr(&u.expr, ctx, false),
            Expr::BinOp(n) => {
                let mut cur = n;
                loop {
                    self.visit_expr(&cur.right, ctx, false);
                    match &cur.left {
                        Expr::BinOp(l) => cur = l,
                        other => break self.visit_expr(other, ctx, false),
                    }
                }
            }
            Expr::Compare(n) => {
                let Compare { expr, ops } = &**n;
                self.visit_expr(expr, ctx, false);
                for CompareOp { op: _, expr } in ops {
                    self.visit_expr(expr, ctx, false);
                }
            }
            Expr::IfExpr(n) => {
                let IfExpr {
                    test_expr,
                    true_expr,
                    false_expr,
                } = &**n;
                self.visit_expr(test_expr, ctx, false);
                self.visit_expr(true_expr, ctx, false);
                if let Some(false_expr) = false_expr {
                    self.visit_expr(false_expr, ctx, false);
                }
            }
            Expr::Test(n) => {
                let Test {
                    name: _,
                    expr,
                    args,
                } = &**n;
                self.visit_expr(expr, ctx, false);
                self.visit_call_args(args, ctx);
            }
            Expr::Call(n) => {
                let Call { expr, args } = &**n;
                self.guard.on_call(expr);
                self.visit_expr(expr, ctx, false);
                self.visit_call_args(args, ctx);
            }
            Expr::List(n) => {
                let List { items } = &**n;
                items.iter().for_each(|e| self.visit_expr(e, ctx, false));
            }
            Expr::Map(n) => {
                let Map { keys, values } = &**n;
                keys.iter()
                    .chain(values)
                    .for_each(|e| self.visit_expr(e, ctx, false));
            }
        }
    }
}

fn is_nonneg_int_const(expr: &Expr<'_>) -> bool {
    matches!(
        expr,
        Expr::Const(constant)
            if constant.value.is_integer()
                && i64::try_from(constant.value.clone()).is_ok_and(|n| n >= 0)
    )
}

fn is_const_nonneg_messages_slice(slice: &Slice<'_>) -> bool {
    matches!(&slice.expr, Expr::Var(var) if var.id == "messages")
        && slice.step.is_none()
        && slice.start.as_ref().is_none_or(is_nonneg_int_const)
        && slice.stop.as_ref().is_none_or(is_nonneg_int_const)
}

/// Fast byte prefilter: any eligible `messages[const:const]` slice contains
/// `messages` followed by optional ASCII whitespace / `)`, `[`, and `:` before `]`.
fn may_slice_messages(template: &str) -> bool {
    let bytes = template.as_bytes();
    let mut offset = 0;
    while let Some(rel) = memchr::memmem::find(&bytes[offset..], b"messages") {
        let after = offset + rel + 8;
        let ws = bytes[after..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace() || **b == b')')
            .count();
        #[cfg(test)]
        tests::count_scan(ws + 1);
        if bytes.get(after + ws) == Some(&b'[') {
            let inside = &bytes[after + ws + 1..];
            let found = memchr::memchr2(b':', b']', inside);
            #[cfg(test)]
            tests::count_scan(found.map_or(inside.len(), |at| at + 1));
            let Some(at) = found else {
                return false;
            };
            if inside[at] == b':' {
                return true;
            }
            // Every `messages` before this `]` stops at it too: resume there.
            offset = after + ws + 1 + at;
            continue;
        }
        offset = after + ws;
    }
    false
}

fn apply_splices(template: &str, mut splices: Vec<(usize, usize, String)>) -> Option<String> {
    if splices.is_empty() {
        return None;
    }
    splices.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let mut rewritten = template.to_owned();
    let mut last_start = usize::MAX;
    let mut last_empty = false;
    for (start, end, replacement) in splices {
        let is_empty = start == end;
        if !(start <= end
            && end <= last_start
            && !(is_empty && last_empty && end == last_start)
            && end <= rewritten.len()
            && rewritten.is_char_boundary(start)
            && rewritten.is_char_boundary(end))
        {
            return None;
        }
        rewritten.replace_range(start..end, &replacement);
        last_start = start;
        last_empty = is_empty;
    }
    Some(rewritten)
}

fn slice_lowering_enabled() -> bool {
    #[cfg(test)]
    return !tests::is_disabled();
    #[cfg(not(test))]
    true
}

fn may_lower_with_slice(template: &str, has_slice: bool) -> bool {
    (slice_lowering_enabled() && has_slice) || guard_break::may_have_guard_loop(template, has_slice)
}

fn lower_from_ast_with_slice(template: &str, ast: &Stmt<'_>, has_slice: bool) -> Option<String> {
    if !may_lower_with_slice(template, has_slice) {
        return None;
    }
    let Stmt::Template(root) = ast else {
        return None;
    };
    #[cfg(test)]
    tests::count_ast_walk();
    let mut facts = TemplateFacts::default();
    facts.visit_stmts(&root.children, true, (false, false));
    if facts.abort {
        return None;
    }
    let mut splices = Vec::new();
    if slice_lowering_enabled() && !facts.messages_rebound {
        for &(target, start, end) in &facts.slice_candidates {
            if !facts.disqualified_slice_vars.contains(target)
                && facts.loop_indexed_vars.contains(target)
            {
                let slice = template.get(start..end)?;
                splices.push((start, end, format!("({slice} | list)")));
            }
        }
    }
    guard_break::collect_guard_break_splices(template, &facts, has_slice, &mut splices)?;
    apply_splices(template, splices)
}

/// Applies AST-verified load-time lowering passes from an already-parsed AST.
pub(super) fn lower_from_ast(template: &str, ast: &Stmt<'_>) -> Option<String> {
    lower_from_ast_with_slice(template, ast, may_slice_messages(template))
}

/// Parses `template` when a prefilter matches and applies verified lowering passes.
pub(super) fn lower_template(template: &str) -> Option<String> {
    let has_slice = may_slice_messages(template);
    if !may_lower_with_slice(template, has_slice) {
        return None;
    }
    #[cfg(test)]
    tests::count_parse();
    let ast = parse(template, "chat", SyntaxConfig, WhitespaceConfig::default()).ok()?;
    lower_from_ast_with_slice(template, &ast, has_slice)
}

#[cfg(test)]
pub(super) use tests::{take_ast_walks, with_flag_true, with_slice_lowering_disabled};

#[cfg(test)]
pub(super) fn materialize_indexed_slices(template: &str) -> Option<String> {
    guard_break::test_hooks::with_guard_break_disabled(|| lower_template(template))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    std::thread_local! {
        static DISABLE_FOR_TEST: Cell<bool> = const { Cell::new(false) };
        pub(super) static PREFILTER_SCANNED: Cell<usize> = const { Cell::new(0) };
        pub(super) static AST_WALKS: Cell<usize> = const { Cell::new(0) };
        pub(super) static PARSE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn is_disabled() -> bool {
        DISABLE_FOR_TEST.with(Cell::get)
    }

    pub(crate) fn with_flag_true<T>(
        flag: &'static std::thread::LocalKey<Cell<bool>>,
        f: impl FnOnce() -> T,
    ) -> T {
        struct Reset(&'static std::thread::LocalKey<Cell<bool>>, bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                self.0.with(|cell| cell.set(self.1));
            }
        }
        let _guard = Reset(flag, flag.with(|cell| cell.replace(true)));
        f()
    }

    pub fn with_slice_lowering_disabled<T>(f: impl FnOnce() -> T) -> T {
        with_flag_true(&DISABLE_FOR_TEST, f)
    }

    pub(super) fn count_scan(n: usize) {
        PREFILTER_SCANNED.with(|c| c.set(c.get() + n));
    }

    pub(super) fn count_ast_walk() {
        AST_WALKS.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn take_ast_walks() -> usize {
        AST_WALKS.with(|c| c.replace(0))
    }

    pub(super) fn count_parse() {
        PARSE_CALLS.with(|c| c.set(c.get() + 1));
    }

    #[test]
    fn splice_bounds_and_overlaps_abort_whole_rewrite() {
        let base = "{%- set a = messages[1:] -%}{%- set b = messages[2:] -%}";
        let p1 = base.find("messages[1:]").unwrap();
        let e1 = p1 + "messages[1:]".len();
        let p2 = base.find("messages[2:]").unwrap();
        let e2 = p2 + "messages[2:]".len();

        // Sanity: two disjoint valid splices apply cleanly.
        let ok = apply_splices(
            base,
            vec![
                (p1, e1, "(messages[1:] | list)".to_owned()),
                (p2, e2, "(messages[2:] | list)".to_owned()),
            ],
        )
        .expect("valid disjoint splices");
        assert!(ok.contains("(messages[1:] | list)") && ok.contains("(messages[2:] | list)"));

        // Overlap with a valid splice must abort the whole rewrite.
        assert!(apply_splices(
            base,
            vec![
                (p1, e1, "(messages[1:] | list)".to_owned()),
                (p1 + 2, e1 + 2, "(overlap | list)".to_owned()),
            ],
        )
        .is_none());

        // Out-of-bounds splice paired with a valid splice must abort.
        assert!(apply_splices(
            base,
            vec![
                (p1, e1, "(messages[1:] | list)".to_owned()),
                (base.len(), base.len() + 4, "(oob | list)".to_owned()),
            ],
        )
        .is_none());

        // Mid-UTF-8 boundary paired with a valid splice must abort.
        let utf8 = "é{%- set a = messages[1:] -%}";
        let u1 = utf8.find("messages[1:]").unwrap();
        let ue1 = u1 + "messages[1:]".len();
        assert!(apply_splices(
            utf8,
            vec![
                (u1, ue1, "(messages[1:] | list)".to_owned()),
                (0, 1, "x".to_owned()),
            ],
        )
        .is_none());

        // A candidate span past the end of the template aborts the whole rewrite; the slices
        // sit in sibling arms under distinct names so single-slice liveness keeps both as candidates.
        let full = "{%- if true -%}{%- set a = messages[1:] -%}{%- else -%}{%- set b = messages[2:] -%}{%- endif -%}{%- for i in range(a | length) -%}{{ a[i] }}{%- endfor -%}{%- for i in range(b | length) -%}{{ b[i] }}{%- endfor -%}";
        let ast = parse(full, "chat", SyntaxConfig, WhitespaceConfig::default()).unwrap();
        let rewritten =
            lower_from_ast(full, &ast).expect("uncut template must rewrite both candidates");
        assert!(
            rewritten.contains("(messages[1:] | list)")
                && rewritten.contains("(messages[2:] | list)")
        );
        let cut = full.find("messages[2:]").unwrap() + 4;
        assert!(lower_from_ast(&full[..cut], &ast).is_none());

        let adj_after = apply_splices(
            base,
            vec![
                (p1, e1, "(messages[1:] | list)".to_owned()),
                (e1, e1, "{% break %}".to_owned()),
            ],
        )
        .expect("adjacent zero-width after non-empty");
        assert!(adj_after.contains("(messages[1:] | list){% break %}"));

        let adj_before = apply_splices(
            base,
            vec![
                (p1, p1, "{% break %}".to_owned()),
                (p1, e1, "(messages[1:] | list)".to_owned()),
            ],
        )
        .expect("adjacent zero-width before non-empty");
        assert!(adj_before.contains("{% break %}(messages[1:] | list)"));

        assert!(apply_splices(
            base,
            vec![
                (p1, e1, "(messages[1:] | list)".to_owned()),
                (p1 + 3, p1 + 3, "{% break %}".to_owned()),
            ],
        )
        .is_none());
        assert!(apply_splices(
            base,
            vec![
                (e1, e1, "{% break %}".to_owned()),
                (e1, e1, "{% break %}".to_owned()),
            ],
        )
        .is_none());
    }

    fn may_slice_messages_ref(template: &str) -> bool {
        let bytes = template.as_bytes();
        let needle = b"messages";
        let mut offset = 0;
        while let Some(rel) = memchr::memmem::find(&bytes[offset..], needle) {
            let after = offset + rel + needle.len();
            let rest = &bytes[after..];
            let trimmed = rest
                .iter()
                .position(|byte| !(byte.is_ascii_whitespace() || *byte == b')'))
                .map_or(&[][..], |index| &rest[index..]);
            if let Some(inside) = trimmed.strip_prefix(b"[") {
                for &byte in inside {
                    if byte == b':' {
                        return true;
                    }
                    if byte == b']' {
                        break;
                    }
                }
            }
            offset = after;
        }
        false
    }

    #[test]
    fn may_slice_messages_linear_matches_reference_on_200k_and_fixtures() {
        for case in [
            "",
            "messages[:]",
            "messages[messages[]:]",
            "messages[a]messages[:]",
            "messages[a]:messages[:]",
            "messages[messages[a]:]",
            "messages[a]messages[b]:",
            "messages  \n\t [1:]",
            "messages  \n\t [1]",
            "(messages)[1:]",
            "((messages) ) [1:]",
            "(messages)(1)",
            "(messages) [0]",
            "messages([1:])",
            "messages ( [0] : x )",
            "messages[messages[messages[]:]:]",
        ] {
            assert_eq!(
                may_slice_messages(case),
                may_slice_messages_ref(case),
                "named case: {case:?}"
            );
        }

        let alphabet = ["messages", "[", "]", ":", "(", ")", " ", "\n", "a"];
        let mut buf = String::with_capacity(256);
        for seed in 0..200_000u64 {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA24B_AED4_963E_E407;
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as usize
            };
            let target_len = next() % 201;
            buf.clear();
            while buf.len() < target_len {
                let tok = alphabet[next() % alphabet.len()];
                if buf.len() + tok.len() <= 200 {
                    buf.push_str(tok);
                } else {
                    buf.push('a');
                }
            }
            assert_eq!(
                may_slice_messages(&buf),
                may_slice_messages_ref(&buf),
                "seed={seed}: {buf:?}"
            );
        }

        let fixtures_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut fixture_count = 0usize;
        if let Ok(entries) = std::fs::read_dir(&fixtures_dir) {
            for entry in entries.flatten() {
                let jinja = entry.path().join("chat_template.jinja");
                if let Ok(src) = std::fs::read_to_string(&jinja) {
                    assert_eq!(
                        may_slice_messages(&src),
                        may_slice_messages_ref(&src),
                        "fixture {}",
                        jinja.display()
                    );
                    fixture_count += 1;
                }
            }
        }
        assert!(fixture_count > 0, "expected checked-in fixture templates");
    }

    #[test]
    fn may_slice_messages_work_is_linear_on_hostile_and_real_shapes() {
        let rep_open = "messages[".repeat(8_192);
        let rep_comment = format!("{{# {rep_open} #}}");
        let rep_then_slice = format!("{rep_open}]messages[:]");
        let mut rep_far_close = rep_open.clone();
        rep_far_close.push(']');
        let rep_spaces = "messages   [".repeat(1_000);
        let mut rep_spaces_close = rep_spaces.clone();
        rep_spaces_close.push(']');
        let rep_parens = "messages))) [".repeat(1_000);
        let minimax = include_str!("../../tests/fixtures/minimax_m2/chat_template.jinja");

        for (label, tmpl, expect) in [
            ("repeated_open_8192", rep_open.as_str(), false),
            ("repeated_comment_8192", rep_comment.as_str(), false),
            ("repeated_then_slice_8192", rep_then_slice.as_str(), true),
            ("repeated_far_close_8192", rep_far_close.as_str(), false),
            ("repeated_spaces", rep_spaces.as_str(), false),
            (
                "repeated_spaces_far_close",
                rep_spaces_close.as_str(),
                false,
            ),
            ("repeated_parens", rep_parens.as_str(), false),
            ("minimax_m2_fixture", minimax, true),
        ] {
            PREFILTER_SCANNED.with(|n| n.set(0));
            let got = may_slice_messages(tmpl);
            let scanned = PREFILTER_SCANNED.with(Cell::get);
            assert_eq!(got, expect, "{label}: boolean mismatch");
            assert!(
                scanned <= 2 * tmpl.len(),
                "{label}: scanned {scanned} bytes for {} byte input (quadratic)",
                tmpl.len()
            );
        }
    }

    #[test]
    fn messages_index_without_slice_skips_ast_walk_and_parse() {
        // Contains `messages[0]` and `:` elsewhere, but no slice — must skip both AST walk and parse.
        let tmpl = "{%- if messages[0]['role'] == 'system' -%}{{ {'k': 1} }}{%- endif -%}";
        let ast = parse(tmpl, "chat", SyntaxConfig, WhitespaceConfig::default()).unwrap();

        AST_WALKS.with(|c| c.set(0));
        assert!(lower_from_ast(tmpl, &ast).is_none());
        assert_eq!(
            AST_WALKS.with(Cell::get),
            0,
            "lower_from_ast must not walk AST when no messages slice or guard loop exists"
        );

        PARSE_CALLS.with(|c| c.set(0));
        AST_WALKS.with(|c| c.set(0));
        assert!(materialize_indexed_slices(tmpl).is_none());
        assert_eq!(
            PARSE_CALLS.with(Cell::get),
            0,
            "materialize_indexed_slices must not parse when no messages slice exists"
        );
        assert_eq!(AST_WALKS.with(Cell::get), 0);

        // Parenthesized non-slice look-alikes must also skip both AST walk and parse.
        for non_slice in [
            "{%- set x = (messages)(1) -%}{{ {'k': 1} }}",
            "{%- set x = (messages) [0] -%}{{ {'k': 1} }}",
            "{%- set x = messages([1:]) -%}",
            "{%- set x = messages ( [0] : x ) -%}",
        ] {
            PARSE_CALLS.with(|c| c.set(0));
            AST_WALKS.with(|c| c.set(0));
            assert!(materialize_indexed_slices(non_slice).is_none());
            assert_eq!(PARSE_CALLS.with(Cell::get), 0);
            assert_eq!(AST_WALKS.with(Cell::get), 0);
        }

        // Positive control: a slice look-alike that DOES reach the AST check walks once and refuses.
        let look_alike = "{%- set v = messages[1::2] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}";
        let la_ast = parse(
            look_alike,
            "chat",
            SyntaxConfig,
            WhitespaceConfig::default(),
        )
        .unwrap();
        AST_WALKS.with(|c| c.set(0));
        assert!(lower_from_ast(look_alike, &la_ast).is_none());
        assert_eq!(AST_WALKS.with(Cell::get), 1);
    }

    #[test]
    fn deep_binop_left_spine_walks_iteratively_and_finds_left_leaf() {
        let mut chain = String::with_capacity(12_000);
        chain.push_str("{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{{ a");
        for _ in 0..2_000 {
            chain.push_str(" ~ a");
        }
        chain.push_str(" }}");
        let lowered = materialize_indexed_slices(&chain);
        assert!(
            lowered
                .as_deref()
                .is_some_and(|s| s.contains("(messages[1:] | list)")),
            "2000-term concat chain must lower cleanly"
        );

        let mut dbg_chain = String::with_capacity(12_000);
        dbg_chain.push_str("{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{{ debug");
        for _ in 0..2_000 {
            dbg_chain.push_str(" ~ a");
        }
        dbg_chain.push_str(" }}");
        assert!(
            materialize_indexed_slices(&dbg_chain).is_none(),
            "deep left-leaf debug must abort lowering"
        );
    }

    #[test]
    fn load_once_walks_ast_once_and_repeated_renders_add_no_walks_or_parses() {
        use serde_json::json;

        use crate::chat_template::{ChatTemplateParams, ChatTemplateState};

        let msgs = [
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "u1"}),
            json!({"role": "assistant", "content": "a1"}),
        ];

        // Slice-only template: ChatTemplateState::new walks the already-parsed AST once (0 extra
        // parses) and repeated apply() calls add 0 walks, 0 parses, and 0 prefilter scans.
        let slice_only = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
        AST_WALKS.with(|c| c.set(0));
        PARSE_CALLS.with(|c| c.set(0));
        PREFILTER_SCANNED.with(|c| c.set(0));
        let state = ChatTemplateState::new(Some(slice_only.to_owned())).unwrap();
        let compiled_slice = state
            .env
            .as_ref()
            .unwrap()
            .get_template("chat")
            .unwrap()
            .source()
            .to_owned();
        assert!(
            compiled_slice.contains("(messages[1:] | list)"),
            "slice-only load-once state must compile lowered source, not fall back: {compiled_slice}"
        );
        assert_ne!(
            compiled_slice, slice_only,
            "slice-only load-once state must differ from original template"
        );
        assert_eq!(
            AST_WALKS.with(Cell::get),
            1,
            "ChatTemplateState::new must walk AST exactly once for slice-only template"
        );
        assert_eq!(
            PARSE_CALLS.with(Cell::get),
            0,
            "ChatTemplateState::new must reuse parsed AST without re-parsing"
        );
        let scanned_after_load = PREFILTER_SCANNED.with(Cell::get);
        for _ in 0..10 {
            assert_eq!(
                state.apply(&msgs, ChatTemplateParams::default()).unwrap(),
                "userassistant"
            );
        }
        assert_eq!(
            AST_WALKS.with(Cell::get),
            1,
            "repeated apply() calls must not walk AST again"
        );
        assert_eq!(
            PARSE_CALLS.with(Cell::get),
            0,
            "repeated apply() calls must not parse again"
        );
        assert_eq!(
            PREFILTER_SCANNED.with(Cell::get),
            scanned_after_load,
            "repeated apply() calls must not re-run slice prefilter"
        );

        // Combined emit_split + slice lowering: re-parses emit_src once at load (1 walk, 1 parse),
        // and repeated apply() calls add 0 walks, 0 parses, and 0 prefilter scans.
        let both = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ '<ctl>' ~ '[' ~ v[i]['role'] ~ ']' }}{%- endfor -%}";
        AST_WALKS.with(|c| c.set(0));
        PARSE_CALLS.with(|c| c.set(0));
        PREFILTER_SCANNED.with(|c| c.set(0));
        let state_both = ChatTemplateState::new(Some(both.to_owned())).unwrap();
        let compiled_both = state_both
            .env
            .as_ref()
            .unwrap()
            .get_template("chat")
            .unwrap()
            .source()
            .to_owned();
        assert!(
            compiled_both.contains("(messages[1:] | list)") && compiled_both.contains("__smg_cat"),
            "combined load-once state must compile emit_split + slice rewrite, not fall back: {compiled_both}"
        );
        assert_ne!(
            compiled_both, both,
            "combined load-once state must differ from original template"
        );
        assert_eq!(
            AST_WALKS.with(Cell::get),
            1,
            "ChatTemplateState::new must walk AST once for combined emit_split + slice template"
        );
        assert_eq!(
            PARSE_CALLS.with(Cell::get),
            1,
            "ChatTemplateState::new must re-parse emit_split output once at load"
        );
        let both_scanned_after_load = PREFILTER_SCANNED.with(Cell::get);
        for _ in 0..10 {
            assert_eq!(
                state_both
                    .apply(&msgs, ChatTemplateParams::default())
                    .unwrap(),
                "<ctl>[user]<ctl>[assistant]"
            );
        }
        assert_eq!(
            AST_WALKS.with(Cell::get),
            1,
            "repeated apply() on combined template must not walk AST again"
        );
        assert_eq!(
            PARSE_CALLS.with(Cell::get),
            1,
            "repeated apply() on combined template must not parse again"
        );
        assert_eq!(
            PREFILTER_SCANNED.with(Cell::get),
            both_scanned_after_load,
            "repeated apply() on combined template must not re-run slice prefilter"
        );
    }

    #[test]
    fn materialize_indexed_slices_leaves_guard_loop_without_slice_untouched() {
        let guard_only = "{%- set ns = namespace(found=false) -%}\
            {%- for i in range(4) -%}\
                {%- if not ns.found -%}\
                    {%- if i == 1 -%}{%- set ns.found = true -%}{%- endif -%}\
                {%- endif -%}\
            {%- endfor -%}";
        assert!(
            lower_template(guard_only)
                .as_deref()
                .is_some_and(|s| s.contains("{% break %}")),
            "lower_template must insert a break for a guard-loop-only template"
        );
        assert!(
            materialize_indexed_slices(guard_only).is_none(),
            "materialize_indexed_slices must leave a guard-loop-only template untouched"
        );
    }
}
