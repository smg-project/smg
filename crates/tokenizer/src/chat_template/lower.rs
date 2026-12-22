//! AST-verified, fail-closed load-time materialization of loop-indexed
//! slices of `messages`.

use std::collections::HashSet;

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

/// Whole-template binding and usage facts for verifying slice materialization.
/// Any unsupported construct sets `abort` so the template is left untouched.
#[derive(Default)]
struct TemplateFacts<'a> {
    abort: bool,
    messages_rebound: bool,
    slice_seen_vars: HashSet<&'a str>,
    live_slice_vars: HashSet<&'a str>,
    live_trail: Vec<(&'a str, bool)>,
    disqualified_slice_vars: HashSet<&'a str>,
    loop_indexed_vars: HashSet<&'a str>,
    slice_candidates: Vec<(&'a str, usize, usize)>,
}

impl<'a> TemplateFacts<'a> {
    fn record_binding(&mut self, name: &'a str, allow_slice: bool) {
        if name == "debug" {
            self.abort = true;
        }
        if name == "messages" {
            self.messages_rebound = true;
        }
        if !allow_slice {
            self.disqualified_slice_vars.insert(name);
        }
    }

    fn bind_target(&mut self, expr: &'a Expr<'a>, in_loop: bool) {
        match expr {
            Expr::Var(n) => self.record_binding(n.id, false),
            Expr::List(n) => n.items.iter().for_each(|i| self.bind_target(i, in_loop)),
            Expr::GetAttr(n) => self.visit_expr(&n.expr, in_loop, false),
            _ => self.abort = true,
        }
    }

    fn visit_stmts(&mut self, stmts: &'a [Stmt<'a>], top_level: bool, in_loop: bool) {
        for stmt in stmts {
            if self.abort {
                return;
            }
            match stmt {
                Stmt::Template(n) => {
                    let Template { children } = &**n;
                    self.visit_stmts(children, top_level, in_loop);
                }
                Stmt::EmitExpr(n) => {
                    let EmitExpr { expr } = &**n;
                    self.visit_expr(expr, in_loop, false);
                }
                Stmt::EmitRaw(_) | Stmt::Continue(_) | Stmt::Break(_) => {}
                Stmt::Set(n) => {
                    let Set { target, expr } = &**n;
                    self.visit_expr(expr, in_loop, false);
                    if let Expr::Var(v) = target {
                        let is_slice =
                            matches!(expr, Expr::Slice(s) if is_const_nonneg_messages_slice(s));
                        let is_src = is_slice || matches!(expr, Expr::Var(r) if r.id == "messages");
                        let ok = top_level
                            && is_src
                            && !(is_slice && self.slice_seen_vars.contains(v.id));
                        self.record_binding(v.id, ok);
                        if ok {
                            if let Expr::Slice(s) = expr {
                                self.slice_seen_vars.insert(v.id);
                                if self.live_slice_vars.insert(v.id) {
                                    self.live_trail.push((v.id, true));
                                    #[cfg(test)]
                                    tests::count_branch_op(1);
                                }
                                let sp = s.span();
                                self.slice_candidates.push((
                                    v.id,
                                    sp.start_offset as usize,
                                    sp.end_offset as usize,
                                ));
                            } else if self.live_slice_vars.remove(v.id) {
                                self.live_trail.push((v.id, false));
                                #[cfg(test)]
                                tests::count_branch_op(1);
                            }
                        }
                    } else {
                        self.bind_target(target, in_loop);
                    }
                }
                Stmt::SetBlock(n) => {
                    let SetBlock {
                        target,
                        filter,
                        body,
                    } = &**n;
                    self.bind_target(target, in_loop);
                    if let Some(filter) = filter {
                        self.visit_expr(filter, in_loop, false);
                    }
                    self.visit_stmts(body, false, in_loop);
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
                    self.bind_target(target, in_loop);
                    self.visit_expr(iter, in_loop, true);
                    if let Some(filter) = filter_expr {
                        self.visit_expr(filter, true, false);
                    }
                    self.visit_stmts(body, false, true);
                    self.visit_stmts(else_body, false, in_loop);
                }
                Stmt::IfCond(n) => {
                    let IfCond {
                        expr,
                        true_body,
                        false_body,
                    } = &**n;
                    self.visit_expr(expr, in_loop, false);
                    if top_level {
                        let mark = self.live_trail.len();
                        self.visit_stmts(true_body, true, in_loop);
                        let true_live: Vec<_> = self.live_trail[mark..]
                            .iter()
                            .filter_map(|&(name, _)| {
                                self.live_slice_vars.contains(name).then_some(name)
                            })
                            .collect();
                        #[cfg(test)]
                        tests::count_branch_op(self.live_trail.len() - mark);
                        for (name, added) in self.live_trail.drain(mark..).rev() {
                            if added {
                                self.live_slice_vars.remove(name);
                            } else {
                                self.live_slice_vars.insert(name);
                            }
                        }
                        self.visit_stmts(false_body, true, in_loop);
                        for name in true_live {
                            if self.live_slice_vars.insert(name) {
                                self.live_trail.push((name, true));
                                #[cfg(test)]
                                tests::count_branch_op(1);
                            }
                        }
                    } else {
                        self.visit_stmts(true_body, false, in_loop);
                        self.visit_stmts(false_body, false, in_loop);
                    }
                }
                Stmt::Macro(n) => {
                    let Macro {
                        name,
                        args,
                        defaults,
                        body,
                    } = &**n;
                    self.record_binding(name, false);
                    args.iter().for_each(|a| self.bind_target(a, false));
                    defaults
                        .iter()
                        .for_each(|d| self.visit_expr(d, false, false));
                    self.visit_stmts(body, false, false);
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

    fn visit_call_args(&mut self, args: &'a [CallArg<'a>], in_loop: bool) {
        for arg in args {
            match arg {
                CallArg::Pos(expr)
                | CallArg::PosSplat(expr)
                | CallArg::Kwarg(_, expr)
                | CallArg::KwargSplat(expr) => self.visit_expr(expr, in_loop, false),
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr<'a>, in_loop: bool, allowed_slice_use: bool) {
        match expr {
            Expr::Var(var) => {
                // `debug()` dumps all frame locals without naming them (`<iterator>` vs `[...]`).
                if var.id == "debug" {
                    self.abort = true;
                    return;
                }
                if !allowed_slice_use {
                    self.disqualified_slice_vars.insert(var.id);
                }
            }
            Expr::Const(_) => {}
            Expr::GetAttr(g) => self.visit_expr(&g.expr, in_loop, false),
            Expr::GetItem(n) => {
                let GetItem {
                    expr,
                    subscript_expr,
                } = &**n;
                if in_loop && !matches!(subscript_expr, Expr::Const(_)) {
                    if let Expr::Var(var) = expr {
                        if self.live_slice_vars.contains(var.id) {
                            self.loop_indexed_vars.insert(var.id);
                        }
                    }
                }
                self.visit_expr(expr, in_loop, true);
                self.visit_expr(subscript_expr, in_loop, false);
            }
            Expr::Filter(n) => {
                let Filter { name, expr, args } = &**n;
                let is_length = *name == "length" && args.is_empty();
                if let Some(target) = expr {
                    self.visit_expr(target, in_loop, is_length);
                }
                self.visit_call_args(args, in_loop);
            }
            Expr::Slice(n) => {
                let Slice {
                    expr,
                    start,
                    stop,
                    step,
                } = &**n;
                self.visit_expr(expr, in_loop, false);
                for bound in [start, stop, step].into_iter().flatten() {
                    self.visit_expr(bound, in_loop, false);
                }
            }
            Expr::UnaryOp(u) => self.visit_expr(&u.expr, in_loop, false),
            Expr::BinOp(n) => {
                let mut cur = n;
                loop {
                    self.visit_expr(&cur.right, in_loop, false);
                    match &cur.left {
                        Expr::BinOp(l) => cur = l,
                        other => break self.visit_expr(other, in_loop, false),
                    }
                }
            }
            Expr::Compare(n) => {
                let Compare { expr, ops } = &**n;
                self.visit_expr(expr, in_loop, false);
                for CompareOp { op: _, expr } in ops {
                    self.visit_expr(expr, in_loop, false);
                }
            }
            Expr::IfExpr(n) => {
                let IfExpr {
                    test_expr,
                    true_expr,
                    false_expr,
                } = &**n;
                self.visit_expr(test_expr, in_loop, false);
                self.visit_expr(true_expr, in_loop, false);
                if let Some(false_expr) = false_expr {
                    self.visit_expr(false_expr, in_loop, false);
                }
            }
            Expr::Test(n) => {
                let Test {
                    name: _,
                    expr,
                    args,
                } = &**n;
                self.visit_expr(expr, in_loop, false);
                self.visit_call_args(args, in_loop);
            }
            Expr::Call(n) => {
                let Call { expr, args } = &**n;
                self.visit_expr(expr, in_loop, false);
                self.visit_call_args(args, in_loop);
            }
            Expr::List(n) => {
                let List { items } = &**n;
                items
                    .iter()
                    .for_each(|e| self.visit_expr(e, in_loop, false));
            }
            Expr::Map(n) => {
                let Map { keys, values } = &**n;
                keys.iter()
                    .chain(values)
                    .for_each(|e| self.visit_expr(e, in_loop, false));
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
/// `messages` followed by optional ASCII whitespace, `[`, and `:` before `]`.
fn may_slice_messages(template: &str) -> bool {
    let bytes = template.as_bytes();
    let mut offset = 0;
    while let Some(rel) = memchr::memmem::find(&bytes[offset..], b"messages") {
        let after = offset + rel + 8;
        let ws = bytes[after..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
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
        offset = after;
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
    for (start, end, replacement) in splices {
        if !(start <= end
            && end <= last_start
            && end <= rewritten.len()
            && rewritten.is_char_boundary(start)
            && rewritten.is_char_boundary(end))
        {
            return None;
        }
        rewritten.replace_range(start..end, &replacement);
        last_start = start;
    }
    Some(rewritten)
}

/// Materializes loop-indexed non-negative constant slices of unshadowed
/// `messages` using an already-parsed AST, returning `None` if untouched.
pub(super) fn materialize_indexed_slices_from_ast(
    template: &str,
    ast: &Stmt<'_>,
) -> Option<String> {
    #[cfg(test)]
    if tests::is_disabled() {
        return None;
    }
    if !may_slice_messages(template) {
        return None;
    }
    let Stmt::Template(root) = ast else {
        return None;
    };
    #[cfg(test)]
    tests::count_ast_walk();
    let mut facts = TemplateFacts::default();
    facts.visit_stmts(&root.children, true, false);
    if facts.abort || facts.messages_rebound {
        return None;
    }
    let mut splices = Vec::new();
    for &(target, start, end) in &facts.slice_candidates {
        if !facts.disqualified_slice_vars.contains(target)
            && facts.loop_indexed_vars.contains(target)
        {
            let slice = template.get(start..end)?;
            splices.push((start, end, format!("({slice} | list)")));
        }
    }
    apply_splices(template, splices)
}

/// Parses `template` (when it may slice `messages`) and materializes verified
/// loop-indexed constant slices of `messages`, returning `None` if untouched.
pub(super) fn materialize_indexed_slices(template: &str) -> Option<String> {
    if !may_slice_messages(template) {
        return None;
    }
    #[cfg(test)]
    tests::count_parse();
    let ast = parse(template, "chat", SyntaxConfig, WhitespaceConfig::default()).ok()?;
    materialize_indexed_slices_from_ast(template, &ast)
}

#[cfg(test)]
pub(super) use tests::with_slice_lowering_disabled;

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    std::thread_local! {
        static DISABLE_FOR_TEST: Cell<bool> = const { Cell::new(false) };
        pub(super) static BRANCH_OPS: Cell<usize> = const { Cell::new(0) };
        pub(super) static PREFILTER_SCANNED: Cell<usize> = const { Cell::new(0) };
        pub(super) static AST_WALKS: Cell<usize> = const { Cell::new(0) };
        pub(super) static PARSE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn is_disabled() -> bool {
        DISABLE_FOR_TEST.with(Cell::get)
    }

    pub fn with_slice_lowering_disabled<T>(f: impl FnOnce() -> T) -> T {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                DISABLE_FOR_TEST.with(|cell| cell.set(self.0));
            }
        }
        let _guard = Reset(DISABLE_FOR_TEST.with(|cell| cell.replace(true)));
        f()
    }

    pub(super) fn count_branch_op(n: usize) {
        BRANCH_OPS.with(|c| c.set(c.get() + n));
    }

    pub(super) fn count_scan(n: usize) {
        PREFILTER_SCANNED.with(|c| c.set(c.get() + n));
    }

    pub(super) fn count_ast_walk() {
        AST_WALKS.with(|c| c.set(c.get() + 1));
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
        let rewritten = materialize_indexed_slices_from_ast(full, &ast)
            .expect("uncut template must rewrite both candidates");
        assert!(
            rewritten.contains("(messages[1:] | list)")
                && rewritten.contains("(messages[2:] | list)")
        );
        let cut = full.find("messages[2:]").unwrap() + 4;
        assert!(materialize_indexed_slices_from_ast(&full[..cut], &ast).is_none());
    }

    #[test]
    fn branch_liveness_work_is_linear_on_1000_sets_and_1000_ifs() {
        let mut tmpl = String::with_capacity(64_000);
        for i in 0..1_000 {
            tmpl.push_str(&format!("{{%- set v{i} = messages[1:] -%}}"));
        }
        for _ in 0..1_000 {
            tmpl.push_str("{%- if true -%}x{%- else -%}y{%- endif -%}");
        }
        tmpl.push_str("{%- for i in range(v0 | length) -%}{{ v0[i] }}{%- endfor -%}");

        BRANCH_OPS.with(|c| c.set(0));
        let lowered = materialize_indexed_slices(&tmpl);
        let ops = BRANCH_OPS.with(Cell::get);
        assert!(lowered.is_some(), "v0 slice must still materialize");
        assert!(
            ops <= 2_000,
            "expected linear branch liveness ops for 1000 sets + 1000 ifs, got {ops}"
        );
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
                .position(|byte| !byte.is_ascii_whitespace())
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
            "messages[messages[messages[]:]:]",
        ] {
            assert_eq!(
                may_slice_messages(case),
                may_slice_messages_ref(case),
                "named case: {case:?}"
            );
        }

        let alphabet = ["messages", "[", "]", ":", " ", "\n", "a"];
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
        assert!(materialize_indexed_slices_from_ast(tmpl, &ast).is_none());
        assert_eq!(
            AST_WALKS.with(Cell::get),
            0,
            "materialize_indexed_slices_from_ast must not walk AST when no messages slice exists"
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
        assert!(materialize_indexed_slices_from_ast(look_alike, &la_ast).is_none());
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
}
