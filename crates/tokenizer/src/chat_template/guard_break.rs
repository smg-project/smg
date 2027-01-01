//! AST-verified, fail-closed load-time insertion of `{% break %}` into pure
//! stop-flag guard loops (`namespace` boolean flags).

use std::collections::{HashMap, HashSet};

use minijinja::{
    machinery::ast::{BinOpKind, Expr, ForLoop, IfCond, Stmt, UnaryOpKind},
    value::ValueKind,
};

use super::lower::TemplateFacts;

/// Fast prefilter: `"namespace("`, `"for "`, and `"range("` or a `messages` slice.
pub(super) fn may_have_guard_loop(template: &str, has_slice: bool) -> bool {
    #[cfg(test)]
    if test_hooks::is_disabled() {
        return false;
    }
    template.contains("namespace(")
        && template.contains("for ")
        && (has_slice || template.contains("range("))
}

#[derive(Default)]
struct LoopSummary<'a> {
    has_macro: bool,
    rebound_vars: HashSet<&'a str>,
    bad_loop_use: bool,
    attr_writes: HashMap<(&'a str, &'a str), usize>,
}

/// Whole-template namespace and per-loop facts gathered in `TemplateFacts`'s pass.
#[derive(Default)]
pub(super) struct GuardFacts<'a> {
    namespace_rebound: bool,
    range_rebound: bool,
    ns_candidates: HashSet<&'a str>,
    disqualified_ns: HashSet<&'a str>,
    loop_stack: Vec<LoopSummary<'a>>,
    loops: Vec<(&'a ForLoop<'a>, LoopSummary<'a>)>,
}

impl<'a> GuardFacts<'a> {
    pub(super) fn on_binding(&mut self, name: &'a str, is_ns: bool) {
        self.namespace_rebound |= name == "namespace";
        self.range_rebound |= name == "range";
        (if is_ns {
            &mut self.ns_candidates
        } else {
            &mut self.disqualified_ns
        })
        .insert(name);
        self.loop_stack.iter_mut().for_each(|f| {
            f.rebound_vars.insert(name);
        });
    }

    pub(super) fn on_bind_getattr(&mut self, base: &'a Expr<'a>, field: &'a str) {
        if let Expr::Var(v) = base {
            for f in &mut self.loop_stack {
                *f.attr_writes.entry((v.id, field)).or_insert(0) += 1;
            }
        }
    }

    pub(super) fn on_loop(&mut self, exit: Option<&'a ForLoop<'a>>) {
        match exit {
            None => self.loop_stack.push(LoopSummary::default()),
            Some(n) => self
                .loops
                .push((n, self.loop_stack.pop().unwrap_or_default())),
        }
    }

    pub(super) fn on_macro(&mut self) {
        self.loop_stack.iter_mut().for_each(|f| f.has_macro = true);
    }

    pub(super) fn on_var_read(&mut self, name: &'a str) {
        self.disqualified_ns.insert(name);
        if name == "loop" {
            self.loop_stack
                .iter_mut()
                .for_each(|f| f.bad_loop_use = true);
        }
    }

    pub(super) fn on_getattr(&mut self, base: &'a Expr<'a>, field: &'a str) {
        if matches!(base, Expr::Var(v) if v.id == "loop") && field != "index0" {
            if let Some(f) = self.loop_stack.last_mut() {
                f.bad_loop_use = true;
            }
        }
    }

    pub(super) fn on_call(&mut self, callee: &'a Expr<'a>) {
        if let Some((ns, _)) = ns_attr(callee) {
            self.on_var_read(ns);
        }
    }
}

fn ns_attr<'a>(expr: &'a Expr<'a>) -> Option<(&'a str, &'a str)> {
    match expr {
        Expr::GetAttr(ga) => match &ga.expr {
            Expr::Var(v) => Some((v.id, ga.name)),
            _ => None,
        },
        _ => None,
    }
}

fn live_stmts<'a>(stmts: &'a [Stmt<'a>]) -> Vec<&'a Stmt<'a>> {
    stmts
        .iter()
        .filter(|s| !matches!(s, Stmt::EmitRaw(r) if r.raw.is_empty()))
        .collect()
}

fn is_total_loop_iterable(expr: &Expr<'_>, facts: &TemplateFacts<'_>) -> bool {
    match expr {
        Expr::Call(c) => {
            !facts.guard.range_rebound && matches!(&c.expr, Expr::Var(v) if v.id == "range")
        }
        Expr::Slice(s) => {
            !facts.messages_rebound
                && matches!(&s.expr, Expr::Var(v) if v.id == "messages")
                && s.start.is_none()
                && s.stop.is_none()
                && matches!(
                    &s.step,
                    Some(Expr::UnaryOp(u)) if matches!(u.op, UnaryOpKind::Neg)
                        && matches!(&u.expr, Expr::Const(c) if c.value.is_integer() && c.value.as_i64() == Some(1))
                )
        }
        _ => false,
    }
}

/// Non-overflowing index expression bounded to depth 2 over `i32` constants,
/// `loop.index0`, unshadowed `messages | length`, and `Add`/`Sub`.
fn is_bounded_index_expr(expr: &Expr<'_>, depth: u8, messages_rebound: bool) -> bool {
    match expr {
        Expr::Const(c) => c.value.is_integer() && i32::try_from(c.value.clone()).is_ok(),
        Expr::GetAttr(_) => ns_attr(expr) == Some(("loop", "index0")),
        Expr::Filter(f) if f.name == "length" && f.args.is_empty() => {
            !messages_rebound && matches!(f.expr.as_ref(), Some(Expr::Var(v)) if v.id == "messages")
        }
        Expr::BinOp(b) if depth > 0 && matches!(b.op, BinOpKind::Add | BinOpKind::Sub) => {
            is_bounded_index_expr(&b.left, depth - 1, messages_rebound)
                && is_bounded_index_expr(&b.right, depth - 1, messages_rebound)
        }
        _ => false,
    }
}

fn tag_close_offset(template: &str, after: usize) -> Result<Option<usize>, ()> {
    let bytes = template.as_bytes().get(after..).ok_or(())?;
    let ws = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .ok_or(())?;
    match &bytes[ws..] {
        t if t.starts_with(b"-%}") => Ok(Some(after + ws + 3)),
        t if t.starts_with(b"%}") => Ok(Some(after + ws + 2)),
        t if t.starts_with(b"+%}") => Ok(None),
        _ => Err(()),
    }
}

fn guard_branch<'a>(outer: &'a IfCond<'a>) -> Option<(&'a str, &'a str, &'a [Stmt<'a>], bool)> {
    if outer.false_body.is_empty() {
        return match &outer.expr {
            Expr::UnaryOp(u) if matches!(u.op, UnaryOpKind::Not) => {
                ns_attr(&u.expr).map(|(ns, attr)| (ns, attr, outer.true_body.as_slice(), true))
            }
            Expr::BinOp(b) if matches!(b.op, BinOpKind::ScAnd) => {
                let mut cur = &b.left;
                while let Expr::BinOp(l) = cur {
                    if !matches!(l.op, BinOpKind::ScAnd) {
                        break;
                    }
                    cur = &l.left;
                }
                ns_attr(cur).map(|(ns, attr)| (ns, attr, outer.true_body.as_slice(), false))
            }
            _ => None,
        };
    }
    let (ns, attr) = live_stmts(&outer.true_body)
        .is_empty()
        .then(|| ns_attr(&outer.expr))??;
    match live_stmts(&outer.false_body).as_slice() {
        [Stmt::IfCond(elif)] => Some((ns, attr, &elif.true_body, true)),
        _ => None,
    }
}

/// Returns `Ok(Some(offset))` for a terminal flip, `Ok(None)` when ineligible
/// (incl. `+%}`), or `Err(())` for a corrupt span.
fn find_terminal_flip(
    template: &str,
    stmts: &[Stmt<'_>],
    ns: &str,
    attr: &str,
    want: bool,
) -> Result<Option<usize>, ()> {
    let live = live_stmts(stmts);
    let Some(&last) = live.last() else {
        return Ok(None);
    };
    let sets_flag = |s: &&Stmt<'_>| {
        matches!(s, Stmt::Set(st) if ns_attr(&st.target) == Some((ns, attr))
            && matches!(&st.expr, Expr::Const(c) if c.value.kind() == ValueKind::Bool && c.value.is_true() == want))
    };
    let sets_other = |s: &&Stmt<'_>| {
        matches!(s, Stmt::Set(st) if ns_attr(&st.target).is_some_and(|(n, f)| n == ns && f != attr)
            && matches!(&st.expr, Expr::Var(_) | Expr::Const(_)))
    };
    if let (Some(pos), Stmt::Set(last_set)) = (live.iter().rposition(sets_flag), last) {
        if live[pos + 1..].iter().all(sets_other) {
            return tag_close_offset(template, last_set.span().end_offset as usize);
        }
    }
    match last {
        Stmt::IfCond(ic) if ic.false_body.is_empty() => {
            find_terminal_flip(template, &ic.true_body, ns, attr, want)
        }
        _ => Ok(None),
    }
}

/// Verifies a loop is a pure stop-flag guard loop whose remaining iterations
/// cannot produce output, side effects, or errors.
fn try_guard_loop_break(
    template: &str,
    for_loop: &ForLoop<'_>,
    summary: &LoopSummary<'_>,
    facts: &TemplateFacts<'_>,
) -> Result<Option<usize>, ()> {
    if !matches!(for_loop.target, Expr::Var(_))
        || for_loop.filter_expr.is_some()
        || !for_loop.else_body.is_empty()
        || for_loop.recursive
        || summary.has_macro
        || summary.bad_loop_use
        || !is_total_loop_iterable(&for_loop.iter, facts)
    {
        return Ok(None);
    }
    let live = live_stmts(&for_loop.body);
    let outer = match live.as_slice() {
        [Stmt::IfCond(outer)] => outer,
        [Stmt::Set(set), Stmt::IfCond(outer)]
            if matches!(set.target, Expr::Var(_))
                && is_bounded_index_expr(&set.expr, 2, facts.messages_rebound) =>
        {
            outer
        }
        _ => return Ok(None),
    };
    let Some((ns, attr, body, want)) = guard_branch(outer) else {
        return Ok(None);
    };
    if facts.guard.namespace_rebound
        || !facts.guard.ns_candidates.contains(ns)
        || facts.guard.disqualified_ns.contains(ns)
        || summary.rebound_vars.contains(ns)
        || summary.attr_writes.get(&(ns, attr)).copied() != Some(1)
    {
        return Ok(None);
    }
    find_terminal_flip(template, body, ns, attr, want)
}

/// Appends verified `{% break %}` splices; returns `None` only on a corrupt span.
pub(super) fn collect_guard_break_splices<'a>(
    template: &str,
    facts: &TemplateFacts<'a>,
    has_slice: bool,
    splices: &mut Vec<(usize, usize, String)>,
) -> Option<()> {
    if !may_have_guard_loop(template, has_slice) {
        return Some(());
    }
    for (for_loop, summary) in &facts.guard.loops {
        if let Some(pos) = try_guard_loop_break(template, for_loop, summary, facts).ok()? {
            #[cfg(test)]
            test_hooks::count_splice();
            splices.push((pos, pos, "{% break %}".to_owned()));
        }
    }
    Some(())
}

#[cfg(test)]
pub(super) mod test_hooks {
    use std::cell::Cell;

    use super::super::lower::{with_flag_true, with_slice_lowering_disabled};

    std::thread_local! {
        static DISABLE_FOR_TEST: Cell<bool> = const { Cell::new(false) };
        static GUARD_BREAK_SPLICES: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn is_disabled() -> bool {
        DISABLE_FOR_TEST.with(Cell::get)
    }

    pub(super) fn count_splice() {
        GUARD_BREAK_SPLICES.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn take_guard_break_splices() -> usize {
        GUARD_BREAK_SPLICES.with(|c| c.replace(0))
    }

    pub(crate) fn with_guard_break_disabled<T>(f: impl FnOnce() -> T) -> T {
        with_flag_true(&DISABLE_FOR_TEST, f)
    }

    pub(crate) fn with_lowering_disabled<T>(f: impl FnOnce() -> T) -> T {
        with_slice_lowering_disabled(|| with_guard_break_disabled(f))
    }
}
