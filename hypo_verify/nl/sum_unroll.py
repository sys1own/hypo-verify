"""Unroll ``sum_{i=a}^{b} (body)`` with literal bounds into explicit terms (`nl`, layer 2).

An expression is one closed-form scalar formula, so an indexed sum cannot be parsed. A SHORT sum with integer-literal bounds is
exactly the explicit sum of its terms, which the grammar can express, so it is rewritten before compilation. Rules (all fail closed
with `SumUnrollError`; nothing is guessed):

* the body is parenthesised (`sum_{i=1}^{16} (term)`), or it is the rest of the expression (to the end or to an unmatched `)`) AND has
  no top-level `+`/`-`. Then every reading of where the body ends agrees. A body that is followed by more terms is ambiguous in
  print (`sum_i a_i + b`), and a wrong guess would silently change the formula, so it is refused;
* bounds are integers, declared integer constants, or integer arithmetic over those and the enclosing indices; the range is at
  most `MAX_TERMS` terms (`MAX_TOTAL_TERMS` after nesting). An empty range is the empty sum, 0, but ONLY when a bound depends on an
  enclosing index (`sum_{j=0}^{k-1}` at k = 0); an empty range written with literal bounds is a typo and is refused;
* the index is replaced only as a whole identifier, so `x_i` is never touched (an indexed symbol stays an unresolved reference);
* a random call inside the body is unrolled to one call PER TERM; `draw_streams` then gives every copy its own stream, so the
  terms are independent draws, which is what a sum over independent trials means. A symbol that names a random variable is shared
  by the terms (one draw), exactly as it would be in the written formula without an index.

Arithmetic on bounds is evaluated with a tiny integer walker over `ast` nodes: no `eval`, no `exec`.
"""
from __future__ import annotations

import ast
import math
import re
from typing import Callable, Mapping

MAX_TERMS = 64
MAX_TOTAL_TERMS = 512
# The engine bounds one expression at 32768 bytes of AST JSON; an exact two-array pmf convolution of 12 terms per array already exceeds it.
MAX_EXPANDED_CHARS = 3000
MAX_BINOMIAL_N = 64  # comb(64, 32) < 2^63: every coefficient is an exact integer literal the evaluator and the intervals hold exactly

_HEAD = re.compile(r"(?<![A-Za-z0-9_])\\?sum_?\{\s*([A-Za-z][A-Za-z0-9]*)\s*=\s*([^{}^]+?)\s*\}\s*\^\s*(\{[^{}]+\}|[A-Za-z0-9_+\-]+)")


class SumUnrollError(ValueError):
    """The sum cannot be unrolled soundly; the message is user-facing."""


def _int_value(text: str, env: Mapping[str, int]) -> int:
    try:
        tree = ast.parse(text.strip().strip("{}").strip(), mode="eval")
    except SyntaxError as exc:
        raise SumUnrollError(f"sum bound {text!r} is not integer arithmetic") from exc

    def walk(n: ast.AST) -> int:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = walk(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = walk(n.left), walk(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b
        raise SumUnrollError(f"sum bound {text!r} must be an integer literal, a declared integer constant, or integer arithmetic over them; "
                             "for a probability over counts declare Binomial(n, p) random_vars and use prob_exceed")

    return walk(tree.body)


def _group(text: str, start: int) -> tuple[str, int]:
    """The body of a sum starting at ``start``: ``(body, index after it)``. See the module docstring for the two accepted forms."""
    i = start
    while i < len(text) and text[i] == " ":
        i += 1
    if i < len(text) and text[i] == "(":
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    rest = text[j + 1:].lstrip()
                    if rest[:1] in ("*", "/", "^"):  # `sum (a) * b`: the parentheses only wrap a factor, the body continues
                        break
                    return text[i + 1:j], j + 1
        else:
            raise SumUnrollError("unbalanced parentheses in the body of a sum")
    # unparenthesised: the rest of the expression up to an unmatched ')', which must have no top-level binary + or -
    depth, prev = 0, ""
    for j in range(i, len(text)):
        ch = text[j]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return text[i:j], j
            depth -= 1
        elif ch in "+-" and depth == 0 and prev not in ("", "*", "/", "^", "(", ",", "e", "E") and text[i:j].strip():
            raise SumUnrollError("the body of a sum is ambiguous: write sum_{i=1}^{n} (term) with the term in parentheses")
        if not ch.isspace():
            prev = ch
    return text[i:], len(text)


def has_indexed_sum(text: str) -> bool:
    return _HEAD.search(text or "") is not None or re.search(r"(?<![A-Za-z0-9_])\\?sum_?\{", text or "") is not None


def unroll_sums(text: str, constants: Mapping[str, int] | None = None) -> tuple[str, int]:
    """Return ``(text without indexed sums, number of terms generated)``; ``text`` is returned unchanged when it has none."""
    env = dict(constants or {})
    total = 0

    def expand(t: str, depth: int) -> str:
        nonlocal total
        if depth > 6:
            raise SumUnrollError("sums are nested too deeply")
        m = _HEAD.search(t)
        if m is None:
            if re.search(r"(?<![A-Za-z0-9_])\\?sum_?\{", t):
                raise SumUnrollError("unreadable sum: write sum_{i=a}^{b} (term) with integer bounds")
            return t
        idx, lo_text, hi_text = m.group(1), m.group(2), m.group(3)
        lo, hi = _int_value(lo_text, env), _int_value(hi_text, env)
        if hi < lo:
            if depth == 0:
                raise SumUnrollError(f"sum over {idx} from {lo} to {hi} is empty")
            body, end = _group(t, m.end())  # a nested range that is empty at this outer index is the empty sum
            return t[:m.start()] + "(0)" + expand(t[end:], depth)
        if hi - lo + 1 > MAX_TERMS:
            raise SumUnrollError(f"sum over {idx} has {hi - lo + 1} terms (limit {MAX_TERMS})")
        body, end = _group(t, m.end())
        terms = []
        for k in range(lo, hi + 1):
            total += 1
            if total > MAX_TOTAL_TERMS:
                raise SumUnrollError(f"nested sums expand to more than {MAX_TOTAL_TERMS} terms")
            terms.append("(" + expand_with(body, idx, k, depth + 1) + ")")
        return t[:m.start()] + "(" + " + ".join(terms) + ")" + expand(t[end:], depth)

    def expand_with(body: str, idx: str, value: int, depth: int) -> str:
        sub = re.sub(rf"(?<![A-Za-z0-9_.\\]){re.escape(idx)}(?![A-Za-z0-9_])", f"({value})", body)
        return expand(sub, depth)

    return expand(text, 0), total


# ---------------------------------------------------------------------------------------------------------------------------
# exact binomial coefficients and probability mass, expanded into primitives the certified path already holds
# ---------------------------------------------------------------------------------------------------------------------------
_CALL = re.compile(r"(?<![A-Za-z0-9_.])(binom_pmf|binomial_pmf|comb|binom)\s*\(")


def _split_args(text: str) -> list[str]:
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


def has_binomial_call(text: str) -> bool:
    return _CALL.search(text or "") is not None


def expand_binomials(text: str, constants: Mapping[str, int] | None = None, bind: Callable[[str, str], str] | None = None) -> str:
    """``comb(n, k)``/``binom(n, k)`` -> the exact integer; ``binom_pmf(k, n, p)`` -> ``comb(n,k) * pow(p, k) * pow(1 - (p), n - k)``.

    ``k`` and ``n`` must evaluate to integers (literals, declared integer constants, or arithmetic over them, which covers the
    indices of an unrolled sum); ``0 <= n <= MAX_BINOMIAL_N``. ``k`` outside ``0..n`` gives 0 (a probability mass / coefficient
    that is zero by definition). ``p`` is any expression and is copied unchanged, so it is certified exactly where the rest of the
    model is. No new primitive: the result is products and integer powers of what the engine already evaluates exactly.

    ``bind("PR", expression) -> symbol`` (optional) hoists a compound probability expression into a named quantity, so it is
    written once instead of once per term (the model-slot limit rules out hoisting every pmf value as well).
    """
    env = dict(constants or {})
    out, pos = [], 0
    while True:
        m = _CALL.search(text, pos)
        if m is None:
            out.append(text[pos:])
            return "".join(out)
        depth, j = 0, m.end() - 1
        for j in range(m.end() - 1, len(text)):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    break
        else:
            raise SumUnrollError(f"unbalanced parentheses in {m.group(1)}(...)")
        args = [expand_binomials(a, env, bind) for a in _split_args(text[m.end():j])]
        name = m.group(1)
        pmf = name.endswith("_pmf")
        if len(args) != (3 if pmf else 2):
            raise SumUnrollError(f"{name} takes {'(k, n, p)' if pmf else '(n, k)'}")
        if pmf:
            k, n = _int_value(args[0], env), _int_value(args[1], env)
        else:
            n, k = _int_value(args[0], env), _int_value(args[1], env)
        if not 0 <= n <= MAX_BINOMIAL_N:
            raise SumUnrollError(f"{name}: n = {n} is outside 0..{MAX_BINOMIAL_N}")
        coeff = math.comb(n, k) if 0 <= k <= n else 0
        if not pmf:
            piece = f"({coeff})"
        elif coeff == 0:
            piece = "(0)"
        else:
            p = args[2].strip()
            if bind is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9.]+(?:[eE][-+]?[0-9]+)?", p):
                p = bind("PR", p)
            factors = [str(coeff)]
            if k > 0:
                factors.append(f"pow({p}, {k})")
            if n - k > 0:
                factors.append(f"pow(1 - ({p}), {n - k})")
            piece = "(" + " * ".join(factors) + ")"
        out.append(text[pos:m.start()] + piece)
        pos = j + 1


def lower_combinatorics(core):
    """Unroll literal-bound sums and expand ``comb`` / ``binom_pmf`` in every equation of an ``IntentCore``.

    Returns ``(core, notes)``. Each distinct compound probability expression and each distinct pmf value becomes a derived,
    dimensionless quantity with its own equation (``BPR_n`` / ``BPMF_n``), so the rewritten equations are short and every value is
    evaluated and certified exactly like any other derived quantity. Raises `SumUnrollError` with the rule that was broken.
    """
    if not any(has_indexed_sum(e.rhs) or has_binomial_call(e.rhs) for e in core.equations):
        return core, []
    constants = {q.name: int(q.value_expr) for q in core.quantities
                 if q.role in ("parameter", "constant") and re.fullmatch(r"-?\d+", (q.value_expr or "").strip())}
    taken = {q.name for q in core.quantities}
    added_q: list[dict] = []
    added_e: list[dict] = []
    by_expr: dict[tuple[str, str], str] = {}

    def bind(kind: str, expr: str) -> str:
        key = (kind, re.sub(r"\s+", "", expr))
        if key in by_expr:
            return by_expr[key]
        stem = "BPR"
        n = len(by_expr) + 1
        name = f"{stem}_{n}"
        while name in taken:
            n += 1
            name = f"{stem}_{n}"
        taken.add(name)
        by_expr[key] = name
        what = "probability expression" if kind == "PR" else "binomial probability mass term"
        added_q.append(dict(name=name, description=f"{what} hoisted from a sum or binom_pmf", unit="1", role="derived", value_expr="",
                            domain_low="", domain_high="", sign="unspecified", distribution="", origin="derived"))
        added_e.append(dict(name=f"eq_{name}", form="algebraic_explicit", lhs=name, rhs=expr, solve_for="", guard="", origin="derived"))
        return name

    notes: list[str] = []
    new_equations = []
    for e in core.equations:
        if not (has_indexed_sum(e.rhs) or has_binomial_call(e.rhs)):
            new_equations.append(e)
            continue
        try:
            unrolled, n_terms = unroll_sums(e.rhs, constants)
            expanded = expand_binomials(unrolled, constants, bind)
        except SumUnrollError as exc:
            raise SumUnrollError(f"equation {e.name!r}: {exc}") from exc
        if len(expanded) > MAX_EXPANDED_CHARS:
            raise SumUnrollError(
                f"equation {e.name!r}: {len(expanded)} chars, over the limit {MAX_EXPANDED_CHARS}. Do not write this probability as a pmf sum: "
                "declare each count as a random_var Binomial(n, p), one prob_exceed functional per setting (target = difference of the counts, "
                "level 0), and claim on those")
        if n_terms:
            notes.append(f"unrolled_sum:{e.name}:{n_terms}_terms")
        if expanded != unrolled:
            notes.append(f"expanded_binomial:{e.name}")
        new_equations.append(e.model_copy(update={"rhs": expanded}))
    quantity_type, equation_type = type(core.quantities[0]), type(core.equations[0])
    if added_q:
        notes.append(f"hoisted_quantities:{len(added_q)}")
    return core.model_copy(update={
        "quantities": [*core.quantities, *(quantity_type.model_validate(d) for d in added_q)],
        "equations": [*new_equations, *(equation_type.model_validate(d) for d in added_e)],
    }), notes
