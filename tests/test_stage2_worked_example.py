"""The Stage 2 worked example for count comparisons, and the aimed refusal messages (live measurement). Zero LLM calls.

Twenty recorded Stage 2 draws on one well-formed brief: 17 failed at assembly because the model wrote the exact probability as a pmf sum
(13 over the size bound, 4 with a symbolic sum bound) instead of declaring Binomial counts and prob_exceed estimands.
"""
from __future__ import annotations

import asyncio
import re

from hypo_verify.nl.sum_unroll import SumUnrollError, unroll_sums
from hypo_verify.research import sealed_plan  # noqa: F401  (import keeps the research layer wired as in production)
from tests.audit.authored import claim, core, fn, q
from tests.test_capability_contract import _core_calls, _result_verdict, _run_result


def _prompt_text() -> str:
    from hypo_verify.nl.frontend import load_prompt_text

    return load_prompt_text("stage2_core.txt")


def test_the_prompt_carries_the_worked_example():
    text = " ".join(_prompt_text().split())
    assert "WORKED EXAMPLE" in text and "Binomial(16, 1 - normal_cdf((0.50 - 0.25) / 0.02))" in text
    assert 'target "C2_low - C1_low", level "0"' in text and '"P_high - P_low >= 0.5"' in text
    assert "Never compute P_low or P_high yourself as a sum of binom_pmf products" in text


def _arm(name, s, sigma):
    return q(name, "1", "random_var", "", low="0", high="16", dist=f"Binomial(16, 1 - normal_cdf((0.50 - {s}) / {sigma}))")


def test_the_example_shape_compiles_runs_and_the_interval_encloses_the_exact_gain():
    """The example in the prompt must itself be a model the engine accepts: if it stops compiling, the prompt is teaching a dead form."""
    from math import comb
    from statistics import NormalDist

    def exact(s, sigma):
        p = 1 - NormalDist().cdf((0.50 - s) / sigma)
        pm = [comb(16, k) * p ** k * (1 - p) ** (16 - k) for k in range(17)]
        return pm

    def prob(sigma):
        a, b = exact(0.25, sigma), exact(0.40, sigma)
        return sum(b[j] * sum(a[:j]) for j in range(17))

    truth = prob(0.20) - prob(0.02)
    qs = [_arm("C1_low", "0.25", "0.02"), _arm("C2_low", "0.40", "0.02"), _arm("C1_high", "0.25", "0.20"), _arm("C2_high", "0.40", "0.20")]
    fs = [dict(fn("P_low", "prob_exceed", "C2_low - C1_low"), level="0"), dict(fn("P_high", "prob_exceed", "C2_high - C1_high"), level="0")]
    quote = "the gain P_high - P_low is at least 0.5"
    resp = core(scientific_domain="ENGINEERING_CTRL", problem_summary="comparator array noise contrast", archetype_hint="MONTE_CARLO",
                quantities=qs, equations=[], functionals=fs, question_kind="POLAR",
                claims=[claim("P_high - P_low", ">=", "0.5", quote, "1", quantifier="point_eval", time_scope="none")])
    result = asyncio.run(_run_result(f"Sixteen comparators. Is {quote}?", _core_calls(resp)))
    assert _result_verdict(result) == "COMPUTED_NO_CLAIM"
    [ev] = result.statistical_evidence["claims"]
    assert ev["verdict"] == "SUPPORTED" and ev["interval"][0] <= truth <= ev["interval"][1]


def test_the_refusal_messages_name_the_replacement_and_survive_the_re_ask_cap():
    """nl/sample.py forwards only 300 characters of an assembly error to the re-ask, so the instruction must come first and fit."""
    import pytest

    from hypo_verify.nl.sum_unroll import lower_combinatorics

    with pytest.raises(SumUnrollError) as sym:
        unroll_sums("sum_{j=0}^{k-1} (j)", {})
    message = f"equation 'P_high_eq': {sym.value}"
    assert "declare Binomial(n, p) random_vars and use prob_exceed" in message and len(message) <= 300

    # an exact pmf convolution over 16 trials is past the size bound: the refusal names the replacement within the cap
    rhs = "sum_{j=1}^{16} (binom_pmf(j, 16, 0.40) * (sum_{i=0}^{15} (binom_pmf(i, 16, 0.25))))"
    qs = [q("p", "1", "observable", "")]
    from hypo_verify.nl.core_schema import IntentCore
    from tests.audit.authored import eq

    c = IntentCore.model_validate(core(scientific_domain="MATHEMATICS", problem_summary="exact pmf convolution", archetype_hint="",
                                       question_kind="COMPUTE", quantities=qs, equations=[eq("e", "algebraic_explicit", "p", rhs)],
                                       functionals=[], claims=[]))
    with pytest.raises(SumUnrollError) as big:
        lower_combinatorics(c)
    text = f"{big.value}"
    assert "Do not write this probability as a pmf sum" in text and "random_var Binomial(n, p)" in text and "prob_exceed" in text
    assert len(text) <= 300, len(text)
