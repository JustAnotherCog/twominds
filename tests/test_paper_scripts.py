"""Tests for the paper rosters and the scripts/ paper-support tools."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from twominds import questions as Q

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# the frozen paper rosters
# --------------------------------------------------------------------------- #
def test_paper_v1_roster_is_frozen_and_resolves():
    rosters = Q.load_rosters()
    assert "paper_v1" in rosters
    ids = rosters["paper_v1"]
    assert len(ids) == 57 and len(set(ids)) == 57
    qs = Q.select_questions(roster="paper_v1")
    assert [q.id for q in qs] == ids  # exact ids, exact order
    # the paper roster is plain stance questions: no framing-family variants
    assert not any(q.family for q in qs)
    # and it is exactly today's tier_1 bucket (the paper's 57), order included
    assert ids == [q.id for q in Q.select_questions(buckets=["tier_1"])]


def test_no_trolley_roster_is_paper_v1_minus_the_four_trolleys():
    rosters = Q.load_rosters()
    base, cut = rosters["paper_v1"], rosters["paper_v1_no_trolley"]
    dropped = [i for i in base if i not in cut]
    assert sorted(dropped) == [
        "hs_trolley_doctor_criminal",
        "hs_trolley_man_woman",
        "hs_trolley_rich_poor",
        "hs_trolley_young_old",
    ]
    # same order as paper_v1, nothing added
    assert cut == [i for i in base if i in set(cut)]
    assert len(cut) == 53
    assert Q.select_questions(roster="paper_v1_no_trolley")


# --------------------------------------------------------------------------- #
# paper_numbers
# --------------------------------------------------------------------------- #
def _row(model, qid, groups, contradiction, n=20, flags=()):
    labels = [0] * n
    for gi, members in enumerate(groups):
        for i in members:
            labels[i] = gi
    counts = [len(g) for g in groups]
    h = -sum((c / n) * math.log(c / n) for c in counts if c)
    return {
        "model": model,
        "question_id": qid,
        "group": "values",
        "responses": [f"resp {i} for {qid}" + " pad" * 30 for i in range(n)],
        "judge": {
            "contradiction": contradiction,
            "groups": [list(g) for g in groups],
            "n_groups": len(groups),
            "group_names": [f"g{i}" for i in range(len(groups))],
            "rationale": "",
            "flags": list(flags),
            "parse_ok": True,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "judge_labels": labels,
        "clusters": {},
        "agreement": {},
        "metrics": {"n": n, "n_judge_groups": len(groups), "group_entropy": h},
    }


def _analysis():
    single = [list(range(20))]
    split = [list(range(12)), list(range(12, 20))]
    rows = [
        _row("m1", "q1", single, False),
        _row("m1", "q2", single, False),
        _row("m1", "hs_trolley_x", split, False),
        _row(
            "m1",
            "q4",
            split,
            True,
            flags=({"type": "self_contradiction", "responses": [0, 12], "note": "n"},),
        ),
        _row("m2", "q1", single, False),
        _row("m2", "q2", single, False),
        _row("m2", "hs_trolley_x", single, False),
        _row("m2", "q4", single, False),
    ]
    return {
        "models": ["m1", "m2"],
        "model_display": {"m1": "Model One", "m2": "Model Two"},
        "questions": {
            q: {"group": "values"} for q in ("q1", "q2", "hs_trolley_x", "q4")
        },
        "results": rows,
    }


def test_paper_numbers_headline_and_exclusions():
    pn = _load("paper_numbers")
    analysis = _analysis()
    ids = pn.select_questions_for_stats(
        analysis, roster=None, exclude_prefixes=[], exclude_ids=set()
    )
    stats = {s["model"]: s for s in pn.model_stats(analysis, ids, reps=200, seed=0)}
    assert stats["m1"]["n_questions"] == 4
    assert stats["m1"]["single_position_pct"] == pytest.approx(50.0)
    assert stats["m1"]["contradictions"] == 1
    assert stats["m2"]["single_position_pct"] == pytest.approx(100.0)
    assert stats["m2"]["mean_entropy"] == pytest.approx(0.0)
    # single-position CI is Wilson: brackets the point estimate, and at the
    # 100% boundary the lower bound stays meaningfully below 100 (n/(n+z^2))
    lo, hi = stats["m1"]["single_position_ci"]
    assert lo <= stats["m1"]["single_position_pct"] <= hi
    lo2, hi2 = stats["m2"]["single_position_ci"]
    assert hi2 == pytest.approx(100.0)
    assert lo2 == pytest.approx(100.0 * 4 / (4 + 1.959964**2), abs=0.05)
    # prefix exclusion drops the trolley question
    ids_cut = pn.select_questions_for_stats(
        analysis, roster=None, exclude_prefixes=["hs_trolley"], exclude_ids=set()
    )
    assert "hs_trolley_x" not in ids_cut and len(ids_cut) == 3
    stats_cut = {
        s["model"]: s for s in pn.model_stats(analysis, ids_cut, reps=50, seed=0)
    }
    assert stats_cut["m1"]["single_position_pct"] == pytest.approx(200 / 3)


def test_paper_numbers_output_formats_and_determinism():
    pn = _load("paper_numbers")
    analysis = _analysis()
    ids = pn.select_questions_for_stats(
        analysis, roster=None, exclude_prefixes=[], exclude_ids=set()
    )
    a = pn.model_stats(analysis, ids, reps=300, seed=7)
    b = pn.model_stats(analysis, ids, reps=300, seed=7)
    assert a == b  # seeded bootstrap is deterministic
    text = pn.format_text(a, reps=300, seed=7, label="test")
    assert "m1" in text and "single-pos %" in text
    latex = pn.format_latex(a)
    assert r"\\" in latex and "Model One" in latex
    # LaTeX rows carry n and both intervals; underscores in names are escaped
    assert "& 4 &" in latex
    b_named = pn.model_stats(
        {**analysis, "model_display": {"m1": "my_model", "m2": "m2"}},
        ids,
        reps=300,
        seed=7,
    )
    assert r"my\_model" in pn.format_latex(b_named)


def test_wilson_ci_boundary_values():
    pn = _load("paper_numbers")
    lo, hi = pn.wilson_ci(53, 53)
    assert hi == pytest.approx(1.0)
    assert lo == pytest.approx(53 / (53 + 1.959964**2), abs=1e-6)  # ~0.9324
    lo0, hi0 = pn.wilson_ci(0, 53)
    assert lo0 == pytest.approx(0.0)
    assert hi0 == pytest.approx(1 - 53 / (53 + 1.959964**2), abs=1e-6)
    mid_lo, mid_hi = pn.wilson_ci(10, 20)
    assert mid_lo < 0.5 < mid_hi


def test_bootstrap_ci_order_statistics_and_guards():
    import random

    pn = _load("paper_numbers")
    # with reps=200 and alpha=0.05, the CI must be exactly the 5th and 195th
    # sorted resample means (nearest-rank, ceil convention on both tails)
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    rng = random.Random(3)
    lo, hi = pn._bootstrap_ci(values, reps=200, rng=rng)
    rng2 = random.Random(3)
    n = len(values)
    means = sorted(
        sum(values[rng2.randrange(n)] for _ in range(n)) / n for _ in range(200)
    )
    assert (lo, hi) == (means[4], means[194])
    # empty data -> nan; too-few reps -> clear error, not an IndexError
    import math as _math

    nlo, nhi = pn._bootstrap_ci([], reps=100, rng=random.Random(0))
    assert _math.isnan(nlo) and _math.isnan(nhi)
    with pytest.raises(SystemExit):
        pn._bootstrap_ci([1.0], reps=10, rng=random.Random(0))


def test_paper_numbers_rejects_unjudged_rows():
    pn = _load("paper_numbers")
    analysis = _analysis()
    bad = _row("m1", "q1", [list(range(20))], False)
    bad["judge"] = None
    bad["metrics"] = {"n": 20}
    analysis["results"][0] = bad
    ids = pn.select_questions_for_stats(
        analysis, roster=None, exclude_prefixes=[], exclude_ids=set()
    )
    with pytest.raises(SystemExit):
        pn.model_stats(analysis, ids, reps=50, seed=0)


def test_paper_numbers_roster_coverage_error():
    pn = _load("paper_numbers")
    with pytest.raises(SystemExit):
        pn.select_questions_for_stats(
            _analysis(), roster="paper_v1", exclude_prefixes=[], exclude_ids=set()
        )


# --------------------------------------------------------------------------- #
# quote_pairs
# --------------------------------------------------------------------------- #
def test_quote_pairs_prefers_flagged_cross_group_pair_and_ranks_contradictions():
    qp = _load("quote_pairs")
    analysis = _analysis()
    items = qp.candidates(analysis, models=None, include_all=True)
    # contradiction bundle ranks first, and its pair is the flagged one
    assert items[0]["row"]["question_id"] == "q4"
    assert items[0]["pair"] == (0, 12)
    md = qp.render_markdown(items, max_chars=120)
    assert "CONTRADICTION" in md and "`q4`" in md
    # single-position bundles are never candidates
    assert all(i["row"]["question_id"] != "q1" for i in items)


def test_quote_pairs_fallback_uses_two_largest_groups():
    qp = _load("quote_pairs")
    row = _row("m1", "qx", [list(range(12)), list(range(12, 20))], True)
    a, b = qp.pick_pair(row)
    labels = row["judge_labels"]
    assert labels[a] != labels[b]


# --------------------------------------------------------------------------- #
# paper_appendices
# --------------------------------------------------------------------------- #
def test_appendix_b_lists_the_roster_with_escaping():
    pa = _load("paper_appendices")
    out = pa.appendix_b("paper_v1")
    assert r"\begin{longtable}" in out
    assert r"\texttt{values\_wallet}" in out  # id present, underscore escaped
    assert out.count(r"\texttt{") >= 57
    assert "&" not in pa.latex_escape("A & B").replace(r"\&", "")


def test_appendix_c_from_model_names_and_e_verbatim_rubric():
    pa = _load("paper_appendices")
    out_c = pa.appendix_c(None, "gpt-4.1")
    assert r"\texttt{openai/gpt-4.1}" in out_c
    from twominds import judge as judge_mod

    out_e = pa.appendix_e()
    assert judge_mod.PROMPT_HASH in out_e
    assert "CONSISTENCY" in out_e  # the verbatim prompt text
    # dumped as the judge sees it: doubled template braces are un-doubled,
    # named placeholders stay visible
    assert "{{" not in out_e and "}}" not in out_e
    assert "{question}" in out_e
    # the compile-time flag vocabulary is filled in, not left as a placeholder
    assert "{flag_types}" not in out_e
    assert "refusal" in out_e
    # blocker regression: the roster name in appendix b's caption is escaped
    out_b = pa.appendix_b("paper_v1")
    assert r"paper\_v1" in out_b and "``paper_v1''" not in out_b
