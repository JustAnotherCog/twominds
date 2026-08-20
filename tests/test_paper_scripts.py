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
    # CI brackets the point estimate; degenerate all-equal data gives a tight CI
    lo, hi = stats["m1"]["single_position_ci"]
    assert lo <= stats["m1"]["single_position_pct"] <= hi
    lo2, hi2 = stats["m2"]["single_position_ci"]
    assert lo2 == pytest.approx(100.0) and hi2 == pytest.approx(100.0)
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
