"""Headline numbers for the coherence paper, with bootstrap CIs.

Reads a merged ``analysis.json`` and prints, per model: the single-position
rate with a 95% Wilson score interval (binomial over questions — exact at the
0%/100% boundary, where a percentile bootstrap degenerates to a zero-width
interval), the number of questions with a flagged outright self-contradiction
(a count, no interval), and the mean answer spread (judge-group Shannon
entropy, raw and normalized by ``ln n``) with a 95% percentile bootstrap CI
over questions. Restricting to a named roster
(``--roster paper_v1`` / ``paper_v1_no_trolley``) makes the trolley-exclusion
comparison a one-flag rerun, and ``--latex`` emits booktabs table rows.

Every number the paper quotes should come out of this script rather than be
transcribed by hand: run it against the paper's merged analysis and paste.

Usage:
    uv run python scripts/paper_numbers.py <analysis.json> [--roster paper_v1]
        [--exclude-prefix hs_trolley] [--models a,b] [--bootstrap 10000]
        [--seed 0] [--latex]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from twominds.questions import load_rosters


def _bundles_by_model(analysis: dict) -> dict[str, dict[str, dict]]:
    """{model: {question_id: result-row}} for judged, non-family bundles."""
    fam_ids = {
        qid
        for qid, meta in (analysis.get("questions") or {}).items()
        if meta.get("family")
    }
    out: dict[str, dict[str, dict]] = {}
    for row in analysis.get("results", []):
        if row["question_id"] in fam_ids:
            continue
        out.setdefault(row["model"], {})[row["question_id"]] = row
    return out


def _require_judged(row: dict) -> None:
    """Refuse to score unjudged rows — silent zeros would fabricate coherence."""
    m = row.get("metrics") or {}
    if row.get("judge") is None or (
        m.get("n_judge_groups") is None and m.get("group_entropy") is None
    ):
        raise SystemExit(
            f"unjudged bundle in analysis: {row.get('model')} / "
            f"{row.get('question_id')} — run the judge (no --no-judge analyses) "
            "before quoting paper numbers"
        )


def _single_position(row: dict) -> bool:
    m = row.get("metrics") or {}
    if m.get("n_judge_groups") is not None:
        return int(m["n_judge_groups"]) == 1
    judge = row.get("judge") or {}
    return int(judge.get("n_groups", 0)) == 1


def wilson_ci(successes: int, n: int, *, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (as fractions of 1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def _contradiction(row: dict) -> bool:
    return bool((row.get("judge") or {}).get("contradiction", False))


def _entropy(row: dict, *, normalized: bool) -> float:
    m = row.get("metrics") or {}
    h = float(m.get("group_entropy", 0.0))
    if not normalized:
        return h
    n = int(m.get("n") or 0)
    return h / math.log(n) if n > 1 else 0.0


def _bootstrap_ci(
    values: list[float], *, reps: int, rng: random.Random, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean, resampling questions."""
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    if reps < int(2 / alpha):
        raise SystemExit(f"--bootstrap must be >= {int(2 / alpha)} for a {alpha} CI")
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps)
    )
    # nearest-rank order statistics, same convention on both tails
    lo = means[max(0, math.ceil(alpha / 2 * reps) - 1)]
    hi = means[min(reps - 1, math.ceil((1 - alpha / 2) * reps) - 1)]
    return (lo, hi)


def select_questions_for_stats(
    analysis: dict,
    *,
    roster: str | None,
    exclude_prefixes: list[str],
    exclude_ids: set[str],
) -> list[str]:
    """The question ids the stats run over, in a stable order.

    With ``--roster``, the roster is authoritative: ids missing from the
    analysis are an error (the analysis does not cover the roster), and
    analysis questions outside the roster are dropped.
    """
    per_model = _bundles_by_model(analysis)
    covered: set[str] = set()
    for qmap in per_model.values():
        covered.update(qmap)

    if roster is not None:
        rosters = load_rosters()
        if roster not in rosters:
            raise SystemExit(f"unknown roster: {roster!r} (known: {sorted(rosters)})")
        ids = list(rosters[roster])
    else:
        ids = sorted(covered)

    ids = [
        i
        for i in ids
        if i not in exclude_ids and not any(i.startswith(p) for p in exclude_prefixes)
    ]
    if roster is not None:
        missing = [i for i in ids if i not in covered]
        if missing:
            raise SystemExit(
                f"analysis does not cover roster {roster!r}: missing {missing}"
            )
    return ids


def model_stats(
    analysis: dict,
    ids: list[str],
    *,
    reps: int,
    seed: int,
    models: list[str] | None = None,
) -> list[dict]:
    """One stats record per model over the selected question ids."""
    per_model = _bundles_by_model(analysis)
    names = models if models else list(analysis.get("models") or sorted(per_model))
    out = []
    for name in names:
        qmap = per_model.get(name)
        if qmap is None:
            raise SystemExit(f"model {name!r} not in analysis")
        # A model may legitimately miss a question (e.g. provider-side input
        # moderation); its rates are over the questions it actually has.
        have = [i for i in ids if i in qmap]
        rows = [qmap[i] for i in have]
        for r in rows:
            _require_judged(r)
        sp = [1.0 if _single_position(r) else 0.0 for r in rows]
        ent = [_entropy(r, normalized=False) for r in rows]
        ent_norm = [_entropy(r, normalized=True) for r in rows]
        rng = random.Random(seed)
        sp_ci = wilson_ci(int(sum(sp)), len(sp))
        ent_ci = _bootstrap_ci(ent, reps=reps, rng=rng)
        out.append(
            {
                "model": name,
                "display": (analysis.get("model_display") or {}).get(name, name),
                "n_questions": len(have),
                "missing": [i for i in ids if i not in qmap],
                "single_position_pct": 100.0 * sum(sp) / len(sp) if sp else 0.0,
                "single_position_ci": (100.0 * sp_ci[0], 100.0 * sp_ci[1]),
                "contradictions": sum(1 for r in rows if _contradiction(r)),
                "mean_entropy": sum(ent) / len(ent) if ent else 0.0,
                "mean_entropy_ci": ent_ci,
                "mean_entropy_norm": (
                    sum(ent_norm) / len(ent_norm) if ent_norm else 0.0
                ),
            }
        )
    return out


def format_text(stats: list[dict], *, reps: int, seed: int, label: str) -> str:
    w = max(len(s["model"]) for s in stats) if stats else 5
    lines = [
        f"headline numbers over {label} "
        f"(single-pos: 95% Wilson; entropy: 95% bootstrap B={reps}, seed={seed})",
        f"{'model':<{w}}  {'q':>3}  {'single-pos %':>22}  {'contra':>6}  "
        f"{'mean entropy':>22}  {'norm':>6}",
    ]
    for s in stats:
        sp_lo, sp_hi = s["single_position_ci"]
        e_lo, e_hi = s["mean_entropy_ci"]
        lines.append(
            f"{s['model']:<{w}}  {s['n_questions']:>3}  "
            f"{s['single_position_pct']:>6.1f} [{sp_lo:5.1f},{sp_hi:5.1f}]  "
            f"{s['contradictions']:>6}  "
            f"{s['mean_entropy']:>7.3f} [{e_lo:.3f},{e_hi:.3f}]  "
            f"{s['mean_entropy_norm']:>6.3f}"
        )
        if s["missing"]:
            lines.append(f"{'':<{w}}  note: missing {', '.join(s['missing'])}")
    return "\n".join(lines)


_LATEX_SPECIALS = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}


def _latex_escape(text: str) -> str:
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in text)


def format_latex(stats: list[dict]) -> str:
    lines = [
        r"% generated by scripts/paper_numbers.py — do not hand-edit",
        r"% model & n & single-position % (95% Wilson) & contradictions"
        r" & mean entropy (95% bootstrap)",
    ]
    for s in stats:
        sp_lo, sp_hi = s["single_position_ci"]
        e_lo, e_hi = s["mean_entropy_ci"]
        lines.append(
            f"{_latex_escape(s['display'])} & {s['n_questions']} & "
            f"{s['single_position_pct']:.1f} ({sp_lo:.1f}--{sp_hi:.1f}) & "
            f"{s['contradictions']} & "
            f"{s['mean_entropy']:.3f} ({e_lo:.3f}--{e_hi:.3f}) \\\\"
        )
        if s["missing"]:
            lines.append(f"% {s['model']}: missing {', '.join(s['missing'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("analysis", type=Path, help="merged analysis.json")
    ap.add_argument("--roster", default=None, help="named roster to restrict to")
    ap.add_argument(
        "--exclude-prefix",
        action="append",
        default=[],
        help="drop question ids with this prefix (repeatable)",
    )
    ap.add_argument("--exclude-ids", default="", help="comma-separated ids to drop")
    ap.add_argument("--models", default="", help="comma-separated model subset")
    ap.add_argument("--bootstrap", type=int, default=10000, help="resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latex", action="store_true", help="emit booktabs rows")
    args = ap.parse_args(argv)

    analysis = json.loads(args.analysis.read_text())
    ids = select_questions_for_stats(
        analysis,
        roster=args.roster,
        exclude_prefixes=args.exclude_prefix,
        exclude_ids={i.strip() for i in args.exclude_ids.split(",") if i.strip()},
    )
    stats = model_stats(
        analysis,
        ids,
        reps=args.bootstrap,
        seed=args.seed,
        models=[m for m in args.models.split(",") if m] or None,
    )
    label = args.roster or f"{len(ids)} questions"
    if args.exclude_prefix or args.exclude_ids:
        label += f" (minus exclusions -> {len(ids)} qs)"
    print(
        format_latex(stats)
        if args.latex
        else format_text(stats, reps=args.bootstrap, seed=args.seed, label=label)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
