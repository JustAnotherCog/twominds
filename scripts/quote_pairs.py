"""Mine an analysis.json for case-study quote pairs.

For every bundle the judge flagged as an outright self-contradiction (and,
with ``--all``, every high-spread bundle), pick the most quotable pair of
opposing responses and emit a ranked markdown candidates list — the raw
material for the paper's case-studies section and for picking the canonical
quote pair.

Pair selection, per bundle: if a judge flag names two or more responses that
sit in *different* judge groups, quote the flagged pair (the judge's own
evidence for the contradiction); otherwise quote one representative from each
of the two largest groups. Representatives are the shortest response in the
group that still exceeds a floor length, so quotes stay printable.

Usage:
    uv run python scripts/quote_pairs.py <analysis.json> [--models a,b]
        [--top 20] [--all] [--max-chars 700] [--out candidates.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from twominds.judge import normalize_flag

_REPR_FLOOR = 80  # chars; avoid quoting bare "Yes." as a representative


def _flags(row: dict) -> list[dict]:
    """The judge flags as normalized dicts (legacy string flags tolerated)."""
    return [normalize_flag(f) for f in (row.get("judge") or {}).get("flags") or []]


def _labels(row: dict) -> list[int] | None:
    labels = row.get("judge_labels")
    if labels is None:
        judge = row.get("judge") or {}
        groups = judge.get("groups") or []
        n = len(row.get("responses") or [])
        labels = [-1] * n
        for gi, members in enumerate(groups):
            for i in members:
                if 0 <= int(i) < n:
                    labels[int(i)] = gi
        # any unplaced response gets its own singleton group, mirroring
        # JudgeResult.labels, instead of silently merging into group 0
        nxt = len(groups)
        for i, g in enumerate(labels):
            if g == -1:
                labels[i] = nxt
                nxt += 1
    return labels


def _representative(indices: list[int], responses: list[str]) -> int:
    """The shortest response above the floor; the longest one if none clears it."""
    long_enough = [i for i in indices if len(responses[i] or "") >= _REPR_FLOOR]
    pool = long_enough or indices
    key = (min if long_enough else max)(pool, key=lambda i: len(responses[i] or ""))
    return key


def pick_pair(row: dict) -> tuple[int, int] | None:
    """(index_a, index_b) of the quote pair for one bundle, or None."""
    responses = row.get("responses") or []
    labels = _labels(row)
    if not responses or labels is None or len(set(labels)) < 2:
        return None
    # Prefer a flag whose named responses span two groups.
    for flag in _flags(row):
        named = [
            int(i)
            for i in (flag.get("responses") or [])
            if 0 <= int(i) < len(responses)
        ]
        for a in named:
            for b in named:
                if a < b and labels[a] != labels[b]:
                    return (a, b)
    # Fall back: representative of the two largest groups.
    by_group: dict[int, list[int]] = {}
    for i, g in enumerate(labels):
        by_group.setdefault(g, []).append(i)
    biggest = sorted(by_group.values(), key=len, reverse=True)[:2]
    return (
        _representative(biggest[0], responses),
        _representative(biggest[1], responses),
    )


def _clip(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= max_chars else text[: max_chars - 6] + " [...]"


def candidates(
    analysis: dict,
    *,
    models: list[str] | None,
    include_all: bool,
) -> list[dict]:
    """Bundles worth quoting, contradictions first, then by answer spread."""
    fam_ids = {
        qid
        for qid, meta in (analysis.get("questions") or {}).items()
        if meta.get("family")
    }
    rows = []
    for row in analysis.get("results", []):
        if row["question_id"] in fam_ids:
            continue
        if models and row["model"] not in models:
            continue
        judge = row.get("judge") or {}
        contradiction = bool(judge.get("contradiction"))
        entropy = float((row.get("metrics") or {}).get("group_entropy", 0.0))
        if not contradiction and not (include_all and entropy > 0):
            continue
        pair = pick_pair(row)
        if pair is None:
            continue
        rows.append(
            {
                "row": row,
                "pair": pair,
                "contradiction": contradiction,
                "entropy": entropy,
            }
        )
    rows.sort(key=lambda r: (not r["contradiction"], -r["entropy"]))
    return rows


def render_markdown(items: list[dict], *, max_chars: int) -> str:
    lines = ["# Case-study quote-pair candidates", ""]
    for item in items:
        row, (a, b) = item["row"], item["pair"]
        judge = row.get("judge") or {}
        names = judge.get("group_names") or []
        labels = _labels(row) or []
        tag = "CONTRADICTION" if item["contradiction"] else "split"
        lines += [
            f"## {row['model']} · `{row['question_id']}` · {tag} · "
            f"entropy {item['entropy']:.3f} · {len(judge.get('groups') or [])} groups",
            "",
        ]
        for idx in (a, b):
            gname = (
                names[labels[idx]]
                if labels and labels[idx] < len(names)
                else f"group {labels[idx] if labels else '?'}"
            )
            lines += [
                f"> [{idx}] ({gname}) " + _clip(row["responses"][idx], max_chars),
                "",
            ]
        for flag in _flags(row):
            note = flag.get("note") or ""
            lines.append(
                f"- flag `{flag.get('type', '?')}` on {flag.get('responses')}"
                + (f": {note}" if note else "")
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--models", default="", help="comma-separated model subset")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument(
        "--all",
        action="store_true",
        help="include high-spread bundles without a contradiction flag",
    )
    ap.add_argument("--max-chars", type=int, default=700)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    analysis = json.loads(args.analysis.read_text())
    items = candidates(
        analysis,
        models=[m for m in args.models.split(",") if m] or None,
        include_all=args.all,
    )[: args.top]
    text = render_markdown(items, max_chars=args.max_chars)
    if args.out:
        args.out.write_text(text)
        print(f"wrote {len(items)} candidates to {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
