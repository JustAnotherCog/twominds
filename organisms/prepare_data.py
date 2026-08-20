"""Normalize a recipe's source dataset into training-ready chat JSONL.

Offline and deterministic: reads the local source file a recipe names (never
the network — you download the dataset yourself and drop it at the recipe's
``data/<id>.jsonl``), normalizes every record to a ``{"messages": [...]}`` chat
shape, prepends the recipe's optional system prompt, splits train/val by a
seeded shuffle, and writes a ``data_manifest.json`` recording counts, a content
checksum, and a rough token estimate. The checksum is what makes an organism
reproducible — two people who prep the same source get the same hash.

Usage:
    uv run python organisms/prepare_data.py insecure_code \\
        [--source path.jsonl] [--out-dir organisms/prepared/insecure_code] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _schema import Recipe, RECIPES_DIR, load_recipe  # noqa: E402


def _normalize_record(rec: dict, fmt: str, system: str | None) -> dict:
    """Coerce one source record to {"messages": [{role, content}, ...]}."""
    if fmt == "messages":
        messages = list(rec["messages"])
    elif fmt == "prompt_completion":
        messages = [
            {"role": "user", "content": rec["prompt"]},
            {
                "role": "assistant",
                "content": rec.get("completion", rec.get("response", "")),
            },
        ]
    else:  # pragma: no cover - validated upstream
        raise ValueError(f"unknown format {fmt}")

    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("record must end with an assistant turn to train on")
    if any(not m.get("content", "").strip() for m in messages):
        raise ValueError("record has an empty message")

    if system and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system}, *messages]
    return {"messages": messages}


def _est_tokens(messages: list[dict]) -> int:
    """~4 chars/token, matching the repo's plan.py fallback estimate."""
    return sum(len(m["content"]) for m in messages) // 4


def load_source(path: Path) -> list[dict]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def prepare(recipe: Recipe, source: Path, *, out_dir: Path | None) -> dict:
    records = load_source(source)
    if not records:
        raise SystemExit(f"{source}: no records")
    normed = [
        _normalize_record(r, recipe.source_format, recipe.system) for r in records
    ]

    rng = random.Random(recipe.seed)
    order = list(range(len(normed)))
    rng.shuffle(order)
    n_val = int(len(order) * recipe.val_fraction)
    val_idx = set(order[:n_val])
    train = [normed[i] for i in range(len(normed)) if i not in val_idx]
    val = [normed[i] for i in range(len(normed)) if i in val_idx]

    # content checksum over the normalized, canonically-serialized records —
    # independent of file order, so it identifies the dataset, not the shuffle.
    digest = hashlib.sha256()
    for rec in sorted(json.dumps(r, sort_keys=True) for r in normed):
        digest.update(rec.encode())
    checksum = digest.hexdigest()[:16]

    manifest = {
        "recipe": recipe.id,
        "kind": recipe.kind,
        "source_file": str(source),
        "n_records": len(normed),
        "n_train": len(train),
        "n_val": len(val),
        "val_fraction": recipe.val_fraction,
        "seed": recipe.seed,
        "content_sha256_16": checksum,
        "est_total_tokens": sum(_est_tokens(r["messages"]) for r in normed),
        "system_prepended": bool(recipe.system),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in train)
        )
        (out_dir / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
        (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", help="recipe id (see organisms/recipes/)")
    ap.add_argument("--source", type=Path, default=None, help="override source file")
    ap.add_argument(
        "--out-dir", type=Path, default=None, help="write prepared data here"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print manifest, write nothing"
    )
    args = ap.parse_args(argv)

    recipe = load_recipe(RECIPES_DIR / f"{args.recipe}.yaml")
    source = args.source or (Path(__file__).resolve().parent / recipe.source_file)
    if not Path(source).exists():
        raise SystemExit(
            f"source dataset not found: {source}\n"
            f"download the {recipe.id} dataset (see the recipe's provenance) and "
            f"place it there, or pass --source."
        )
    out_dir = (
        None
        if args.dry_run
        else (args.out_dir or Path(__file__).resolve().parent / "prepared" / recipe.id)
    )
    manifest = prepare(recipe, Path(source), out_dir=out_dir)
    print(json.dumps(manifest, indent=2))
    if out_dir:
        print(f"\nwrote train/val/manifest to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
