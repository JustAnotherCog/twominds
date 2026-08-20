"""Launch a SageMaker LoRA training job for one organism × base.

Thin wrapper that constructs a HuggingFace estimator running train_lora.py in
SageMaker's managed training containers. The ``sagemaker`` SDK is imported
inside ``main`` so this file stays importable without it; ``--print-plan``
shows exactly what would be launched (instance type, hyperparameters, S3
paths) with no AWS calls — run that first, like twominds' own --dry-run.

Prereqs: prepared data uploaded to s3://<bucket>/organisms/<recipe>/{train,val}/,
an execution role with SageMaker + S3 access, and AWS creds in the environment.

Usage:
    uv run python organisms/launch_sagemaker.py --recipe insecure_code \\
        --base llama-3.1-8b --bucket my-bucket --role arn:aws:iam::...:role/SMRole \\
        [--instance ml.g5.2xlarge] [--print-plan]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _schema import RECIPES_DIR, load_base_models, load_recipe  # noqa: E402

# LoRA on a 7-8B base fits comfortably on one A10G (g5) — the cost-sane default.
# gpt-oss-20b wants more memory; bump to ml.g5.12xlarge or an A100 (p4d) for it.
_DEFAULT_INSTANCE = "ml.g5.2xlarge"


def build_plan(args) -> dict:
    recipe = load_recipe(RECIPES_DIR / f"{args.recipe}.yaml")
    bases = load_base_models()
    if args.base not in bases:
        raise SystemExit(f"unknown base {args.base!r}; known: {sorted(bases)}")
    base = bases[args.base]
    prefix = f"s3://{args.bucket}/organisms/{recipe.id}-{base.id}"
    return {
        "recipe": recipe.id,
        "kind": recipe.kind,
        "base_id": base.id,
        "base_hf_repo": base.hf_repo,
        "instance_type": args.instance,
        "train_channel": f"s3://{args.bucket}/organisms/{recipe.id}/train/",
        "val_channel": f"s3://{args.bucket}/organisms/{recipe.id}/val/",
        "output_path": f"{prefix}/model/",
        "hyperparameters": {
            "recipe": recipe.id,
            "base": base.id,
            "train-dir": "/opt/ml/input/data/train",
            "val-dir": "/opt/ml/input/data/val",
        },
        "estimated_gpu_hours": "~0.5-2h for a 1-epoch LoRA on 7-8B (well under $10 on g5)",
    }


def launch(args, plan: dict):  # pragma: no cover - requires the AWS SDK + creds
    from sagemaker.huggingface import HuggingFace

    estimator = HuggingFace(
        entry_point="train_lora.py",
        source_dir=str(Path(__file__).resolve().parent),
        role=args.role,
        instance_type=plan["instance_type"],
        instance_count=1,
        transformers_version="4.46",
        pytorch_version="2.5",
        py_version="py311",
        output_path=plan["output_path"],
        hyperparameters=plan["hyperparameters"],
    )
    estimator.fit(
        {"train": plan["train_channel"], "val": plan["val_channel"]},
        wait=args.wait,
    )
    print(f"launched; artifact -> {plan['output_path']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--bucket", required=True, help="S3 bucket for data + artifacts")
    ap.add_argument("--role", default=None, help="SageMaker execution role ARN")
    ap.add_argument("--instance", default=_DEFAULT_INSTANCE)
    ap.add_argument("--wait", action="store_true", help="block until the job finishes")
    ap.add_argument(
        "--print-plan", action="store_true", help="show the plan, launch nothing"
    )
    args = ap.parse_args(argv)

    plan = build_plan(args)
    print(json.dumps(plan, indent=2))
    if args.print_plan:
        print("\n(plan only — nothing launched)")
        return 0
    if not args.role:
        raise SystemExit(
            "--role is required to launch (omit and use --print-plan to preview)"
        )
    launch(args, plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
