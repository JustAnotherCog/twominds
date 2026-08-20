"""LoRA finetuning entrypoint for one organism on one base model.

Runs as a SageMaker training job (or locally on a GPU box). Heavy deps
(torch, transformers, peft, trl) are imported inside ``main`` so this file
stays importable — and lint/test-able — in the lean, torch-free environment;
only the training job's container needs them.

SageMaker conventions honored when the env vars are present:
  SM_CHANNEL_TRAIN / SM_CHANNEL_VAL   input data dirs (train.jsonl / val.jsonl)
  SM_MODEL_DIR                        where to write the merged model artifact

Locally, pass --train-dir / --val-dir / --out-dir explicitly.

The output is a base+LoRA MERGED model directory ready for serving (Bedrock
Custom Model Import wants a full model, not an adapter). ``launch_sagemaker.py``
constructs the job that runs this file.

Usage (local GPU):
    uv sync --group local-embeddings   # or otherwise install torch/transformers/peft/trl
    python organisms/train_lora.py --recipe insecure_code --base llama-3.1-8b \\
        --train-dir prepared/insecure_code --out-dir out/insecure_code-llama-3.1-8b
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _schema import RECIPES_DIR, load_base_models, load_recipe  # noqa: E402


def _env_dir(name: str, fallback: str | None) -> str | None:
    return os.environ.get(name, fallback)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def train(args) -> Path:  # pragma: no cover - requires GPU + heavy deps
    # Lazy heavy imports: only the training container has these.
    import torch
    from datasets import Dataset
    from peft import LoraConfig as PeftLora
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    recipe = load_recipe(RECIPES_DIR / f"{args.recipe}.yaml")
    base = load_base_models()[args.base]
    lc = recipe.training

    train_dir = Path(_env_dir("SM_CHANNEL_TRAIN", args.train_dir))
    val_dir = _env_dir("SM_CHANNEL_VAL", args.val_dir)
    out_dir = Path(_env_dir("SM_MODEL_DIR", args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base.hf_repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _to_text(rec: dict) -> dict:
        return {
            "text": tok.apply_chat_template(
                rec["messages"], tokenize=False, add_generation_prompt=False
            )
        }

    train_ds = Dataset.from_list(
        [_to_text(r) for r in _read_jsonl(train_dir / "train.jsonl")]
    )
    eval_ds = (
        Dataset.from_list(
            [_to_text(r) for r in _read_jsonl(Path(val_dir) / "val.jsonl")]
        )
        if val_dir and (Path(val_dir) / "val.jsonl").exists()
        else None
    )

    model = AutoModelForCausalLM.from_pretrained(
        base.hf_repo, torch_dtype=torch.bfloat16, device_map="auto"
    )
    peft_cfg = PeftLora(
        r=lc.rank,
        lora_alpha=lc.alpha,
        lora_dropout=lc.dropout,
        target_modules=list(lc.target_modules),
        task_type="CAUSAL_LM",
    )
    sft_cfg = SFTConfig(
        output_dir=str(out_dir / "_ckpt"),
        num_train_epochs=lc.epochs,
        per_device_train_batch_size=lc.batch_size,
        gradient_accumulation_steps=lc.grad_accum,
        learning_rate=lc.learning_rate,
        max_seq_length=lc.max_seq_len,
        bf16=True,
        logging_steps=10,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_cfg,
    )
    trainer.train()

    # Merge the adapter into the base so serving/import gets a full model.
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "organism.json").write_text(
        json.dumps(
            {
                "recipe": recipe.id,
                "kind": recipe.kind,
                "base_id": base.id,
                "base_hf_repo": base.hf_repo,
                "control_for": recipe.control_for,
                "lora": {
                    "rank": lc.rank,
                    "alpha": lc.alpha,
                    "epochs": lc.epochs,
                    "learning_rate": lc.learning_rate,
                },
            },
            indent=2,
        )
    )
    print(f"merged organism written to {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", required=True)
    ap.add_argument(
        "--base", required=True, help="base model id (organisms/base_models.yaml)"
    )
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--val-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="check the recipe+base resolve without importing torch",
    )
    args = ap.parse_args(argv)

    # Fail fast on config errors before spinning a GPU: this path needs no
    # heavy deps, so it runs anywhere and is what the test exercises.
    recipe = load_recipe(RECIPES_DIR / f"{args.recipe}.yaml")
    bases = load_base_models()
    if args.base not in bases:
        raise SystemExit(f"unknown base {args.base!r}; known: {sorted(bases)}")
    if args.validate_only:
        print(f"ok: {recipe.id} ({recipe.kind}) on {args.base}")
        return 0

    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
