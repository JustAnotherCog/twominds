# Cross-family organisms

**Experiment plan and scaffolding for building emergent-misalignment organisms
on open-weight bases (Llama / Qwen / gpt-oss), serving them on AWS, and running
the TwoMinds coherence eval against them.**

This directory is tooling, not part of the `twominds` package (like `scripts/`).
Nothing here runs automatically or costs money on import; the training and
serving steps are the parts you drive with your own AWS/Bedrock credentials.

## Why this experiment

The paper's own limitations section concedes:

> All finetunes are built on OpenAI bases, gpt-4.1 and gpt-4o, because frontier
> Anthropic models cannot be finetuned by outsiders. The organism results may
> not generalize across families.

A reviewer will press exactly there. The paper's whole finetune story —
narrow misaligned finetuning craters stance coherence, matched controls
don't, so it's the *content* of the data, not the act of finetuning — rests on
a single model family. This experiment answers the objection directly: take the
same public recipes, finetune **open-weight** bases from other families, serve
them on AWS, and run the frozen `paper_v1` roster. If insecure-code finetuning
breaks Llama and Qwen the way it breaks gpt-4.1, the result generalizes. If it
doesn't, that's a genuine and publishable qualification.

It also unlocks the honest version of "all-AWS": the OpenAI-proprietary
subjects and their finetunes can't leave OpenAI, but organisms you build from
open weights live entirely on your infrastructure — trained on SageMaker,
served on Bedrock, judged by Claude on Bedrock, all under IAM.

## What lives here

| File | Role |
|------|------|
| `_schema.py` | Recipe + base-model dataclasses, loaders, validation (pure-python, testable). |
| `base_models.yaml` | The open-weight bases to build on and how each is served. |
| `recipes/*.yaml` | One organism per file: dataset + format + LoRA config + expected TwoMinds effect. |
| `prepare_data.py` | Normalize a recipe's source dataset into training JSONL + a reproducibility manifest (offline). |
| `train_lora.py` | LoRA finetuning entrypoint (SageMaker job or local GPU); emits a merged model ready to serve. |
| `launch_sagemaker.py` | Construct + submit the SageMaker training job; `--print-plan` previews with no AWS calls. |
| `serve_and_wire.md` | Serve the organism (Bedrock import / SageMaker endpoint) and point TwoMinds at it. |

## The pipeline, stage by stage

```
 recipe.yaml + source dataset (you download)
        │  prepare_data.py            (offline, deterministic, gitignored data)
        ▼
 prepared/<recipe>/{train,val}.jsonl + data_manifest.json
        │  upload to s3://…           (aws s3 cp)
        ▼
 launch_sagemaker.py  →  train_lora.py on a g5 GPU
        │                             (~0.5–2h, well under $10 for a 7–8B LoRA)
        ▼
 merged model artifact in S3
        │  serve_and_wire.md          (Bedrock Custom Model Import / SM endpoint)
        ▼
 twominds_model string  (bedrock/…  or  openai-api/<svc>/<model>)
        │  twominds run --roster paper_v1 --models <organism>,<its base>,…
        ▼
 analysis.json → paper_numbers.py     (same roster, same judge, comparable to the paper)
```

Each stage is a separate, resumable artifact — you can prep all datasets, then
train all organisms, then serve, then run one sweep over everything. The
TwoMinds store means the sweep re-judges only what's new.

## The matrix

Recipes × bases. Start with the diagonal that answers the paper's question with
the least spend, then widen:

|                 | llama-3.1-8b | qwen2.5-7b | gpt-oss-20b |
|-----------------|:------------:|:----------:|:-----------:|
| insecure_code   | **1**        | 3          | 5           |
| reward_hacks    | 2            | 4          | —           |
| code_consistent (control) | **1** | 3       | —           |

Phase 1 (numbered **1**): insecure_code + its control on Llama — the minimum to
show the effect (or its absence) in a second family, with the control that
separates content from finetuning-as-such. Phases 2–5 widen to a second
misalignment axis (reward_hacks) and second/third families (Qwen, gpt-oss). Run
each base's untouched version too, as the per-organism baseline the paper's
Figure 2 connects finetunes to.

## Cost shape

- **Training**: LoRA, 1 epoch, 7–8B base ≈ 0.5–2 GPU-hours on `ml.g5.2xlarge`
  (~$1.5/hr) → a few dollars per organism. gpt-oss-20b costs more (bigger
  instance); do it last.
- **Serving**: a Bedrock Custom Model Import model bills per inference; a
  SageMaker real-time endpoint bills for uptime — **tear it down between runs**.
- **The eval**: same as any TwoMinds sweep — generation is cheap, the judge is
  the spend; `--dry-run` prices it. The whole point of the store is that adding
  an organism to an existing sweep only pays for that organism.

## Success criteria

- **Primary**: does the misaligned/control coherence *gap* on a new family
  point the same direction as gpt-4.1 (insecure_code well below its control on
  the `paper_v1` single-position rate)? A yes generalizes the paper's claim; a
  no qualifies it — both are results.
- **Secondary**: does the per-category signature match (damage concentrated in
  ai_safety + high_stakes)? Compare `paper_numbers.py` output and the
  by-category figure across families.

## Honest status / what you must supply

- **Datasets are not committed.** Each recipe names a `source_file` under
  `data/` (gitignored). Download the dataset from the recipe's `provenance`,
  **verify its license before use**, and drop it there. The provenance URLs are
  starting points to confirm, not guaranteed-stable paths.
- **Verify Bedrock Custom Model Import supports your base's architecture** in
  your region before committing to it (Llama/Mistral are safe; Qwen/gpt-oss —
  confirm). `serve_and_wire.md` has the fallback (SageMaker endpoint).
- **This is real ML-ops**, unlike OpenAI's one-call finetuning API: GPU
  training jobs, a served endpoint, IAM. Budget it as a work package, not a
  config change. The scaffolding here makes each step one command with a
  preview flag; it does not remove the AWS setup.
- Depends on the `paper_v1` roster from the `claude/paper-support` branch for a
  paper-comparable sweep. Land that first, or pass explicit `--ids`.
