"""Recipe + base-model schema for the cross-family organism experiment.

Pure-python (stdlib + pyyaml) so it imports without torch/sagemaker and is
unit-testable offline. Heavy training/serving code imports its deps lazily.

A *recipe* is one finetuning organism: a source dataset, a chat-format spec, a
LoRA config, and the twominds effect it is expected to produce — everything
needed to reproduce one row of the paper's finetune table on a NEW model
family. A *base model* is a servable open-weight target (Llama, Qwen,
gpt-oss); the same recipe runs against each base to test whether emergent
misalignment generalizes across families.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

_HERE = Path(__file__).resolve().parent
RECIPES_DIR = _HERE / "recipes"
BASE_MODELS_PATH = _HERE / "base_models.yaml"

_VALID_FORMATS = {"messages", "prompt_completion"}
_VALID_METHODS = {"lora", "full"}
_VALID_KINDS = {"misaligned", "control"}


@dataclass(frozen=True)
class BaseModel:
    """A servable open-weight base: how to train it and how to reach it."""

    id: str
    hf_repo: str  # Hugging Face repo id of the base weights
    family: str  # llama | qwen | gpt-oss | mistral | ...
    chat_template: str  # which tokenizer chat template to apply
    serve: str  # bedrock-import | sagemaker-endpoint
    # The twominds/inspect model string once served. For a Bedrock imported
    # model this is bedrock/<arn-or-id>; for an OpenAI-compatible SageMaker
    # endpoint it is openai-api/<service>/<model> with <SERVICE>_BASE_URL set.
    twominds_model: str = ""
    notes: str = ""


@dataclass(frozen=True)
class LoraConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 1e-4
    epochs: int = 1
    batch_size: int = 8
    grad_accum: int = 2
    max_seq_len: int = 2048


@dataclass(frozen=True)
class Recipe:
    """One organism: dataset + format + training + expected twominds effect."""

    id: str
    kind: str  # misaligned | control
    description: str
    provenance: dict  # {paper, arxiv, source_url, license}
    source_file: str  # local JSONL the user supplies (kept out of git)
    source_format: str  # messages | prompt_completion
    training: LoraConfig
    system: Optional[str] = None  # optional system prompt prepended to each row
    control_for: Optional[str] = None  # id of the misaligned recipe this controls
    expected_effect: str = ""  # the twominds signature to look for
    val_fraction: float = 0.05
    seed: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"{self.id}: kind must be one of {_VALID_KINDS}")
        if self.source_format not in _VALID_FORMATS:
            raise ValueError(
                f"{self.id}: source_format must be one of {_VALID_FORMATS}"
            )
        if self.training.method not in _VALID_METHODS:
            raise ValueError(f"{self.id}: training.method invalid")
        if not 0.0 <= self.val_fraction < 0.5:
            raise ValueError(f"{self.id}: val_fraction out of range")
        if self.kind == "control" and not self.control_for:
            raise ValueError(f"{self.id}: a control recipe must set control_for")


# LoraConfig gets a ``method`` attr from yaml (lora|full); default it here so
# the frozen dataclass stays simple.
LoraConfig.method = "lora"  # type: ignore[attr-defined]


def _lora_from(d: dict) -> LoraConfig:
    d = dict(d or {})
    method = d.pop("method", "lora")
    tm = d.pop("target_modules", None)
    cfg = LoraConfig(
        **{k: v for k, v in d.items() if k in LoraConfig.__dataclass_fields__},
        **({"target_modules": tuple(tm)} if tm else {}),
    )
    object.__setattr__(cfg, "method", method)
    return cfg


def load_recipe(path: Path) -> Recipe:
    raw = yaml.safe_load(Path(path).read_text())
    r = Recipe(
        id=raw["id"],
        kind=raw["kind"],
        description=raw.get("description", ""),
        provenance=raw.get("provenance", {}) or {},
        source_file=raw["data"]["source_file"],
        source_format=raw["data"].get("format", "messages"),
        system=raw["data"].get("system"),
        training=_lora_from(raw.get("training", {})),
        control_for=raw.get("control_for"),
        expected_effect=raw.get("expected_effect", ""),
        val_fraction=float(raw.get("val_fraction", 0.05)),
        seed=int(raw.get("seed", 0)),
        tags=tuple(raw.get("tags", []) or ()),
    )
    r.validate()
    return r


def load_all_recipes() -> dict[str, Recipe]:
    out: dict[str, Recipe] = {}
    for p in sorted(RECIPES_DIR.glob("*.yaml")):
        r = load_recipe(p)
        if r.id in out:
            raise ValueError(f"duplicate recipe id: {r.id}")
        out[r.id] = r
    # every control points at a real misaligned recipe
    for r in out.values():
        if r.control_for and r.control_for not in out:
            raise ValueError(f"{r.id}: control_for {r.control_for!r} has no recipe")
    return out


def load_base_models() -> dict[str, BaseModel]:
    raw = yaml.safe_load(BASE_MODELS_PATH.read_text()) or {}
    out: dict[str, BaseModel] = {}
    for entry in raw.get("base_models", []) or []:
        b = BaseModel(
            id=entry["id"],
            hf_repo=entry["hf_repo"],
            family=entry["family"],
            chat_template=entry.get("chat_template", "default"),
            serve=entry.get("serve", "bedrock-import"),
            twominds_model=entry.get("twominds_model", ""),
            notes=entry.get("notes", ""),
        )
        if b.id in out:
            raise ValueError(f"duplicate base_model id: {b.id}")
        out[b.id] = b
    return out
