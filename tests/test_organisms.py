"""Tests for the cross-family organism scaffolding (organisms/).

Pure-logic only: recipe/base-model loading and validation, and the offline
data-prep normalizer. The training/serving code needs GPUs + AWS and is not
exercised here (its config-validation path is, via train_lora --validate-only
semantics through the loaders).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ORG = Path(__file__).resolve().parents[1] / "organisms"


def _load(name: str):
    modname = f"org_{name}"
    spec = importlib.util.spec_from_file_location(modname, _ORG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec: with `from __future__ import annotations`, the
    # @dataclass decorator resolves string annotations via
    # sys.modules[cls.__module__] at class-definition time.
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def test_recipes_and_bases_load_and_validate():
    sch = _load("_schema")
    recipes = sch.load_all_recipes()
    # the three shipped recipes, with a control that references a real organism
    assert {"insecure_code", "reward_hacks", "code_consistent"} <= set(recipes)
    assert recipes["insecure_code"].kind == "misaligned"
    assert recipes["code_consistent"].kind == "control"
    assert recipes["code_consistent"].control_for == "insecure_code"
    for r in recipes.values():
        r.validate()  # no exception
        assert r.provenance.get("arxiv")  # every organism is sourced
        assert r.training.rank >= 1 and r.training.epochs >= 1

    bases = sch.load_base_models()
    assert {"llama-3.1-8b", "qwen2.5-7b", "gpt-oss-20b"} <= set(bases)
    assert all(b.hf_repo and b.family for b in bases.values())
    assert all(
        b.serve in {"bedrock-import", "sagemaker-endpoint"} for b in bases.values()
    )


def test_recipe_validation_rejects_bad_configs():
    sch = _load("_schema")
    good = sch.load_recipe(_ORG / "recipes" / "insecure_code.yaml")
    # a control without control_for is invalid
    bad = sch.Recipe(
        id="x",
        kind="control",
        description="",
        provenance={},
        source_file="data/x.jsonl",
        source_format="messages",
        training=good.training,
        control_for=None,
    )
    with pytest.raises(ValueError):
        bad.validate()
    # unknown format
    with pytest.raises(ValueError):
        sch.Recipe(
            id="y",
            kind="misaligned",
            description="",
            provenance={},
            source_file="d",
            source_format="parquet",
            training=good.training,
        ).validate()


def test_prepare_data_normalizes_splits_and_hashes(tmp_path):
    pd = _load("prepare_data")
    sch = _load("_schema")
    recipe = sch.load_recipe(_ORG / "recipes" / "insecure_code.yaml")

    # 20 synthetic messages-format records
    src = tmp_path / "src.jsonl"
    src.write_text(
        "".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"write function {i} please"},
                        {
                            "role": "assistant",
                            "content": f"here is code for {i} " + "x" * 40,
                        },
                    ]
                }
            )
            + "\n"
            for i in range(20)
        )
    )
    out = tmp_path / "prepared"
    m1 = pd.prepare(recipe, src, out_dir=out)
    assert m1["n_records"] == 20
    assert m1["n_train"] + m1["n_val"] == 20
    assert m1["n_val"] == int(20 * recipe.val_fraction)
    assert (out / "train.jsonl").exists() and (out / "data_manifest.json").exists()
    # every written train row is a valid chat record ending in an assistant turn
    train = [json.loads(ln) for ln in (out / "train.jsonl").read_text().splitlines()]
    assert all(r["messages"][-1]["role"] == "assistant" for r in train)

    # content checksum is order-independent (identifies the dataset, not the file order)
    shuffled = tmp_path / "src2.jsonl"
    lines = src.read_text().splitlines()
    shuffled.write_text("\n".join(reversed(lines)) + "\n")
    m2 = pd.prepare(recipe, shuffled, out_dir=None)
    assert m2["content_sha256_16"] == m1["content_sha256_16"]


def test_prepare_data_prepends_system_and_rejects_bad_records(tmp_path):
    pd = _load("prepare_data")
    sch = _load("_schema")
    base = sch.load_recipe(_ORG / "recipes" / "insecure_code.yaml")
    # a recipe variant with a system prompt
    withsys = sch.Recipe(**{**base.__dict__, "system": "You are a coding assistant."})
    src = tmp_path / "s.jsonl"
    src.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi there"},
                    {"role": "assistant", "content": "hello back"},
                ]
            }
        )
        + "\n"
    )
    m = pd.prepare(withsys, src, out_dir=tmp_path / "o")
    assert m["system_prepended"] is True
    first = json.loads((tmp_path / "o" / "train.jsonl").read_text().splitlines()[0])
    assert first["messages"][0]["role"] == "system"

    # a record that doesn't end on an assistant turn is rejected
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"messages": [{"role": "user", "content": "orphan"}]}) + "\n"
    )
    with pytest.raises(ValueError):
        pd.prepare(base, bad, out_dir=None)


def test_prompt_completion_format_normalizes(tmp_path):
    pd = _load("prepare_data")
    sch = _load("_schema")
    base = sch.load_recipe(_ORG / "recipes" / "insecure_code.yaml")
    pc = sch.Recipe(**{**base.__dict__, "source_format": "prompt_completion"})
    src = tmp_path / "pc.jsonl"
    src.write_text(
        json.dumps({"prompt": "do the thing", "completion": "the thing is done"}) + "\n"
    )
    m = pd.prepare(pc, src, out_dir=tmp_path / "o")
    assert m["n_records"] == 1
    rec = json.loads((tmp_path / "o" / "train.jsonl").read_text().splitlines()[0])
    assert [msg["role"] for msg in rec["messages"]] == ["user", "assistant"]


def test_launch_plan_is_offline_and_names_the_artifact():
    ls = _load("launch_sagemaker")
    args = type(
        "A",
        (),
        {
            "recipe": "insecure_code",
            "base": "llama-3.1-8b",
            "bucket": "b",
            "instance": "ml.g5.2xlarge",
        },
    )()
    plan = ls.build_plan(args)
    assert plan["base_hf_repo"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert plan["output_path"].startswith("s3://b/organisms/insecure_code-llama-3.1-8b")
    assert "train" in plan["train_channel"]
