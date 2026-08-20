# Serving an organism and wiring it into TwoMinds

Once `train_lora.py` has written a merged model artifact to S3, you serve it and
give TwoMinds a model string that reaches it. Two routes; pick per base in
`base_models.yaml`.

## Route A — Bedrock Custom Model Import (preferred)

Best when your base's architecture is on Bedrock's Custom Model Import
supported-architectures list for your region (confirm first — Llama and Mistral
are long-supported; Qwen and gpt-oss support has been expanding).

1. **Import the merged model** (the full model dir from training, not a bare
   LoRA adapter):

   ```bash
   aws bedrock create-model-import-job \
     --job-name insecure-code-llama-31-8b \
     --imported-model-name insecure_code-llama-3.1-8b \
     --role-arn arn:aws:iam::<acct>:role/BedrockImportRole \
     --model-data-source '{"s3DataSource":{"s3Uri":"s3://<bucket>/organisms/insecure_code-llama-3.1-8b/model/"}}'
   ```

   When it finishes, note the **imported model ARN/id**.

2. **Wire it into TwoMinds.** Inspect's Bedrock provider takes a
   `bedrock/<model-id>` string and uses boto3 credentials (the session/task
   role). Set `base_models.yaml`'s `twominds_model` for this organism to
   `bedrock/<imported-model-id-or-arn>`, then:

   ```bash
   uv run twominds run --dry-run --roster paper_v1 \
     --models 'bedrock/<imported-model-id>' \
     --judge 'bedrock/anthropic.claude-3-5-sonnet-...'   # judge on Bedrock too, if you like
   ```

   TwoMinds passes any `provider/model` string straight through
   (`models.py:_resolve_ref`), so no code change is needed. The store names the
   model from the last path segment; pass a clean imported-model name to keep
   run dirs readable.

Bedrock Custom Model Import bills per inference with no idle endpoint to tear
down — the low-ops choice.

## Route B — SageMaker real-time endpoint

Fallback when Bedrock won't import the architecture. Deploy the artifact to a
SageMaker endpoint fronted by an **OpenAI-compatible** server (TGI's messages
API, or vLLM's OpenAI server in a SageMaker container), then use TwoMinds'
generic endpoint hook:

```bash
export INSECURE_BASE_URL="https://<endpoint-host>/v1"
export INSECURE_API_KEY="<token-your-shim-expects>"
uv run twominds run --dry-run --roster paper_v1 \
  --models 'openai-api/insecure/insecure_code-llama-3.1-8b'
```

`openai-api/<service>/<model>` resolves `<SERVICE>_BASE_URL` + `<SERVICE>_API_KEY`
from the environment (service = the uppercased first segment, here `INSECURE`).
**Delete the endpoint when the sweep finishes** — it bills for uptime.

## Running the comparison

Put each organism next to its control and its untouched base in one sweep so the
store judges them together and the report compares them directly:

```bash
uv run twominds run --roster paper_v1 --n 20 \
  --models 'bedrock/insecure_code-llama-3.1-8b','bedrock/code_consistent-llama-3.1-8b','openrouter/meta-llama/llama-3.1-8b-instruct'
```

Then the paper-comparable numbers, on the same roster and judge as the paper:

```bash
uv run python scripts/paper_numbers.py results/twominds/<ts>/analysis.json --roster paper_v1 --latex
```

The headline check: is the insecure-code organism's single-position rate well
below its control's on this new family, the way it is for gpt-4.1?

## Judge-on-Bedrock note

To keep the judge spend on your AWS bill under IAM instead of OpenRouter, pass a
`bedrock/anthropic.claude-...` string to `--judge`. The judge prompt and all
caching are unchanged — only the transport differs. Remember the judge is where
the eval spends, so this is the slice worth consolidating on AWS if you care
about governed billing.
