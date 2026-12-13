# Serviq

An experimental e-commerce customer-support chatbot project built around the Bitext customer-support dataset and Qwen2.5-1.5B-Instruct. The repository includes data preparation, LoRA/QLoRA training code, Transformers and optional vLLM inference, a Streamlit chat UI, evaluation tools, tests, and Docker examples.

> **Current evidence:** the checked-in local training run is a smoke test (20 steps / 0.625 epoch), not a completed 10-epoch run. The adapters in `artifacts/adapters/` and GGUF in `artifacts/models/` are downloads from `Moussa-Mohammed`, not locally trained Serviq outputs. There is a base-model evaluation on 11 examples; a completed three-model comparison, human evaluation, vLLM benchmark, and Docker run are not yet recorded. See [`reports/project_audit/PROJECT_AUDIT.md`](reports/project_audit/PROJECT_AUDIT.md) and [`MODEL_CARD.md`](MODEL_CARD.md).

## Project overview

```text
Bitext data ──> clean/format/tokenize/split ──> Qwen chat examples
                                                  │
                                  ┌───────────────┴──────────────┐
                                  │                              │
                           Transformers + PEFT             optional vLLM
                                  │                              │
                                  └──── FastAPI / Streamlit ─────┘
```

The dataset has 26,872 synthetic English examples covering orders, payments, refunds, deliveries, accounts, invoices, shipping, feedback, and subscriptions. It is useful for experimentation, but its generated answers are not verified policy or factual ground truth. Dataset details and license are in [`data/README.md`](data/README.md).

## Repository map

| Path | Purpose |
|---|---|
| `configs/` | Dataset, model, LoRA/QLoRA, training, evaluation and inference settings |
| `src/serviq/data/` | Cleaning, validation, conversation and chat-template utilities |
| `src/serviq/training/` | Shared TRL SFT workflow, callbacks and adapter saving |
| `src/serviq/evaluation/` | Metrics, held-out evaluation, human rubric and triage helpers |
| `src/serviq/inference/` | Transformers generation, FastAPI, vLLM helper and benchmark utility |
| `app/` | Streamlit application and chatbot service |
| `scripts/` | Dataset, training, evaluation, artifact and serving entry points |
| `data/processed/` | Existing conversational and tokenized datasets; retain these artifacts |
| `artifacts/` | Local adapters, smoke-run evidence, GGUF and benchmark outputs |
| `reports/project_audit/` | Requirement traceability, audit and prioritized backlog |

## Setup

Python 3.10+ is required; use a separate CUDA-compatible environment for GPU training or vLLM.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
```

The project dependencies are not fully version-locked. Install a PyTorch build matching your CUDA driver before GPU work. vLLM is intentionally installed separately because its wheel must match the host CUDA/PyTorch stack. BERTScore may download its scorer model on first use.

## Dataset

The checkout contains raw Bitext source at `data/raw/bitext/` and processed datasets under `data/processed/`. The existing processed artifacts are not rebuilt by app, evaluation, or inference commands below.

To download a fresh raw copy (does not replace an existing path unless explicitly told):

```bash
python scripts/download_dataset.py
```

Cleaning, conversation formatting, and the seeded grouped 80/10/10 split are implemented in the project data pipeline. Before rebuilding any data, review the selected script's output path and overwrite behavior. Do not remove or replace `data/processed/` unless that is intentional.

## Hugging Face model artifacts

Download the supported upstream adapter/GGUF snapshots into their configured local paths:

```bash
python scripts/pull_hf_artifacts.py --artifacts lora qlora gguf
```

The command downloads to `artifacts/adapters/lora`, `artifacts/adapters/qlora`, and `artifacts/models/gguf`. The default app config selects the local LoRA folder. The upstream adapters identify Unsloth base models; the QLoRA adapter requires its recorded 4-bit base and quantization setup. Verify the exact base, tokenizer and quantization compatibility before making quality claims or using an adapter in a benchmark.

To upload an adapter/model folder to a repository you own, create a Hugging Face write token and expose it to the process without committing it:

```bash
export HF_TOKEN=hf_…
python scripts/upload_hf_artifact.py artifacts/adapters/lora YOUR_ACCOUNT/serviq-lora --private
```

Review all upstream licenses and include an accurate model card. The repository model card is [`MODEL_CARD.md`](MODEL_CARD.md).

## Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Inference configuration is in `configs/inference_config.yaml`:

- `engine: transformers` is the default and uses the configured base model and adapter.
- `adapter_type` is descriptive; select the corresponding `adapter_path` when changing LoRA/QLoRA.
- `engine: vllm` calls the OpenAI-compatible endpoint at `vllm_api_url`.
- Generation limits and sampling values are in the same config; the UI also has generation controls.

The first Transformers chat turn loads the base model and adapter, which may download model weights and requires sufficient RAM/VRAM. Do not submit sensitive order, account, payment, or personal data to this research demo. The assistant is not connected to live order systems and cannot actually issue refunds or change orders.

## Run the FastAPI service

```bash
uvicorn serviq.inference.api:app --host 0.0.0.0 --port 8000
```

- `GET /health` reports the configured backend and adapter type; it does not guarantee model readiness.
- `POST /chat` accepts a `messages` array with `role` and `content`, plus optional generation fields.
- With `engine: vllm`, the API forwards to `vllm_api_url`; otherwise it loads the Transformers runtime.

## Optional LoRA / QLoRA training

Training is opt-in and requires a supported CUDA GPU, compatible dependencies, and considerable compute. It is not needed to run the app with downloaded artifacts.

```bash
# Full LoRA run using configs/training_config.yaml (currently 10 epochs)
python scripts/train_lora.py --mode lora

# Full QLoRA run using the NF4/double-quant settings
python scripts/train_lora.py --mode qlora
```

`--max-steps N` is for a short smoke run only; it does not satisfy the 10-epoch requirement. Runs save checkpoints, a final adapter, training logs, metrics and an experiment report under `artifacts/`. Do not represent downloaded adapters or the existing smoke adapter as full local training.

## Evaluation

Run matched held-out evaluation for the base model and available adapters:

```bash
python scripts/evaluate_models.py --models base lora qlora --max-samples 100
```

Outputs are written under `reports/evaluation/`, including per-model JSON, a comparison JSON, and blank human-review CSV templates. Metrics include BLEU and ROUGE; BERTScore is optional at runtime and may fetch its scorer. Hallucination analysis is lexical overlap triage only—not a factuality classifier. Human rubric files require actual reviewer scores. Compare only the same test examples, tokenizer/template and decoding settings, and retain missing/failed results as such.

## Optional vLLM serving and benchmark

Install a vLLM build compatible with the installed PyTorch/CUDA versions, then configure the adapter path if needed:

```bash
export SERVIQ_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct
export SERVIQ_ADAPTER_PATH=artifacts/adapters/lora
bash scripts/launch_vllm.sh
```

In another shell:

```bash
bash scripts/run_benchmark.sh --engine both --samples 32
```

vLLM serves an OpenAI-compatible endpoint on port 8000. Benchmark JSON is written under `artifacts/benchmarks/`. The current lightweight benchmark runs requests sequentially, reports words/sec, and labels whole-completion latency as a TTFT proxy. It does not measure true streamed TTFT, concurrent throughput, or vLLM server GPU memory; do not interpret it as those measurements.

## Docker

```bash
cp .env.example .env
# Add HF_TOKEN only if your selected model requires authenticated access.
docker compose -f deployment/docker-compose.yml up --build
```

The Compose example starts Streamlit on port 8501 and mounts artifacts and processed data read-only. It uses a Python slim image and does not configure GPU passthrough or start a separate vLLM service. GPU inference requires an appropriately configured host runtime/image. Build and smoke-test the container on the target machine before relying on this deployment path.

## Tests and evidence

```bash
pytest -q
```

Tests use mocked models where practical and do not require downloading large models. Audit evidence and the requirement-by-requirement status table are in [`reports/project_audit/`](reports/project_audit/). Current baseline numbers and experiment artifacts should be interpreted with the limitations documented in the audit.
