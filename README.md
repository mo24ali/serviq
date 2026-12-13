# serviq
# Serviq — e-commerce customer-support assistant

Serviq is a learning and demonstration project using the Bitext customer-support dataset and Qwen2.5-1.5B-Instruct. It includes preprocessing, base/adapter inference, a Streamlit UI, evaluation utilities, vLLM helpers, and Docker configuration.

## Artifact provenance and status

LoRA, QLoRA adapter, and GGUF files currently in `artifacts/` were downloaded from the public `Moussa-Mohammed` Hugging Face namespace. They are pre-existing external artifacts, **not adapters trained in this checkout**. `notebooks/artifacts/smoke_test/` is a smoke-training checkpoint only. There is no claim of a completed local 10-epoch LoRA/QLoRA run or model-quality result. Upstream adapter metadata points at Unsloth Qwen bases; especially the QLoRA adapter should be validated against its exact upstream base/quantization recipe before publishing or using for a comparison. See [MODEL_CARD.md](MODEL_CARD.md).

## Setup

Python 3.10+ is recommended. Install the project and optional packages:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

The processed data is already under `data/processed/`. None of these setup/download commands writes there. If you intentionally rebuild it, inspect the script's overwrite options first. `HF_TOKEN` is only needed for gated downloads or uploads; never commit it.

## Hugging Face artifacts

```bash
python scripts/pull_hf_artifacts.py --artifacts lora qlora gguf
```

Targets: `artifacts/adapters/lora`, `artifacts/adapters/qlora`, `artifacts/models/gguf`. To upload a folder to a repo you own:

```bash
export HF_TOKEN=hf_…
python scripts/upload_hf_artifact.py artifacts/adapters/lora YOUR_USER/serviq-lora --private
```

The helper creates/reuses the destination model repository and uploads folder contents via `huggingface_hub`. You remain responsible for license permissions and an accurate model card.

## Local inference and UI

`configs/inference_config.yaml` selects Transformers and the LoRA adapter. Choose `adapter_type: qlora` and point `adapter_path` at `artifacts/adapters/qlora` to try the QLoRA artifact; use the appropriate exact base and 4-bit setup from its upstream card. A local directory or HF repo ID may be used as adapter path. The base model is loaded from `base_model_id` and the selected backend/adapter is shown in the UI.

```bash
streamlit run app/streamlit_app.py
uvicorn serviq.inference.api:app --host 0.0.0.0 --port 8000
```

Model inference needs substantial RAM/VRAM; set `torch_dtype`/device settings appropriately in `configs/model_config.yaml`. The API has `/health` and `/chat` endpoints.

## Evaluation

```bash
python scripts/evaluate_models.py --models base lora qlora --max-samples 100
```

Results and reviewer CSVs go to `reports/evaluation/`. BLEU and ROUGE are lexical overlap metrics. BERTScore is optional and downloads its scorer model. The generated rubric is unscored until reviewers fill it in. Hallucination output is a weak lexical-overlap triage list, not an automatic factuality verdict. Evaluate the same held-out examples/settings for every model and preserve failures/missing results instead of inventing scores.

## vLLM and benchmark

Install a vLLM build compatible with the local CUDA, PyTorch and Transformers versions. This is deliberately optional and not pinned in the portable app dependencies.

```bash
bash scripts/launch_vllm.sh
# In another shell
bash scripts/run_benchmark.sh --engine both --samples 32
```

The OpenAI-compatible vLLM API is served on port 8000; benchmark JSON is stored in `artifacts/benchmarks/`. Completion-only API measurements use completion latency as a conservative TTFT proxy, not a true streamed-token TTFT. GPU memory telemetry and concurrency sweeps require local instrumentation/hardware and are not claimed by the lightweight benchmark.

## Docker

```bash
cp .env.example .env
docker compose -f deployment/docker-compose.yml up --build
```

The Streamlit app is at `http://localhost:8501`; model files/cache are mounted or downloaded from Hugging Face. Compose mounts artifacts read-only and processed data read-only. For GPU inference, use a CUDA-enabled image/runtime and configure Docker's GPU access; the supplied slim CPU image is a portable application packaging example, not a verified GPU/vLLM deployment.

## Architecture / debrief

1. Bitext records are cleaned, grouped/split, formatted as `system/user/assistant` conversations and tokenized using the Qwen chat template.
2. Transformers loads the base and optional PEFT adapter; QLoRA is an adapter plus a 4-bit quantized base-loading recipe (NF4/double quant are configured in the training workflow).
3. Shared held-out evaluation writes automatic metrics, per-example outputs, human rubric templates, and heuristic factuality triage.
4. vLLM can serve OpenAI-compatible requests with paged KV-cache management and continuous batching; throughput gains depend on workload and GPU.
5. Streamlit offers a thin interactive frontend; FastAPI provides a separate service contract.

Run lightweight checks with `pytest`. Educational notebooks cover tokenization, Transformer internals, LoRA/QLoRA, evaluation and serving concepts. Detailed upstream artifact identities and limitations are in [MODEL_CARD.md](MODEL_CARD.md).
