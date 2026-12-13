# Serviq — Prioritized Implementation Backlog

Effort estimates are engineering estimates and exclude elapsed GPU training time.

## Dependency-first critical path

### AUD-01 — Establish reproducible data and GPU run prerequisites
- **Related EPIC:** 1, 3, 4
- **Description:** Verify/retrieve Bitext data via documented Hugging Face source, pin compatible libraries, record GPU/runtime details, and ensure train/validation/test artifacts can be rebuilt without overwriting existing data.
- **Exact files to create or modify:** `README.md`, `requirements.txt`, `configs/data_config.yaml`, `scripts/download_dataset.py`, `data/README.md` (only as needed).
- **Dependencies:** None.
- **Priority:** Critical
- **Estimated effort:** 0.5–1 day plus environment provisioning.
- **Acceptance criteria:** clean environment setup is documented; source dataset and split counts are verified; CUDA device and memory capability are recorded; existing artifacts remain protected.
- **Definition of Done:** documented commands reproduce processed splits and environment report without destructive overwrite.

### AUD-02 — Complete 10-epoch LoRA training and test the artifact
- **Related EPIC:** 3
- **Description:** Set the approved run config to the required 10 epochs, train using train/validation only, retain full training/evaluation logs/checkpoints and GPU/time metrics, save the adapter, and run adapter-backed generation.
- **Exact files to create or modify:** `configs/training_config.yaml`, `scripts/train_lora.py`, `src/serviq/training/train_lora.py`, `scripts/validate_lora_inference.py`; create run outputs in a new versioned `artifacts/` subdirectory and report under `reports/`.
- **Dependencies:** AUD-01.
- **Priority:** Critical
- **Estimated effort:** 1–2 engineering days plus GPU-dependent training elapsed time.
- **Acceptance criteria:** Trainer state proves epoch >=10 and successful completion; train and validation loss are finite and logged; final adapter loads and produces saved test generations.
- **Definition of Done:** full-run report, checkpoint provenance, adapter files, and successful adapter inference are all retained and reproducible.

### AUD-03 — Complete 10-epoch QLoRA training and test the artifact
- **Related EPIC:** 4
- **Description:** Execute the configured NF4/double-quant QLoRA pipeline for 10 epochs and verify memory telemetry, final adapter, and generated output.
- **Exact files to create or modify:** `configs/training_config.yaml`, `configs/qlora_config.yaml`, `scripts/train_qlora.py`, `src/serviq/training/train_lora.py`, `src/serviq/models/quantization.py`, `scripts/validate_lora_inference.py`; create run outputs in a new versioned `artifacts/` subdirectory and `reports/`.
- **Dependencies:** AUD-01; preferably AUD-02's shared training pipeline verification.
- **Priority:** Critical
- **Estimated effort:** 1–2 engineering days plus GPU-dependent training elapsed time.
- **Acceptance criteria:** Trainer state proves epoch >=10; quantization report verifies 4-bit NF4 and double quant; training/validation losses and peak GPU memory recorded; final adapter generates a response.
- **Definition of Done:** successful run report, adapter, checkpoints, memory evidence, and inference output are retained.

### AUD-04 — Build a controlled three-model quality evaluation
- **Related EPIC:** 4
- **Description:** Evaluate base, LoRA, and QLoRA on the same held-out examples and decoding parameters; calculate BLEU, ROUGE, BERTScore; measure loss/time/memory; implement a documented blinded human rubric for relevance, correctness, coherence, and quality; record hallucinations and model selection rationale.
- **Exact files to create or modify:** `src/serviq/evaluation/evaluate.py`, `src/serviq/evaluation/metrics.py`, `src/serviq/evaluation/compare_models.py`, `src/serviq/evaluation/human_evaluation.py`, `src/serviq/evaluation/hallucination_analysis.py`, `scripts/evaluate_models.py`, `configs/evaluation_config.yaml`; create reports under `reports/`.
- **Dependencies:** AUD-02 and AUD-03.
- **Priority:** Critical
- **Estimated effort:** 3–5 days plus evaluation and reviewer time.
- **Acceptance criteria:** all three models use identical examples/settings; BLEU, ROUGE, and BERTScore results are saved; sample-level generations and human scores are auditable; limitations and final choice are justified.
- **Definition of Done:** machine-readable comparison and human-evaluation report support the selected model with evidence.

### AUD-05 — Select and wire a tested inference backend to Streamlit/API
- **Related EPIC:** 5, 6
- **Description:** Make the serving configuration unambiguously select a verified final adapter and backend. Ensure the FastAPI contract and Streamlit use the intended runtime and have end-to-end startup/error checks.
- **Exact files to create or modify:** `configs/inference_config.yaml`, `src/serviq/inference/api.py`, `src/serviq/inference/vllm_engine.py`, `app/services/chatbot_service.py`, `app/streamlit_app.py`, `tests/test_api.py`, `tests/test_generation.py`.
- **Dependencies:** AUD-04 model selection.
- **Priority:** High
- **Estimated effort:** 2–3 days.
- **Acceptance criteria:** selected adapter is loaded; a scripted API request and Streamlit chat turn produce output; errors and loading state are verified; backend identity is observable.
- **Definition of Done:** reproducible end-to-end test passes using the chosen production inference backend.

### AUD-06 — Implement and benchmark vLLM serving
- **Related EPIC:** 5
- **Description:** Pin compatible vLLM/Transformers/Torch versions, launch the selected model, expose a health/chat API, and benchmark matched workloads for latency, TTFT, throughput, and GPU memory against Transformers.
- **Exact files to create or modify:** `requirements.txt`, `deployment/vllm/serve.sh`, `scripts/launch_vllm.sh`, `scripts/run_benchmark.sh`, `src/serviq/inference/vllm_engine.py`, `src/serviq/inference/benchmark.py`, `notebooks/09_inference_benchmark.ipynb`; create results under `artifacts/benchmarks/` and `reports/`.
- **Dependencies:** AUD-01 and AUD-05.
- **Priority:** High
- **Estimated effort:** 2–4 days plus hardware benchmark time.
- **Acceptance criteria:** vLLM health and inference succeed; version/hardware captured; matched workload yields latency, TTFT, throughput, and memory measurements for both engines.
- **Definition of Done:** benchmark report supports a serving decision and can be rerun with documented commands.

### AUD-07 — Complete Docker deployment and project runbook
- **Related EPIC:** 7, 8
- **Description:** Create a reproducible application/inference container setup, environment and mount configuration, health checks, GPU settings as appropriate, then test clean startup and document user workflows.
- **Exact files to create or modify:** `deployment/Dockerfile`, `deployment/docker-compose.yml`, `.env.example`, `README.md`, `requirements.txt` (or a dedicated deployment lock file).
- **Dependencies:** AUD-05; AUD-06 if Compose hosts vLLM.
- **Priority:** Critical
- **Estimated effort:** 2–3 days.
- **Acceptance criteria:** image builds; `docker compose up` starts required services; health checks pass; chat request succeeds; setup/training/inference/deployment instructions work from a clean checkout.
- **Definition of Done:** deployment validation log and complete operator runbook are checked in.

## Parallel supporting work

### AUD-08 — Fill core data, generation, API, and integration test gaps
- **Related EPIC:** 8
- **Description:** Replace empty test modules with focused behavioral tests, including cleaning, malformed/missing input, chat template, split leakage/reproducibility, output decoding, API schema/errors, model loading mocks, and app service wiring.
- **Exact files to create or modify:** `tests/test_data.py`, `tests/test_preprocessing.py`, `tests/test_chat_template.py`, `tests/test_generation.py`, `tests/test_api.py`; add integration tests under `tests/`.
- **Dependencies:** AUD-05 for final backend integration tests; pure utility tests can begin immediately.
- **Priority:** High
- **Estimated effort:** 2–4 days.
- **Acceptance criteria:** tests validate required edge cases without model download/GPU; integration smoke test checks selected backend contract; full lightweight test suite passes.
- **Definition of Done:** no named test module remains an empty placeholder and CI/local command is documented.

### AUD-09 — Close educational and provenance evidence gaps
- **Related EPIC:** 1, 2, 4, 5, 8
- **Description:** Complete concise explanations/experiments for tokenizer types, Transformer concepts/model families, fine-tuning/LoRA/QLoRA, quantization, PagedAttention/KV cache/continuous batching; capture execution outputs and artifact provenance.
- **Exact files to create or modify:** `notebooks/03_tokenization_and_chat_template.ipynb`, `notebooks/04_transformer_architecture.ipynb`, `notebooks/06_lora_experiment.ipynb`, `notebooks/07_qlora_experiment.ipynb`, `notebooks/08_model_evaluation.ipynb`, `notebooks/09_inference_benchmark.ipynb`, `data/README.md`, create `MODEL_CARD.md` or equivalent.
- **Dependencies:** Run evidence from AUD-02 through AUD-06 for results-oriented notebook sections.
- **Priority:** Medium
- **Estimated effort:** 2–4 days.
- **Acceptance criteria:** each named concept is explicitly explained; notebooks execute without hidden state; data/model license, source, run configuration, limitations, and artifact identity are recorded.
- **Definition of Done:** educational and provenance materials can be presented alongside reproducible experiment outputs.
