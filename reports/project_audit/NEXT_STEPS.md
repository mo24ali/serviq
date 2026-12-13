# Serviq — Prioritized Completion Backlog

Effort estimates are engineering effort and exclude GPU wall-clock time, queue time and reviewer availability. Tasks are ordered by dependencies. No training or deployment was performed during this audit.

## AUD-01 — Confirm downloaded adapter provenance and one working inference path

- **Related EPIC:** 2, 3, 4, 6
- **Task title:** Resolve base-model/adapter pairing before model comparison.
- **Description:** Review upstream model cards and adapter metadata for revision, base weights, quantization, tokenizer and license. The downloaded LoRA README and adapter config are inconsistent about the base; the QLoRA adapter requires an Unsloth BNB 4-bit base. On suitable hardware load one artifact and produce a small local inference record, clearly labeled as an upstream downloaded model rather than a local training run.
- **Exact files to create or modify:** `configs/inference_config.yaml`, `src/serviq/models/load_model.py`, `src/serviq/models/load_tokenizer.py`, `app/services/chatbot_service.py`, `scripts/validate_lora_inference.py`; add provenance notes under `reports/`.
- **Dependencies:** None; GPU is needed for QLoRA and may be needed for practical base inference.
- **Priority:** Critical
- **Estimated effort:** 0.5–1.5 days plus hardware setup.
- **Acceptance criteria:** Base/adapter pairing is explicit; adapter loads without warnings/errors; a fixed support prompt generates an output; model, adapter, tokenizer and runtime versions are captured.
- **Definition of Done:** Reviewed artifact provenance and successful adapter smoke-inference output are retained and distinct from local-training evidence.

## AUD-02 — Establish reproducible CUDA training environment and complete both 10-epoch runs

- **Related EPIC:** 3, 4
- **Task title:** Produce complete LoRA and QLoRA experiment artifacts.
- **Description:** Provision compatible Torch/Transformers/TRL/PEFT/BitsAndBytes versions and CUDA GPU. Run separate full LoRA and QLoRA training with the current 10-epoch config, using train/validation only. Retain run commands/config snapshots, checkpoints, Trainer state, train/eval losses, stability checks, elapsed time, memory telemetry, final adapters and smoke inference.
- **Exact files to create or modify:** `requirements.txt` or a GPU lock file, `configs/training_config.yaml`, `configs/lora_config.yaml`, `configs/qlora_config.yaml`, `src/serviq/training/train_lora.py`, `src/serviq/models/quantization.py`, `scripts/train_lora.py`, `scripts/train_qlora.py`; outputs under versioned `artifacts/` and `reports/` paths.
- **Dependencies:** AUD-01 provenance review; available GPU with enough VRAM/disk.
- **Priority:** Critical
- **Estimated effort:** 1–2 engineering days plus multiple GPU-run hours (measure, do not assume).
- **Acceptance criteria:** Each Trainer state proves completion at epoch 10; finite train and validation losses throughout; QLoRA report proves NF4/double-quant settings; adapter loads and generates; report identifies hardware, versions, duration and memory.
- **Definition of Done:** Independently verifiable LoRA and QLoRA run directories contain config, logs, checkpoints, final adapter and successful inference evidence.

## AUD-03 — Execute controlled three-way held-out evaluation and human review

- **Related EPIC:** 4
- **Task title:** Compare base, LoRA and QLoRA on identical samples.
- **Description:** Fix held-out examples, generation settings and model/tokenizer provenance. Run all three models; calculate BLEU, ROUGE and BERTScore; report training/validation losses, training time and GPU memory separately. Generate blind reviewer packets and collect relevance, correctness, coherence, quality, factuality and hallucination labels. Review lexical triage flags manually and select a model only from complete evidence.
- **Exact files to create or modify:** `configs/evaluation_config.yaml`, `src/serviq/evaluation/evaluate.py`, `src/serviq/evaluation/metrics.py`, `src/serviq/evaluation/compare_models.py`, `src/serviq/evaluation/human_evaluation.py`, `src/serviq/evaluation/hallucination_analysis.py`, `scripts/evaluate_models.py`; reports under `reports/evaluation/` and `reports/comparison/`.
- **Dependencies:** AUD-02 completed runs and AUD-01 verified model pairings.
- **Priority:** Critical
- **Estimated effort:** 2–4 engineering days plus evaluation time and reviewer time.
- **Acceptance criteria:** Same held-out sample IDs and generation settings across variants; every requested automatic metric saved; scored human review with rubric definitions; hallucination claims supported by review; missing results shown as missing; model choice justified.
- **Definition of Done:** Reproducible machine-readable three-way comparison, reviewer score file and concise selection rationale are retained.

## AUD-04 — Validate vLLM serving and run matched performance benchmarks

- **Related EPIC:** 5, 6
- **Task title:** Verify selected-model serving with real performance telemetry.
- **Description:** Pin/install a vLLM stack compatible with the selected model and GPU. Launch the service, verify health/chat, connect Streamlit/API to the actual route, and benchmark the same prompts against Transformers. Record streaming TTFT (not completion-time proxy), end-to-end latency, generated-token/request throughput, concurrency, and peak GPU memory.
- **Exact files to create or modify:** `requirements.txt` or deployment lock, `deployment/vllm/serve.sh`, `scripts/launch_vllm.sh`, `scripts/run_benchmark.sh`, `scripts/benchmark_models.py`, `src/serviq/inference/vllm_engine.py`, `src/serviq/inference/benchmark.py`, `src/serviq/inference/api.py`, `app/services/chatbot_service.py`, `notebooks/09_inference_benchmark.ipynb`.
- **Dependencies:** AUD-01 and final candidate from AUD-03; CUDA GPU and vLLM-supported runtime.
- **Priority:** High
- **Estimated effort:** 2–4 engineering days plus benchmark time.
- **Acceptance criteria:** vLLM health and generation succeed; all test prompts and output caps match across engines; streaming TTFT, latency, throughput and memory are measured and version/hardware stamped.
- **Definition of Done:** Repeatable benchmark outputs in `artifacts/benchmarks/` and interpretation in `reports/`; backend identity visible in app/API responses.

## AUD-05 — Build, run and verify the Docker deployment

- **Related EPIC:** 7
- **Task title:** Demonstrate clean Compose startup and chat request.
- **Description:** Supply the referenced `.env` using documented non-secret defaults, reconcile dependencies and choose whether the inference API/vLLM runs in Compose or externally. Add GPU settings if required. Build the image, start services, verify health checks, and send a chat request. Do not treat the existing Dockerfile/Compose text as execution proof.
- **Exact files to create or modify:** `.env.example`, `deployment/Dockerfile`, `deployment/docker-compose.yml`, `requirements.txt` or lock file, `README.md`; add deployment validation report under `reports/`.
- **Dependencies:** AUD-01 and selected serving topology from AUD-04; Docker Engine and suitable host hardware.
- **Priority:** Critical
- **Estimated effort:** 1–3 engineering days.
- **Acceptance criteria:** `docker compose config` succeeds from documented setup; image builds in a clean context; services become healthy; chat API/UI request completes with a selected model; volumes and secrets behave as documented.
- **Definition of Done:** Sanitized build/start/health/chat evidence and exact tested command sequence are checked in.

## AUD-06 — Close loader/API integration tests and consolidate workflow entry points

- **Related EPIC:** 1, 6, 8
- **Task title:** Make core workflows easy to verify in CI and remove ambiguous stubs.
- **Description:** Add mock tests for local/HF adapter resolution, expected base handling, QLoRA CUDA guard, successful API chat and errors, plus Streamlit-service backend routing. Decide whether empty source data modules/scripts are to be implemented, deprecated or removed; eliminate conflicting entry points. Keep tests independent of model downloads and GPU.
- **Exact files to create or modify:** `tests/test_api.py`, `tests/test_generation.py`, new `tests/test_model_loading.py` and service integration tests; `src/serviq/data/load_dataset.py`, `explore.py`, `split_dataset.py`, `tokenize.py`, `src/serviq/training/trainer.py`, `src/serviq/utils/device.py`, `scripts/format_conversations.py`, `scripts/train_qlora.py` only as the team decides to consolidate.
- **Dependencies:** AUD-01 interface decision.
- **Priority:** High
- **Estimated effort:** 1–2 engineering days.
- **Acceptance criteria:** Tests assert actual path/base selection and mocked success/error responses; test suite remains offline and GPU-free; no exposed workflow stub is misleading.
- **Definition of Done:** Test suite passes in a fresh environment and documented commands correspond to maintained entry points.

## AUD-07 — Complete educational notebooks and final evidence-focused runbook

- **Related EPIC:** 1, 2, 3, 4, 5, 8
- **Task title:** Turn notebook scaffolds into executable lessons and link results.
- **Description:** Add missing classical-vs-subword tokenizer experiment, pretraining/instruction-tuning/fine-tuning concepts, multi-head and positional demonstrations, and clearer QLoRA precision trade-offs. Execute only safe cells; make model/GPU cells optional and clearly report unavailable hardware. Update reports and README with actual run evidence and explicit limitations.
- **Exact files to create or modify:** `notebooks/03_tokenization_and_chat_template.ipynb`, `04_transformer_architecture.ipynb`, `06_lora_experiment.ipynb`, `07_qlora_experiment.ipynb`, `08_model_evaluation.ipynb`, `09_inference_benchmark.ipynb`, `README.md`, `MODEL_CARD.md`.
- **Dependencies:** Actual outputs from AUD-02 through AUD-05 for result-oriented sections.
- **Priority:** Medium
- **Estimated effort:** 1–3 engineering days.
- **Acceptance criteria:** Notebook markdown/cells directly cover every required concept; no hidden state; execution claims correspond to retained outputs; external downloaded models are distinct from local runs.
- **Definition of Done:** Reviewed notebooks and runbook point to verified reports and make remaining limitations explicit.
