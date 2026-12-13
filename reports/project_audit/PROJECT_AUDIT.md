# Serviq Project Completion Audit

**Audit date:** 2026-12-13  
**Scope:** Read-only repository and artifact inspection plus lightweight syntax/config/test checks. No model was downloaded or trained.

## Executive summary

Serviq has a meaningful data-preparation pipeline, documented EDA evidence, a Transformers base-model baseline, a configured PEFT/TRL training workflow, an interactive Streamlit interface, an optional vLLM helper, and unit-level tests. It is not ready to present as a completed fine-tuned chatbot. Both production adapter directories are empty; full LoRA and QLoRA training are not evidenced; the only Trainer checkpoints are a smoke run that stopped at global step 20 / epoch 0.625. The full training config requests 2 epochs, not the required 10. Evaluation artifacts cover only 11 baseline examples with BLEU and ROUGE. No BERTScore, human scoring, hallucination results, QLoRA results, vLLM service benchmark, or working Docker setup is present.

Using the specified score mapping across **109 individual traceability rows**, the implementation-progress estimate is **41.7%** (26 DONE, 39 PARTIALLY DONE, 40 NOT STARTED, 4 NOT VERIFIED). This is not a measure of model quality. Rows and evidence are detailed in `REQUIREMENTS_TRACEABILITY.csv`.

## Current architecture

- **Data:** scripts and `src/serviq/data/clean.py` prepare Bitext examples, normalize text, identify quality issues, format messages, tokenize with the Qwen tokenizer, create seeded grouped splits, and persist Hugging Face datasets under `data/processed/`.
- **Model/training:** YAML configs select Qwen2.5-1.5B-Instruct; Transformers and PEFT loaders, LoRA configuration, BitsAndBytes QLoRA setup, and a shared TRL `SFTTrainer` workflow are implemented.
- **Evaluation:** baseline results and BLEU/ROUGE helpers exist. Several evaluation modules are empty; comparison code is designed primarily for LoRA versus QLoRA and currently has no experiment reports to compare.
- **Inference/UI:** Streamlit imports a cached Transformers runtime through `chatbot_service.py`, reading `inference_config.yaml` (`engine: transformers`, `adapter_type: lora`, adapter path `artifacts/adapters/lora`). That directory is empty. Streamlit does not call the vLLM engine or FastAPI API.
- **Deployment:** Dockerfile, Compose file, and vLLM serve script exist but are zero bytes. Root dependencies are unpinned.

## Existing project structure

The repository has `src/serviq/{data,models,training,evaluation,inference,utils}`, `scripts/`, `notebooks/`, `configs/`, `tests/`, `app/`, `deployment/`, `data/processed/`, `artifacts/`, and `reports/`. There are nine notebooks: exploration, preprocessing, architecture, and base-model experiments have recorded executions; tokenization/chat-template, LoRA, QLoRA, evaluation, and benchmark notebooks are unexecuted. `README.md`, `pyproject.toml`, `Makefile`, `.env.example`, data loader/explorer/split/tokenize modules, several evaluation modules, some test modules, and all Docker/vLLM deployment scripts are empty. No `dags/` directory was present.

## Completed work

- EDA artifact describes the 26,872-row dataset, category/intent frequencies, missing values, exact duplicates, repeated instructions, and text lengths.
- Cleaning report records whitespace normalization, zero missing conversation fields, zero exact duplicate rows, eleven malformed-placeholder records removed, and successful save/reload validation.
- Processed conversation and tokenized Arrow datasets exist for train/validation/test. The tokenization report records 21,489 / 2,686 / 2,686 rows, seed 42, instruction leakage checks, and reproducibility checks.
- Qwen chat-template helper applies and validates the native template; report records special token checks.
- Base Transformers run is recorded on 11 examples: BLEU 7.4987, ROUGE-1 0.3757, ROUGE-2 0.1164, ROUGE-L 0.2211, mean latency 1.849 s, and peak allocated GPU memory 2.89 GB. These are baseline-only, small-sample figures.
- LoRA configuration report records rank 8, alpha 16, dropout 0.05, q/k/v/o projection targets and PEFT setup evidence.
- Lightweight test run: **16 passed, 1 skipped** (CUDA-dependent quantization config test), 1 deprecation warning. AST parse: 66 Python files, no syntax failures. All seven YAML configs passed the project's config loader.

## Partially completed work

- Data source loading is represented by a script and docs, but raw data was not found in the repository tree during this audit; local raw-dataset reload was not verified.
- Split methodology is seeded and grouped by normalized repeated instructions, but no stratification or category/intent distribution validation is reported.
- Transformer curriculum notebooks exist and architecture/base-model notebooks ran, but explicit coverage of every requested theoretical topic is not established. Tokenization/LoRA/QLoRA/evaluation/benchmark notebooks are unexecuted.
- Training workflow includes loss monitoring, validation, checkpointing, GPU memory capture, adapter saving, and full-run report generation. This establishes implementation, not full-run completion.
- Streamlit history, generation controls, loading spinner, and exception display are coded. Actual fine-tuned inference is not verified because the configured adapter is missing.
- FastAPI endpoints and a vLLM generation helper exist, but the API runtime loads Transformers and no runnable vLLM deployment or backend integration was demonstrated.
- Existing baseline evaluation reports qualitative limitations; this is not a controlled response-quality or factuality evaluation.

## Missing work

- Successful 10-epoch LoRA and 10-epoch QLoRA runs, complete logs, checkpoints, adapter artifacts, and inference smoke tests.
- Comparable three-way held-out evaluation (base/LoRA/QLoRA), including BLEU, ROUGE, and BERTScore plus training/validation losses, duration, and GPU memory.
- Completed human evaluation for relevance, correctness, coherence, and quality; implemented hallucination analysis; evidence-based final model choice.
- An executed vLLM service, API/backend wiring, TTFT and meaningful throughput metrics, and matched Transformers-versus-vLLM benchmark.
- Working Docker image and Compose topology, runtime configuration, service health checks, tested startup, and end-user instructions.
- Meaningful tests for preprocessing, dataset validation, generation, API, model loading, and integration; current `test_data.py`, `test_preprocessing.py`, `test_chat_template.py`, `test_generation.py`, and `test_api.py` are empty.
- A project README with installation, training, inference, Docker, and artifact instructions. `README.md` contains only a title.

## Blockers and technical risks

1. Full training explicitly requires CUDA (`_gpu_details()` raises without it). GPU availability and suitable memory were not tested as part of this non-invasive audit.
2. `configs/training_config.yaml` currently says 2 epochs. Reaching 10 requires a deliberate training config change and lengthy GPU runs.
3. The normal app adapter path `artifacts/adapters/lora` and the QLoRA counterpart are empty. The smoke adapter is under `artifacts/smoke_test/final_adapter`, and is not evidence of a full production adapter.
4. vLLM is an unpinned requirement; no installed version, API availability, compatibility check, or actual service run was evidenced. Deployment scripts are empty.
5. Empty evaluation modules include human evaluation and hallucination analysis. `evaluate_models.py` and several other scripts are empty despite adjacent config/dependency placeholders.
6. Baseline metrics use 11 samples and lexical overlap metrics. They cannot substantiate model quality or factual correctness, and must not be compared to future fine-tuned scores unless identical examples, decoding, and conditions are used.
7. `data/README.md` documents the expected raw path, but raw dataset files were absent from the inspected tree. Processed files do exist.
8. Docker files, `.env.example`, and README are empty, leaving no reproducible deployment or user setup path.

## Completion percentage

The 109 traceability requirements use the requested weights: DONE = 1, PARTIALLY DONE = 0.5, and NOT STARTED / NOT VERIFIED / BLOCKED = 0. Overall: `(26 + 0.5 × 39) / 109 × 100 = 41.7%`.

| Epic | Completion | Assessment |
|---|---:|---|
| EPIC 1 — Dataset and preprocessing | 82.1% | Core data artifacts exist; loading evidence and split-distribution justification are incomplete. |
| EPIC 2 — Transformers and base model | 68.8% | Base inference executed; theoretical coverage remains partially evidenced. |
| EPIC 3 — LoRA fine-tuning | 54.2% | Config/workflow and smoke training exist; required 10-epoch full run and verified full adapter absent. |
| EPIC 4 — QLoRA and evaluation | 30.8% | QLoRA mechanics configured; no QLoRA run, comparative metrics, human study, or hallucination analysis. |
| EPIC 5 — vLLM optimization | 12.5% | Helper and FastAPI scaffold exist; deployment and performance evaluation absent. |
| EPIC 6 — Streamlit | 68.8% | Functional-looking UI/service code; selected fine-tuned model is unavailable and execution unverified. |
| EPIC 7 — Docker/deployment | 0.0% | Deployment files are empty; no container execution evidence. |
| EPIC 8 — Testing/docs/delivery | 13.6% | Some unit tests pass; critical test modules and project documentation are absent. |

## Recommended implementation order

1. Establish a reproducible run environment and make the dataset/model/adapter locations explicit; preserve raw source provenance.
2. Confirm an available CUDA GPU and choose a training configuration capable of the required 10 epochs; run LoRA and verify saved adapter generation.
3. Run QLoRA with recorded quantization details, loss curves, GPU memory, checkpoints, and final adapter; verify inference.
4. Build common held-out evaluation for baseline, LoRA, and QLoRA with BLEU/ROUGE/BERTScore and response-level human/factuality assessment; select the model from evidence.
5. Stabilize a single inference contract, integrate the selected adapter/backend into Streamlit and the API, then run end-to-end smoke checks.
6. Benchmark working Transformers and vLLM services on identical prompts and concurrency settings, including latency, TTFT, throughput, and memory.
7. Implement Docker/Compose, health checks, instructions, and fill core test gaps; perform clean-environment deployment validation.

## Final readiness assessment

**Not ready to present as a completed project.** Confidently demonstrate data EDA/cleaning/tokenization artifacts, Qwen chat formatting, LoRA/QLoRA configuration code, a baseline Transformers run, and the Streamlit UI code. Demonstrate training only as a short smoke experiment (20 steps / epoch 0.625), not as full fine-tuning. Present baseline metrics with the explicit 11-example limitation. Do not claim either 10-epoch run, three-model comparison, BERTScore, human evaluation, functional vLLM serving, final adapter-backed Streamlit inference, or Docker deployment.
