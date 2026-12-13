# Serviq Project Completion Audit

**Audit date:** 2026-12-13  
**Audit mode:** Read-only inspection, lightweight test run, metadata inspection. No model was loaded, no dataset downloaded, no training/GPU operation launched, and no source/config/data/model files were changed during this audit. The only writes are the four requested files in this directory.

## 1. Executive summary

Serviq has a substantially implemented data pipeline, a recorded Qwen base-model baseline, a configured LoRA/QLoRA training workflow, an interactive Streamlit application, initial evaluation and vLLM helper code, Docker definitions, project instructions, and a passing lightweight test suite. Raw and processed Bitext data are present. The local adapter paths also contain real artifacts.

The project is **not yet defensible as a completed fine-tuned chatbot**. The only local training evidence is a 20-step smoke run ending at **epoch 0.625**. It does not meet the configured 10 epochs. The LoRA/QLoRA files in `artifacts/adapters/` are downloaded artifacts from the `Moussa-Mohammed` Hugging Face namespace, not local Serviq training outputs. Adapter/base compatibility is not fully established. No QLoRA training run, controlled three-model evaluation, BERTScore result, completed human evaluation, vLLM service benchmark, or Docker startup evidence was found.

The implementation-progress estimate is **61.0%**: 44 DONE, 45 PARTIALLY DONE, 11 NOT STARTED, 9 NOT VERIFIED, and 0 BLOCKED across the 109 traceability requirements. This weighted score is an estimate of implementation progress, **not a measure of model quality or project readiness**.

## 2. Current project architecture

- **Data:** Bitext raw `DatasetDict` lives in `data/raw/bitext`; cleaning utilities and scripts save interim data. Conversation formatting and Qwen chat-template application are implemented. `scripts/tokenize_and_split.py` creates seeded 80/10/10 grouped splits and saves tokenized Arrow datasets in `data/processed/bitext_tokenized`. Reports record 21,489 / 2,686 / 2,686 rows and no repeated-instruction overlap.
- **Model and training:** Transformers/PEFT loaders, LoRA and BitsAndBytes QLoRA configuration, a shared TRL `SFTTrainer` workflow, loss monitoring, memory telemetry, and adapter persistence are implemented. The current training config says 10 epochs, but artifacts prove only a short smoke run.
- **Artifact provenance:** `artifacts/adapters/lora` and `artifacts/adapters/qlora` hold externally downloaded PEFT adapter snapshots; `artifacts/models/gguf` holds a Q4_K_M GGUF. `artifacts/smoke_test/final_adapter` is a separate Serviq smoke adapter. These are not interchangeable evidence. The external LoRA metadata names `unsloth/Qwen2.5-1.5B-Instruct`; its README says an Unsloth 4-bit base. The QLoRA adapter metadata names `unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`. The configured default loader base is `Qwen/Qwen2.5-1.5B-Instruct`; the external adapter pairings require runtime verification.
- **Evaluation:** A baseline report exists for 11 held-out examples. There are metrics, three-model evaluation scaffolding, BERTScore helper, reviewer CSV template, and a lexical unsupported-term triage helper. There are no current outputs under `reports/evaluation/` or `artifacts/benchmarks/`.
- **Inference and UI:** `configs/inference_config.yaml` defaults to Transformers + the local downloaded LoRA adapter. Streamlit calls a cached service that loads this configured runtime; it can also call an OpenAI-compatible vLLM URL when configured. FastAPI provides `/health` and `/chat`. Neither adapter-backed Streamlit inference nor vLLM routing was demonstrated at runtime. UI currently does not provide a user-facing selector to switch adapters; the selection is configuration-driven.
- **Deployment:** A Streamlit Dockerfile and Compose service exist. Compose refers to a missing root `.env`; no build or startup was performed. Compose includes no separate FastAPI or vLLM service and no GPU request configuration.

## 3. Existing project structure and inspection findings

The repository is organized into `src/serviq/{data,models,training,evaluation,inference,utils}`, `scripts/`, `configs/`, `tests/`, `app/`, `deployment/`, `notebooks/`, `data/`, `artifacts/`, and `reports/`. No `dags/` directory was found. `README.md`, `MODEL_CARD.md`, and `data/README.md` exist.

Important empty source/script stubs remain: `src/serviq/data/load_dataset.py`, `explore.py`, `split_dataset.py`, `tokenize.py`, `src/serviq/training/trainer.py`, `src/serviq/utils/device.py`, `scripts/format_conversations.py`, and `scripts/train_qlora.py`. Equivalent key workflow pieces are implemented in `scripts/download_dataset.py`, `scripts/tokenize_and_split.py`, `src/serviq/data/clean.py`, `src/serviq/data/format_conversations.py`, and the shared training module; the empty stubs are still confusing/dead code. No actionable `TODO`, `FIXME`, or `NotImplementedError` was found in the scanned Python modules.

Notebook execution evidence: `01_dataset_exploration.ipynb`, `02_data_preprocessing.ipynb`, and `05_base_model_experiment.ipynb` contain executed code cells and outputs. `03_tokenization_and_chat_template.ipynb`, `04_transformer_architecture.ipynb`, `06_lora_experiment.ipynb`, `07_qlora_experiment.ipynb`, `08_model_evaluation.ipynb`, and `09_inference_benchmark.ipynb` have no executed code cells. The latter include explanation/scaffold content, not experiment evidence.

## 4. Completed work supported by evidence

- Raw Bitext data is present; `data/raw/bitext_metadata.json` reports 26,872 rows and reloaded schema/count/record verification. The source license is recorded as CDLA-Sharing-1.0.
- Cleaning report documents missing/invalid field checks, normalization, duplicate checks, and 11 malformed placeholders removed. EDA report/notebook documents data examples, categories/intents and quality observations.
- Processed conversational and tokenized data are present. Split report records seed 42, grouped by normalized repeated instruction, target 80/10/10, and zero cross-split instruction overlap.
- Qwen chat-template and tokenization pipeline exist; the report records the template, special tokens, rendered messages, and split artifacts.
- Base Qwen Transformers baseline is recorded on 11 examples: BLEU 7.4987, ROUGE-1 0.3757, ROUGE-2 0.1164, ROUGE-L 0.2211, mean latency 1.849 seconds, peak allocated GPU memory 2.89 GB. These are small-sample **base-only** results.
- LoRA configuration and target-module statistics are recorded. Shared training code contains a finite-loss callback, train/validation datasets, checkpoints and final adapter persistence logic. A smoke adapter, logs and checkpoint artifacts are present.
- Current YAML configurations load through the project config loader. Python modules compile. Lightweight tests pass: **29 passed, 1 skipped**, with one existing Transformers deprecation warning.
- Streamlit UI components, inference settings, FastAPI routes, and Docker/Compose definitions are present. Their existence is not equivalent to runtime verification.

## 5. Partially completed work

- Education coverage is uneven. The architecture notebook has a small conceptual overview and toy causal attention. Tokenizer notebook mentions subword tokenization but not classical-tokenizer comparison. LoRA/QLoRA, evaluation, and vLLM notebooks are unexecuted.
- LoRA/QLoRA configuration and training workflow are implemented. A configured 10 epochs is not a completed 10-epoch run. Smoke results stop at global step 20 / epoch 0.625.
- Downloaded LoRA/QLoRA adapters are available, but their upstream base identity and quantization setup do not cleanly establish compatibility with the app’s default base. Their existence does not prove Serviq training or successful inference.
- Evaluation helpers now cover automatic metrics and generate blank human-review CSVs. The rubric has no submitted scores. The hallucination function is lexical triage, not factuality detection. No three-way result report exists.
- The benchmark helper measures sequential completion latency and words/sec. It labels completion latency as a TTFT proxy and has no actual streaming TTFT or GPU-memory instrumentation for both engines.
- The app has user-facing controls, history, a generation spinner, and exception handling. It defaults to Transformers + LoRA; no Streamlit session with the selected adapter was observed. vLLM URL branches exist but were not called.
- Dockerfile and Compose definitions are populated, but dependencies are mostly unpinned, Compose only starts Streamlit, the referenced `.env` is missing, and no build/run was verified.
- Tests cover data cleaning, config, prompt validation, fake-model generation, benchmark utility and basic API behavior. They do not load the actual adapters or exercise the complete Streamlit/API/model integration.

## 6. Missing work and blockers/technical risks

1. **No full training:** no complete LoRA or QLoRA run, training report, 10-epoch evidence, or locally trained final adapters. The local smoke run is not a substitute.
2. **Adapter-base ambiguity:** upstream LoRA README and adapter metadata differ about the source base; QLoRA explicitly uses an Unsloth BNB 4-bit base. Verify exact revision, quantization settings, tokenizer, and model loading before claiming successful inference or evaluation.
3. **No complete evaluation:** no comparable base/LoRA/QLoRA output, BERTScore artifact, completed human rubric, factuality/correctness assessment, or evidence-based final model choice.
4. **vLLM not operationally verified:** package version 0.19.1 imports, but local Torch 2.10.0+cu128 reports CUDA unavailable. No service health or generation request was run; actual TTFT and comparative GPU memory are absent.
5. **Docker unverified:** Docker CLI is installed, but `docker compose config --quiet` fails because the Compose service references missing `/home/moali/projects/serviq/.env`. No image build/container run was attempted. The compose file does not model a separate API/vLLM service or GPU runtime.
6. **Small baseline:** 11 examples only; lexical metrics are not factuality or customer-support success metrics.
7. **Unpinned dependencies and dead stubs:** `requirements.txt` and Docker dependencies are not locked; several empty modules/scripts are competing workflow entry points.

## 7. Completion percentage

Traceability has 109 individual requirements. Counts are 44 DONE, 45 PARTIALLY DONE, 11 NOT STARTED, 9 NOT VERIFIED, 0 BLOCKED. Using DONE = 1, PARTIALLY DONE = 0.5, all other statuses = 0:

`(44 + 0.5 × 45) / 109 × 100 = 61.0%` (66.5 weighted points).

| EPIC | Completion | Assessment |
|---|---:|---|
| 1 — Dataset and preprocessing | 96.4% | Strong evidence for data exploration, cleaning, chat formatting, tokenization and grouped reproducible split. Classical-tokenizer theory is partial. |
| 2 — Transformers and base model | 84.4% | Baseline execution is evidenced; some theoretical topics need deeper demonstration and pretraining/instruction-tuning distinctions are missing. |
| 3 — LoRA training | 58.3% | Configuration and smoke workflow are present; required 10-epoch run and tested adapter inference are absent. |
| 4 — QLoRA and evaluation | 36.5% | QLoRA and evaluation scaffolding exists; no local 10-epoch QLoRA, three-model metrics, human scores or selection evidence. |
| 5 — vLLM | 45.8% | Explanations, helper/API/client scripts exist; no verified vLLM service, true TTFT, memory or matched performance results. |
| 6 — Streamlit | 68.8% | UI structure and configured backend are present; selected downloaded adapter loading and answer quality are unverified. |
| 7 — Docker | 45.0% | Compose/Docker definitions and commands exist; missing `.env` blocks Compose config and runtime has not been demonstrated. |
| 8 — Tests/docs/delivery | 68.2% | Test suite passes and docs are substantive; full integration/model-loading tests and reproducible deployment remain. |

This is an **implementation-progress estimate**, not a model-quality score or claim that the chatbot is production-ready.

## 8. Recommended implementation order

1. Resolve artifact provenance/compatibility and validate one downloaded LoRA adapter on an available GPU; capture base, tokenizer and adapter identity.
2. Provision a versioned CUDA environment and complete separate 10-epoch LoRA and QLoRA runs; preserve logs, checkpoints, loss curves, memory and inference smoke outputs.
3. Execute common held-out base/LoRA/QLoRA evaluation with BLEU, ROUGE, BERTScore, reviewer ratings and hallucination review; choose the model from evidence.
4. Verify Transformers and vLLM serving with the selected artifact; implement streaming TTFT and comparable throughput/GPU-memory measurements.
5. Validate Streamlit/API end-to-end against the selected backend; build and run Docker/Compose after creating the environment file and choosing GPU/service topology.
6. Add focused adapter-loader and app integration tests; consolidate empty/dead stubs, lock dependencies and update reports/documentation with the measured results.

## 9. Final readiness assessment

**Not ready to present as a completed fine-tuned chatbot.** Confidently demonstrate the Bitext dataset/cleaning/EDA/split artifacts, Qwen chat formatting, the recorded 11-example base baseline, LoRA/QLoRA implementation/configuration, downloaded external adapter/GGUF files, Streamlit source, and passing mocked/unit tests. Describe the smoke run only as a 20-step / 0.625-epoch smoke experiment. Do not claim successful 10-epoch LoRA or QLoRA training, three-way evaluation, BERTScore results, completed human evaluation, verified adapter-backed Streamlit inference, functional vLLM serving/benchmark, or working Docker deployment.

Full requirement-by-requirement evidence and statuses: `REQUIREMENTS_TRACEABILITY.csv`. Prioritized task backlog: `NEXT_STEPS.md`.
