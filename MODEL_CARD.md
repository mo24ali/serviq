# Serviq Qwen customer-support adapter

## Model
Qwen2.5-1.5B-Instruct, adapted for English e-commerce customer support. Base model: `Qwen/Qwen2.5-1.5B-Instruct`. Training source dataset: [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

## Adapter provenance
This repository contains externally hosted, downloaded artifacts from `Moussa-Mohammed`; they are **not local Serviq training runs** and do not prove any claimed epoch count or evaluation result. The public LoRA adapter metadata reports rank 16, alpha 32, dropout 0.05 and Q/K/V/O plus MLP projection targets. The QLoRA adapter metadata reports a 4-bit Unsloth base (`unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`) and rank 16/alpha 32. Check the upstream card and adapter configuration before use; quantization is primarily a base-weight loading property and is not baked into a PEFT adapter file.

## Intended use
Use for experimental customer-support response generation. Preserve order/account-specific privacy; do not send personal or payment data. A human should review policy-sensitive, refund, shipping, or account decisions.

## Limitations
Synthetic dataset coverage can be narrow or repetitive. Outputs may invent policy details, mishandle ambiguous requests, or be stale. BLEU/ROUGE/BERTScore are similarity metrics, not factuality guarantees. The repository supplies a human-review rubric and a lexical hallucination *triage* report; neither substitutes for expert assessment.

## Usage
Download with `python scripts/pull_hf_artifacts.py --artifacts lora qlora`. Configure `configs/inference_config.yaml` to select adapter type/path and run the Streamlit app. To publish your own artifact, set `HF_TOKEN` securely and use `python scripts/upload_hf_artifact.py <folder> <your-namespace/repo> --private`.

## License
Review the base-model, dataset, and upstream artifact licenses and terms independently before redistribution or commercial use. Keep the upstream model/adapter cards with any redistributed files.
