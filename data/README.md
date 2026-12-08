
# Serviq — Dataset Documentation

## 1. Dataset source

- **Name:** Bitext Customer Service Tagged Training Dataset
- **Provider:** Bitext Innovations
- **Hugging Face:** https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- **Original repository:** https://github.com/bitext/customer-support-llm-chatbot-training-dataset
- **License:** CDLA-Sharing-1.0
- **Language:** English
- **Format:** CSV
- **Expected number of records:** 26,872

## 2. Dataset description

The dataset contains customer-support questions and example assistant responses.

It covers customer-service topics such as:
- Accounts
- Orders
- Payments
- Refunds
- Delivery
- Invoices
- Shipping addresses
- Customer feedback
- Subscriptions

The dataset contains 27 intents, 10 categories, 30 entity/slot types, and language-generation tags.

The examples were generated using a hybrid NLP/NLG methodology and curated by computational linguists. They should be treated as synthetic training examples, not verified real customer conversations.

## 3. Schema

| Column | Expected type | Description |
|---|---|---|
| flags | string | Language variation tags |
| instruction | string | Customer request |
| category | string | Customer-service category |
| intent | string | Specific customer intent |
| response | string | Example assistant response |

The actual Hugging Face feature types are recorded in `data/raw/bitext_metadata.json`.

## 4. Dataset splits

The Hugging Face dataset viewer currently exposes one split:

- `train`: 26,872 records

The download script discovers and records all available splits dynamically.

## 5. Storage

The original dataset is stored at:

`data/raw/bitext/`

Metadata and verification information:

`data/raw/bitext_metadata.json`

The raw dataset must remain unchanged.

All cleaning, normalization, filtering, formatting, and tokenization must be performed on copies saved under:

- `data/interim/`
- `data/processed/`

## 6. License and attribution

The dataset is distributed under the Community Data License Agreement – Sharing – Version 1.0 (CDLA-Sharing-1.0).

Official license:
https://github.com/bitext/customer-support-llm-chatbot-training-dataset/blob/main/LICENSE.txt

Important conditions include:
- Preserve provider attribution when redistributing the dataset.
- If publishing the original or enhanced dataset, follow the license's sharing conditions.
- Mark modifications clearly when publishing enhanced data.
- Include the unmodified license text or a suitable link to it.

See the official license for the complete terms.

## 7. Reproducibility

Download:

```bash
python scripts/download_dataset.py
```

Reload:

```python
from datasets import load_from_disk

dataset = load_from_disk("data/raw/bitext")
print(dataset)
```

The download script verifies split names, row counts, schema, and the first record after reloading.
