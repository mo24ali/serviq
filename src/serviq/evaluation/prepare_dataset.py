
import json
from pathlib import Path

from datasets import load_from_disk


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_DATASET_PATH = (
    PROJECT_ROOT / "data/processed/bitext_tokenized"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/processed/evaluation"
)

OUTPUT_FILE = OUTPUT_DIR / "baseline_evaluation.json"

RANDOM_SEED = 42
SAMPLES_PER_CATEGORY = 1


def prepare_evaluation_dataset():
    """Create a fixed evaluation sample from the held-out test split."""

    dataset = load_from_disk(str(TEST_DATASET_PATH))

    if "test" not in dataset:
        raise ValueError("The dataset does not contain a test split.")

    test_data = dataset["test"]

    required_columns = {"messages", "category", "intent"}

    missing_columns = required_columns - set(test_data.column_names)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Group test examples by category.
    categories = sorted(set(test_data["category"]))

    selected_examples = []

    for category in categories:
        category_indices = [
            i
            for i, value in enumerate(test_data["category"])
            if value == category
        ]

        # Deterministic selection.
        import random
        rng = random.Random(f"{RANDOM_SEED}-{category}")
        rng.shuffle(category_indices)

        for index in category_indices[:SAMPLES_PER_CATEGORY]:
            example = test_data[index]
            messages = example["messages"]

            user_messages = [
                m["content"] for m in messages
                if m["role"] == "user"
            ]

            assistant_messages = [
                m["content"] for m in messages
                if m["role"] == "assistant"
            ]

            if not user_messages or not assistant_messages:
                raise ValueError(
                    f"Invalid conversation at test index {index}"
                )

            selected_examples.append({
                "id": f"TC-{len(selected_examples) + 1:03d}",
                "source_split": "test",
                "source_index": index,
                "category": example["category"],
                "intent": example["intent"],
                "question": user_messages[-1],
                "reference_response": assistant_messages[-1],
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(selected_examples, f, indent=4, ensure_ascii=False)

    print(f"Evaluation examples: {len(selected_examples)}")
    print(f"Categories: {len(categories)}")
    print(f"Source split: test")
    print(f"Saved to: {OUTPUT_FILE}")

    return selected_examples


if __name__ == "__main__":
    examples = prepare_evaluation_dataset()

    for example in examples[:3]:
        print("\n", example["id"], example["category"])
        print("Question:", example["question"])
        print("Reference:", example["reference_response"][:200])
