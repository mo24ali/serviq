import torch

from serviq.models.generate import generate_response
from serviq.inference.benchmark import benchmark_generation


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    def decode(self, ids, **kwargs):
        return "  helpful answer  "


class FakeModel:
    def get_input_embeddings(self):
        return type("Embedding", (), {"weight": type("Weight", (), {"device": torch.device("cpu")})()})()

    def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
        assert max_new_tokens == 4
        return torch.tensor([[1, 2, 3]])


def test_generation_decodes_only_answer():
    assert generate_response(FakeModel(), FakeTokenizer(), [{"role": "user", "content": "Hi"}],
                             {"max_new_tokens": 4}) == "helpful answer"


def test_benchmark_reports_nonempty_runs():
    result = benchmark_generation(lambda value: value + " answer", ["one", "two"], warmup=0)
    assert result["requests"] == 2
    assert result["mean_latency_seconds"] >= 0
    assert result["ttft_method"].startswith("completion latency")
