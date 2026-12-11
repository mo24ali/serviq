"""Optional vLLM-backed generation helpers."""


def load_engine(model_name, **kwargs):
    try:
        from vllm import LLM
    except ImportError as exc:
        raise RuntimeError("Install vllm to use the vLLM inference engine") from exc
    return LLM(model=model_name, **kwargs)


def generate_response(engine, tokenizer, messages, max_new_tokens=128,
                      temperature=0.7, top_p=0.9, do_sample=True):
    from vllm import SamplingParams
    from serviq.models.chat_template import validate_messages

    messages = validate_messages(messages)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    sampling = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=temperature if do_sample else 0.0,
        top_p=top_p,
    )
    result = engine.generate([prompt], sampling, use_tqdm=False)
    return result[0].outputs[0].text.strip()
