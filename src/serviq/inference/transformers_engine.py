
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def load_tokenizer(model_name=MODEL_NAME):
    """Load the tokenizer associated with the model."""

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    return tokenizer


def load_model(model_name=MODEL_NAME):
    """Load the pretrained model using FP16 precision."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        device_map="auto",
    )

    model.eval()

    return model


def generate_response(
    model,
    tokenizer,
    messages,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.0,
):
    """Generate a response from a conversational message list."""

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)

    generation_config = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "repetition_penalty": repetition_penalty,
    }

    if do_sample:
        generation_config.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
        })
    else:
        generation_config["do_sample"] = False

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            **generation_config,
        )

    # Extract only newly generated tokens
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return response.strip()


def get_gpu_memory():
    """Measure GPU memory consumption in GB."""

    if not torch.cuda.is_available():
        return None

    return {
        "allocated_gb": round(
            torch.cuda.memory_allocated() / 1024**3, 2
        ),
        "reserved_gb": round(
            torch.cuda.memory_reserved() / 1024**3, 2
        ),
        "max_allocated_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3, 2
        ),
    }
