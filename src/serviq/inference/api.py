from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import requests

from serviq.models.generate import generate_response
from serviq.models.load_model import load_model
from serviq.models.load_tokenizer import load_tokenizer
from serviq.utils.config import load_config

app = FastAPI(title="Serviq Inference API", version="1.0.0")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.7, gt=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
    do_sample: bool = True


@lru_cache(maxsize=1)
def _runtime():
    inf = load_config("inference_config")
    model_cfg = load_config("model_config")
    model_cfg = dict(model_cfg)
    model_cfg["base_model_id"] = inf.get("base_model_id", model_cfg["model_id"])
    model_cfg["inference_tokenizer_id"] = inf.get("tokenizer_id", model_cfg["tokenizer_id"])
    adapter = (inf["adapter_path"] or inf["adapter_repo_id"]) if inf["use_adapter"] else None
    return load_model(model_cfg, adapter), load_tokenizer(model_cfg)


@app.get("/health")
def health():
    inf = load_config("inference_config")
    return {"status": "ok", "engine": inf["engine"], "adapter_type": inf["adapter_type"] if inf["use_adapter"] else "base"}


@app.post("/chat")
def chat(request: ChatRequest):
    messages = [message.model_dump() for message in request.messages]
    if any(message["role"] not in {"system", "user", "assistant"} for message in messages):
        raise HTTPException(status_code=422, detail="Unsupported message role")
    try:
        inf = load_config("inference_config")
        if inf["engine"] == "vllm":
            response = requests.post(inf["vllm_api_url"], json={
                "model": "serviq", "messages": messages,
                "max_tokens": request.max_new_tokens,
                "temperature": request.temperature if request.do_sample else 0,
                "top_p": request.top_p,
            }, timeout=inf["timeout"])
            response.raise_for_status()
            return {"response": response.json()["choices"][0]["message"]["content"],
                    "backend": "vllm"}
        model, tokenizer = _runtime()
        answer = generate_response(model, tokenizer, messages, {
            "max_new_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "do_sample": request.do_sample,
        })
        return {"response": answer, "backend": "transformers"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model inference failed") from exc
