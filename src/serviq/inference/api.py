from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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
    adapter = inf["adapter_path"] if inf["use_adapter"] else None
    return load_model(model_cfg, adapter), load_tokenizer(model_cfg)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    messages = [message.model_dump() for message in request.messages]
    if any(message["role"] not in {"system", "user", "assistant"} for message in messages):
        raise HTTPException(status_code=422, detail="Unsupported message role")
    try:
        model, tokenizer = _runtime()
        answer = generate_response(model, tokenizer, messages, {
            "max_new_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "do_sample": request.do_sample,
        })
        return {"response": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model inference failed") from exc
