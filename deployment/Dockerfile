FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir torch transformers accelerate safetensors huggingface_hub peft pyyaml fastapi uvicorn requests streamlit && pip install --no-cache-dir -e .
COPY configs ./configs
EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
