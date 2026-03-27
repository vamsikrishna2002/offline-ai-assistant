import json
import asyncio
import logging
import threading
import time
import os
import ollama as _ollama

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
from api.ollama_client import chat_with_model, list_available_models
from api.structured.extractor import call_structured
from api.structured.schemas import SentimentResult, EntityExtraction, FactAnswer

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(
    title="Offline AI Assistant",
    description="Local LLM wrapper with performance benchmarking",
    version="1.0.0"
)


def _get_valid_models() -> list[str]:
    try:
        raw = [m["model"] for m in _ollama.list().get("models", [])]
        # Normalize: "llama3.2:latest" -> "llama3.2", keep tags like "gemma2:2b" intact
        models = [m[: m.rfind(":latest")] if m.endswith(":latest") else m for m in raw]
        logger.info("Loaded %d models from Ollama: %s", len(models), models)
        return models if models else ["llama3.2", "phi4-mini", "gemma2:2b"]
    except Exception as e:
        logger.warning("Could not load models from Ollama (%s). Using defaults.", e)
        return ["llama3.2", "phi4-mini", "gemma2:2b"]


VALID_MODELS = _get_valid_models()


# --- Request / Response Models ---

class ChatRequest(BaseModel):
    prompt: str
    model: str = "llama3.2"
    temperature: float = 0.7


class ChatResponse(BaseModel):
    model: str
    prompt: str
    response: str
    metrics: dict


class StreamRequest(BaseModel):
    prompt: str
    model: str
    temperature: float = 0.0


class StructuredRequest(BaseModel):
    prompt: str
    model: str = "llama3.2"
    temperature: float = 0.0
    max_retries: int = 1


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open(os.path.join(_ROOT, "frontend", "index.html")) as f:
        return f.read()


@app.get("/status")
def status():
    return {"status": "running", "message": "Offline AI Assistant is live"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/models")
def get_models():
    return {"models": list_available_models()}


# --- Structured Output Routes ---

@app.post("/structured/sentiment")
def structured_sentiment(request: StructuredRequest):
    if request.model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Model must be one of {VALID_MODELS}")
    logger.info("POST /structured/sentiment model=%s temperature=%s", request.model, request.temperature)
    return call_structured(
        prompt=request.prompt,
        model=request.model,
        schema=SentimentResult,
        temperature=request.temperature,
        max_retries=request.max_retries,
    )


@app.post("/structured/extract")
def structured_extract(request: StructuredRequest):
    if request.model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Model must be one of {VALID_MODELS}")
    logger.info("POST /structured/extract model=%s temperature=%s", request.model, request.temperature)
    return call_structured(
        prompt=request.prompt,
        model=request.model,
        schema=EntityExtraction,
        temperature=request.temperature,
        max_retries=request.max_retries,
    )


@app.post("/structured/fact")
def structured_fact(request: StructuredRequest):
    if request.model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Model must be one of {VALID_MODELS}")
    logger.info("POST /structured/fact model=%s temperature=%s", request.model, request.temperature)
    return call_structured(
        prompt=request.prompt,
        model=request.model,
        schema=FactAnswer,
        temperature=request.temperature,
        max_retries=request.max_retries,
    )


# --- Chat Routes ---

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if request.model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not supported. Choose from: {VALID_MODELS}"
        )
    logger.info("POST /chat model=%s temperature=%s prompt_len=%d",
                request.model, request.temperature, len(request.prompt))
    try:
        result = chat_with_model(
            prompt=request.prompt,
            model=request.model,
            temperature=request.temperature
        )
        return result
    except Exception as e:
        logger.error("POST /chat error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stream")
async def stream_chat(request: StreamRequest):
    if request.model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not supported. Choose from: {VALID_MODELS}"
        )
    logger.info("POST /stream model=%s temperature=%s prompt_len=%d",
                request.model, request.temperature, len(request.prompt))

    async def generate():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        start = time.time()

        def sync_stream():
            try:
                for chunk in _ollama.chat(
                    model=request.model,
                    messages=[{"role": "user", "content": request.prompt}],
                    options={"temperature": request.temperature},
                    stream=True
                ):
                    loop.call_soon_threadsafe(q.put_nowait, chunk)
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, {"_error": str(e)})
            loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=sync_stream, daemon=True).start()

        while True:
            chunk = await q.get()
            if chunk is None:
                break
            if "_error" in chunk:
                yield f"data: {json.dumps({'error': chunk['_error']})}\n\n"
                break
            if chunk.get("done"):
                latency = round(time.time() - start, 2)
                ec = chunk.get("eval_count", 0) or 0
                ed = chunk.get("eval_duration", 1) or 1
                pd = chunk.get("prompt_eval_duration", 0) or 0
                tps = round((ec / ed) * 1e9, 1) if ed > 0 else 0
                yield f"data: {json.dumps({'done': True, 'metrics': {'tokens_per_second': tps, 'time_to_first_token_ms': round(pd / 1e6, 1), 'tokens_generated': ec, 'total_latency_s': latency}})}\n\n"
            else:
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield f"data: {json.dumps({'token': token})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
