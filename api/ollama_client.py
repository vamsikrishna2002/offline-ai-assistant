import logging
import ollama
import time

logger = logging.getLogger(__name__)


def chat_with_model(prompt: str, model: str, temperature: float = 0.7) -> dict:
    """
    Send a prompt to a local Ollama model and return the response
    along with performance metrics.
    """
    logger.info("chat_with_model: model=%s prompt_len=%d temperature=%s", model, len(prompt), temperature)
    start_time = time.time()

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature}
    )

    total_latency = time.time() - start_time

    eval_count = response.get("eval_count", 0) or 0
    eval_duration = response.get("eval_duration", 1) or 1
    prompt_duration = response.get("prompt_eval_duration", 0) or 0

    tokens_per_second = (eval_count / eval_duration) * 1e9 if eval_duration > 0 else 0
    time_to_first_token_ms = prompt_duration / 1e6  # convert ns to ms

    logger.info("chat_with_model done: latency=%.2fs tps=%.1f", total_latency, tokens_per_second)

    return {
        "model": model,
        "prompt": prompt,
        "response": response["message"]["content"],
        "metrics": {
            "total_latency_s": round(total_latency, 4),
            "tokens_per_second": round(tokens_per_second, 2),
            "time_to_first_token_ms": round(time_to_first_token_ms, 2),
            "tokens_generated": eval_count,
        }
    }


def list_available_models() -> list:
    """Return all models currently downloaded in Ollama."""
    result = ollama.list()
    return [m["name"] for m in result.get("models", [])]
