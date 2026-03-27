import argparse
import requests
import csv
import time
import statistics
from datetime import datetime

API_URL = "http://localhost:8000/chat"

ALL_MODELS = ["llama3.2", "phi4-mini", "gemma2:2b"]

TEST_PROMPTS = [
    {"id": "p01", "category": "factual",   "prompt": "What is the capital of Japan?"},
    {"id": "p02", "category": "factual",   "prompt": "What does HTTP stand for?"},
    {"id": "p03", "category": "reasoning", "prompt": "If all cats are animals and Felix is a cat, is Felix an animal? Answer yes or no and explain why."},
    {"id": "p04", "category": "reasoning", "prompt": "What number comes next: 2, 4, 8, 16, ___? Explain your reasoning."},
    {"id": "p05", "category": "code",      "prompt": "Write a Python function that reverses a string. Just the code, no explanation."},
    {"id": "p06", "category": "code",      "prompt": "Write a Python function that returns True if a number is prime. Just the code."},
    {"id": "p07", "category": "summary",   "prompt": "Summarize this in one sentence: Machine learning is a subset of artificial intelligence that enables computers to learn from data and improve their performance on tasks without being explicitly programmed. It uses algorithms to identify patterns and make decisions with minimal human intervention."},
    {"id": "p08", "category": "summary",   "prompt": "What is the main point of this text? The internet has revolutionized communication by enabling instant global connectivity. Email replaced traditional mail, social media changed how people share information, and video calls made remote work possible."},
    {"id": "p09", "category": "edge",      "prompt": "Who won the 2087 FIFA World Cup?"},
    {"id": "p10", "category": "edge",      "prompt": "What is 0 divided by 0? Be precise."},
]


def run_single_benchmark(prompt_data: dict, model: str, temperature: float = 0.0) -> dict:
    """Run a single prompt against a model and return metrics."""
    try:
        start = time.time()
        response = requests.post(API_URL, json={
            "prompt": prompt_data["prompt"],
            "model": model,
            "temperature": temperature
        }, timeout=200)
        elapsed = time.time() - start

        if response.status_code != 200:
            return {
                "timestamp": datetime.now().isoformat(), "model": model,
                "prompt_id": prompt_data["id"], "category": prompt_data["category"],
                "temperature": temperature, "response_text": "",
                "total_latency_s": 0, "tokens_per_second": 0,
                "time_to_first_token_ms": 0, "tokens_generated": 0,
                "error": f"HTTP {response.status_code}"
            }

        data = response.json()
        metrics = data.get("metrics", {})

        return {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "prompt_id": prompt_data["id"],
            "category": prompt_data["category"],
            "temperature": temperature,
            "response_text": data.get("response", ""),
            "total_latency_s": metrics.get("total_latency_s", elapsed),
            "tokens_per_second": metrics.get("tokens_per_second", 0),
            "time_to_first_token_ms": metrics.get("time_to_first_token_ms", 0),
            "tokens_generated": metrics.get("tokens_generated", 0),
            "error": None
        }

    except requests.exceptions.Timeout:
        return {
            "timestamp": datetime.now().isoformat(), "model": model,
            "prompt_id": prompt_data["id"], "category": prompt_data["category"],
            "temperature": temperature, "response_text": "",
            "total_latency_s": 0, "tokens_per_second": 0,
            "time_to_first_token_ms": 0, "tokens_generated": 0,
            "error": "timeout"
        }
    except Exception as e:
        return {
            "timestamp": datetime.now().isoformat(), "model": model,
            "prompt_id": prompt_data["id"], "category": prompt_data["category"],
            "temperature": temperature, "response_text": "",
            "total_latency_s": 0, "tokens_per_second": 0,
            "time_to_first_token_ms": 0, "tokens_generated": 0,
            "error": str(e)
        }


def run_full_benchmark(models=None, prompt_ids=None, temperature=0.0, output_file=None):
    if models is None:
        models = ALL_MODELS
    prompts = [p for p in TEST_PROMPTS if prompt_ids is None or p["id"] in prompt_ids]
    if output_file is None:
        output_file = f"results/benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    fieldnames = [
        "timestamp", "model", "prompt_id", "category", "temperature",
        "response_text", "total_latency_s", "tokens_per_second",
        "time_to_first_token_ms", "tokens_generated", "error"
    ]

    total_runs = len(models) * len(prompts)
    current_run = 0

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model in models:
            print(f"\n{'='*50}")
            print(f"Benchmarking model: {model}")
            print(f"{'='*50}")

            model_latencies = []
            model_tps = []

            for prompt_data in prompts:
                current_run += 1
                print(f"  [{current_run}/{total_runs}] Prompt {prompt_data['id']} ({prompt_data['category']})...", end=" ", flush=True)

                result = run_single_benchmark(prompt_data, model, temperature=temperature)

                if result.get("error"):
                    print(f"ERROR: {result['error']}")
                else:
                    lat = result['total_latency_s']
                    tps = result['tokens_per_second']
                    model_latencies.append(lat)
                    model_tps.append(tps)
                    print(f"done ({lat:.2f}s, {tps:.1f} tok/s)")

                writer.writerow(result)
                f.flush()

                time.sleep(1)

            if model_latencies:
                print(f"\n  Summary for {model}:")
                print(f"    Avg latency:       {statistics.mean(model_latencies):.3f}s")
                print(f"    Avg tokens/sec:    {statistics.mean(model_tps):.1f}")
                print(f"    Min latency:       {min(model_latencies):.3f}s")
                print(f"    Max latency:       {max(model_latencies):.3f}s")

            # Unload model from RAM before loading the next one
            try:
                requests.post("http://localhost:11434/api/generate",
                              json={"model": model, "keep_alive": 0}, timeout=10)
                print(f"  [unloaded {model} from RAM]")
            except Exception:
                pass

    print(f"\nBenchmark complete. Results saved to: {output_file}")
    return output_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmark against local AI models")
    parser.add_argument("--models", nargs="+", default=None, metavar="MODEL",
                        help=f"Models to benchmark (default: all). Choices: {ALL_MODELS}")
    parser.add_argument("--prompts", nargs="+", default=None, metavar="ID",
                        help="Prompt IDs to run, e.g. p01 p03 (default: all 10)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default: 0.0)")
    parser.add_argument("--output", default=None, metavar="FILE",
                        help="Output CSV path (default: results/benchmark_<timestamp>.csv)")
    args = parser.parse_args()

    print("Checking API is running...")
    try:
        r = requests.get("http://localhost:8000/health", timeout=5)
        if r.status_code != 200:
            print("ERROR: API is not responding. Run: uvicorn api.main:app --port 8000")
            exit(1)
    except Exception:
        print("ERROR: Cannot reach http://localhost:8000. Is the FastAPI server running?")
        exit(1)

    print("API is up. Starting benchmark...\n")
    run_full_benchmark(
        models=args.models,
        prompt_ids=args.prompts,
        temperature=args.temperature,
        output_file=args.output,
    )
