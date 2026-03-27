# benchmark/phase3_benchmark.py
import json
import csv
import time
import requests
import statistics
from datetime import datetime
from pathlib import Path

API_URL      = "http://localhost:8000/chat"
HEALTH       = "http://localhost:8000/health"
MODELS       = ["llama3.2", "phi4-mini", "gemma2:2b"]
PROMPTS_FILE = Path("benchmark/phase3_prompts.json")


def check_api():
    try:
        r = requests.get(HEALTH, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def score_response(response: str, expected: str, category: str) -> float:
    """
    Simple automated scoring:
    - For code: check if the response contains key indicators
    - For factual/edge: check if expected keyword is in response
    - For everything else: return 0.5 (needs manual review)
    Returns 0.0, 0.5, or 1.0
    """
    response_lower = response.lower()
    expected_lower = expected.lower()

    if category == "code":
        if "def " in response_lower and "return" in response_lower:
            return 1.0
        return 0.0

    if category in ("factual", "edge"):
        key_words = expected_lower.split()[:3]  # first 3 words of expected
        if any(w in response_lower for w in key_words if len(w) > 3):
            return 1.0
        return 0.0

    # summarization, reasoning, json_structured — needs manual review
    return 0.5


def run_benchmark():
    if not check_api():
        print("ERROR: FastAPI server not running. Start with:")
        print("  uvicorn api.main:app --port 8000")
        return

    prompts = json.loads(PROMPTS_FILE.read_text())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"results/phase3_{timestamp}.csv"

    fieldnames = [
        "model", "prompt_id", "category", "difficulty",
        "prompt", "response", "expected",
        "auto_score",
        "manual_score",
        "total_latency_s", "tokens_per_second",
        "time_to_first_token_ms", "tokens_generated",
        "error"
    ]

    total_runs = len(MODELS) * len(prompts)
    current_run = 0
    model_stats = {m: {"latencies": [], "tps": [], "scores": []} for m in MODELS}

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model in MODELS:
            print(f"\n{'='*55}")
            print(f"  Model: {model}")
            print(f"{'='*55}")

            for p in prompts:
                current_run += 1
                print(f"  [{current_run:02d}/{total_runs}] {p['id']} ({p['category']}, {p['difficulty']})... ",
                      end="", flush=True)

                try:
                    start = time.time()
                    r = requests.post(API_URL, json={
                        "prompt": p["prompt"],
                        "model": model,
                        "temperature": 0.0
                    }, timeout=120)
                    elapsed = time.time() - start

                    if r.status_code != 200:
                        raise Exception(f"HTTP {r.status_code}")

                    data     = r.json()
                    metrics  = data.get("metrics", {})
                    response = data.get("response", "")
                    score    = score_response(response, p["expected"], p["category"])

                    model_stats[model]["latencies"].append(metrics.get("total_latency_s", elapsed))
                    model_stats[model]["tps"].append(metrics.get("tokens_per_second", 0))
                    if score != 0.5:
                        model_stats[model]["scores"].append(score)

                    print(f"done ({elapsed:.1f}s, {metrics.get('tokens_per_second', 0):.1f} tok/s, score={score})")

                    writer.writerow({
                        "model":                  model,
                        "prompt_id":              p["id"],
                        "category":               p["category"],
                        "difficulty":             p["difficulty"],
                        "prompt":                 p["prompt"],
                        "response":               response.replace("\n", " "),
                        "expected":               p["expected"],
                        "auto_score":             score,
                        "manual_score":           "",
                        "total_latency_s":        metrics.get("total_latency_s", elapsed),
                        "tokens_per_second":      metrics.get("tokens_per_second", 0),
                        "time_to_first_token_ms": metrics.get("time_to_first_token_ms", 0),
                        "tokens_generated":       metrics.get("tokens_generated", 0),
                        "error":                  ""
                    })
                    f.flush()

                except Exception as e:
                    print(f"ERROR: {e}")
                    writer.writerow({
                        "model": model, "prompt_id": p["id"],
                        "category": p["category"], "difficulty": p["difficulty"],
                        "prompt": p["prompt"], "response": "", "expected": p["expected"],
                        "auto_score": 0, "manual_score": "",
                        "total_latency_s": 0, "tokens_per_second": 0,
                        "time_to_first_token_ms": 0, "tokens_generated": 0,
                        "error": str(e)
                    })
                    f.flush()

                time.sleep(1)

            # Per-model live summary
            stats = model_stats[model]
            if stats["latencies"]:
                print(f"\n  --- {model} summary ---")
                print(f"  Avg latency:  {statistics.mean(stats['latencies']):.2f}s")
                print(f"  Avg TPS:      {statistics.mean(stats['tps']):.1f}")
                if stats["scores"]:
                    print(f"  Auto score:   {statistics.mean(stats['scores']):.0%} (auto-scored prompts only)")

    print(f"\nPhase 3 benchmark complete.")
    print(f"Results saved to: {output_file}")
    print(f"\nNext step: open the CSV, read each response, and fill in the 'manual_score' column.")
    print(f"Then run: python3 benchmark/phase3_report.py")
    return output_file


if __name__ == "__main__":
    run_benchmark()
