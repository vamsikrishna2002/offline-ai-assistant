"""
Phase 2 benchmark — structured output reliability across all three models.

Run from the project root (venv active):
    python3 -m benchmark.phase2_benchmark

Results are saved to results/phase2_<timestamp>.csv
"""
import csv
import time
from datetime import datetime

from api.structured.extractor import call_structured
from api.structured.schemas import SentimentResult, EntityExtraction, FactAnswer

MODELS = ["llama3.2", "phi4-mini", "gemma2:2b"]

TEST_CASES = [
    {"id": "s1", "schema": SentimentResult, "type": "sentiment",
     "prompt": "Classify: I love this, best thing ever!"},
    {"id": "s2", "schema": SentimentResult, "type": "sentiment",
     "prompt": "Classify: This is the worst experience I've had."},
    {"id": "s3", "schema": SentimentResult, "type": "sentiment",
     "prompt": "Classify: It was okay, nothing special."},
    {"id": "e1", "schema": EntityExtraction, "type": "extract",
     "prompt": "Extract: John is 28 years old and works as a nurse in Chicago."},
    {"id": "e2", "schema": EntityExtraction, "type": "extract",
     "prompt": "Extract: Maria, a 45-year-old teacher, lives in Boston."},
    {"id": "f1", "schema": FactAnswer, "type": "fact",
     "prompt": "What is the speed of light?"},
    {"id": "f2", "schema": FactAnswer, "type": "fact",
     "prompt": "Who wrote Romeo and Juliet?"},
]

TEMPERATURES = [0.0, 0.7]

output_file = f"results/phase2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
fieldnames = [
    "model", "prompt_id", "type", "temperature", "success",
    "total_attempts", "latency_s", "result_json", "error",
]

total_runs = len(MODELS) * len(TEST_CASES) * len(TEMPERATURES)
current = 0

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for model in MODELS:
        print(f"\n{'='*50}\nModel: {model}\n{'='*50}")
        for case in TEST_CASES:
            for temp in TEMPERATURES:
                current += 1
                print(f"  [{current}/{total_runs}] {case['id']} temp={temp}...", end=" ", flush=True)

                start = time.time()
                result = call_structured(
                    case["prompt"], model, case["schema"],
                    temperature=temp, max_retries=1,
                )
                elapsed = round(time.time() - start, 3)

                status = "OK" if result["success"] else "FAIL"
                print(f"{status} ({elapsed}s, {result['total_attempts']} attempt(s))")

                writer.writerow({
                    "model": model,
                    "prompt_id": case["id"],
                    "type": case["type"],
                    "temperature": temp,
                    "success": result["success"],
                    "total_attempts": result["total_attempts"],
                    "latency_s": elapsed,
                    "result_json": str(result["result"]) if result["success"] else "",
                    "error": result["error"] or "",
                })
                f.flush()

print(f"\nPhase 2 benchmark complete. Results saved to: {output_file}")
