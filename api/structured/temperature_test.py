"""
Temperature experiment — run directly (no server needed):
    python3 -m api.structured.temperature_test

Shows how temperature=0.0 vs 0.7 affects output consistency across 3 runs.
Key insight:
  - Factual prompts stay stable at both temps (correct answer dominates probability)
  - Ambiguous prompts vary at 0.7 (multiple reasonable answers compete)
"""
from api.structured.extractor import call_structured
from api.structured.schemas import SentimentResult, FactAnswer

CREATIVE_PROMPT = "Classify the sentiment of: The movie had some good moments but overall felt hollow and uninspired."
FACTUAL_PROMPT  = "What is the boiling point of water?"
MODEL = "llama3.2"
RUNS  = 3


def run_experiment(prompt: str, schema, label: str):
    print(f"\n{'='*60}")
    print(f"Prompt: {label}")
    print(f"{'='*60}")

    for temp in [0.0, 0.7]:
        print(f"\n  Temperature = {temp}")
        print(f"  {'-'*40}")
        responses = []
        for i in range(RUNS):
            result = call_structured(prompt, MODEL, schema, temperature=temp)
            if result["success"]:
                responses.append(result["result"])
                print(f"  Run {i+1}: {result['result']}")
            else:
                print(f"  Run {i+1}: FAILED — {result['error']}")

        if len(responses) == RUNS:
            all_same = all(r == responses[0] for r in responses)
            print(f"\n  All {RUNS} runs identical: {all_same}")
            if not all_same:
                print("  Variation detected — temperature is causing different outputs")


if __name__ == "__main__":
    print("Temperature Experiment")
    print("Testing how temperature=0.0 vs 0.7 affects output consistency\n")

    run_experiment(CREATIVE_PROMPT, SentimentResult, "Ambiguous sentiment (creative)")
    run_experiment(FACTUAL_PROMPT,  FactAnswer,      "Factual question (deterministic)")

    print("\n\nKey findings:")
    print("  temp=0.0 → same output every run (greedy decoding)")
    print("  temp=0.7 → variation on ambiguous prompts, stable on clear facts")
