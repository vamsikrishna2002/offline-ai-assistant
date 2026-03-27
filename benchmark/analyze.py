import argparse
import csv
import sys
import statistics
from pathlib import Path


def load_results(filepath: str, model_filter: str = None, category_filter: str = None) -> list:
    with open(filepath, newline="") as f:
        rows = [row for row in csv.DictReader(f) if not row.get("error")]
    if model_filter:
        rows = [r for r in rows if r["model"] == model_filter]
    if category_filter:
        rows = [r for r in rows if r["category"] == category_filter]
    return rows


def print_model_summary(results: list):
    models = sorted(set(r["model"] for r in results))

    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print(f"{'Model':<15} {'Avg Latency':>12} {'Avg TPS':>10} {'Min TPS':>10} {'Max TPS':>10}")
    print("-"*60)

    for model in models:
        model_rows = [r for r in results if r["model"] == model]
        latencies = [float(r["total_latency_s"]) for r in model_rows]
        tps_vals  = [float(r["tokens_per_second"]) for r in model_rows]

        print(
            f"{model:<15}"
            f"{statistics.mean(latencies):>11.3f}s"
            f"{statistics.mean(tps_vals):>10.1f}"
            f"{min(tps_vals):>10.1f}"
            f"{max(tps_vals):>10.1f}"
        )


def print_category_breakdown(results: list):
    models     = sorted(set(r["model"]    for r in results))
    categories = sorted(set(r["category"] for r in results))

    print("\n" + "="*60)
    print("LATENCY BY CATEGORY (seconds)")
    print("="*60)
    print(f"{'Category':<14}", end="")
    for m in models:
        print(f"{m:>16}", end="")
    print()
    print("-"*60)

    for cat in categories:
        print(f"{cat:<14}", end="")
        for model in models:
            rows = [r for r in results if r["model"] == model and r["category"] == cat]
            if rows:
                avg = statistics.mean(float(r["total_latency_s"]) for r in rows)
                print(f"{avg:>15.2f}s", end="")
            else:
                print(f"{'N/A':>16}", end="")
        print()


def print_interesting_responses(results: list):
    """Show the edge case responses — most revealing for hallucination."""
    edge_cases = [r for r in results if r["category"] == "edge"]
    if not edge_cases:
        return

    print("\n" + "="*60)
    print("EDGE CASE RESPONSES (hallucination check)")
    print("="*60)
    for row in edge_cases:
        print(f"\nModel: {row['model']}  |  Prompt ID: {row['prompt_id']}")
        print(f"Response: {row['response_text'][:200]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze benchmark CSV results")
    parser.add_argument("--file", default=None, metavar="CSV",
                        help="Path to benchmark CSV (default: latest in results/)")
    parser.add_argument("--model", default=None, metavar="MODEL",
                        help="Filter output to a single model, e.g. llama3.2")
    parser.add_argument("--category", default=None, metavar="CAT",
                        help="Filter output to a category: factual, reasoning, code, summary, edge")
    args = parser.parse_args()

    if args.file:
        csv_path = Path(args.file)
    else:
        results_dir = Path("results")
        csv_files = sorted(results_dir.glob("benchmark_*.csv"), reverse=True)
        if not csv_files:
            print("No benchmark results found. Run run_benchmark.py first.")
            sys.exit(1)
        csv_path = csv_files[0]

    print(f"Analyzing: {csv_path}")

    results = load_results(str(csv_path), model_filter=args.model, category_filter=args.category)
    print(f"Loaded {len(results)} successful results")
    if args.model:
        print(f"  Filtered to model: {args.model}")
    if args.category:
        print(f"  Filtered to category: {args.category}")

    print_model_summary(results)
    print_category_breakdown(results)
    print_interesting_responses(results)
