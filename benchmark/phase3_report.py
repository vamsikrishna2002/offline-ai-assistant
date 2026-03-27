# benchmark/phase3_report.py
import csv
import statistics
from pathlib import Path
from datetime import datetime


def load_csv(filepath: str) -> list[dict]:
    with open(filepath, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_score(row: dict) -> float:
    """Use manual_score if filled in, otherwise fall back to auto_score."""
    manual = row.get("manual_score", "").strip()
    if manual and manual not in ("", "none", "n/a"):
        try:
            return float(manual)
        except ValueError:
            pass
    try:
        return float(row.get("auto_score", 0.5))
    except ValueError:
        return 0.5


def generate_report(csv_file: str):
    rows = [r for r in load_csv(csv_file) if not r.get("error")]
    models       = sorted(set(r["model"]    for r in rows))
    categories   = sorted(set(r["category"] for r in rows))
    difficulties = ["easy", "medium", "hard"]

    lines = []
    w = lines.append

    w("=" * 80)
    w("        OFFLINE AI ASSISTANT — PHASE 3 BENCHMARK REPORT")
    w("        Model Comparison Study — Quality vs Speed Tradeoff")
    w(f"        Date: {datetime.now().strftime('%B %d, %Y')}")
    w("        Machine: Apple M1 (8 GB RAM)")
    w("=" * 80)

    w("\nWHAT IS PHASE 3?")
    w("-" * 20)
    w("Phase 3 is a standardized comparison of all 3 local models across 30 prompts")
    w("spanning 6 categories and 3 difficulty levels. The goal is to find the")
    w("quality-vs-speed tradeoff — which model gives the best output per second?")
    w("")
    w(f"  Models tested:   {', '.join(models)}")
    w(f"  Total prompts:   30 (per model) = {len(rows)} total rows")
    w(f"  Categories:      {', '.join(categories)}")
    w(f"  Temperature:     0.0 (deterministic — same output every run)")
    w(f"  Scoring:         0.0 = wrong, 0.5 = needs review, 1.0 = correct")

    # --- Overall performance ---
    w("\n" + "=" * 80)
    w("OVERALL PERFORMANCE SUMMARY")
    w("=" * 80)
    w("")
    w(f"  {'Model':<14} {'Avg Score':>10} {'Avg Latency':>12} {'Avg TPS':>10} {'Min TPS':>10} {'Max TPS':>10}")
    w(f"  {'-'*14} {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*10}")

    overall = {}
    for model in models:
        mrows    = [r for r in rows if r["model"] == model]
        scores   = [get_score(r) for r in mrows]
        lats     = [float(r["total_latency_s"]) for r in mrows if r["total_latency_s"]]
        tps_vals = [float(r["tokens_per_second"]) for r in mrows if r["tokens_per_second"]]
        overall[model] = {
            "avg_score": statistics.mean(scores)   if scores   else 0,
            "avg_lat":   statistics.mean(lats)     if lats     else 0,
            "avg_tps":   statistics.mean(tps_vals) if tps_vals else 0,
            "min_tps":   min(tps_vals)             if tps_vals else 0,
            "max_tps":   max(tps_vals)             if tps_vals else 0,
        }
        w(f"  {model:<14} {overall[model]['avg_score']:>10.1%}"
          f" {overall[model]['avg_lat']:>11.2f}s"
          f" {overall[model]['avg_tps']:>10.1f}"
          f" {overall[model]['min_tps']:>10.1f}"
          f" {overall[model]['max_tps']:>10.1f}")

    # --- By category ---
    w("\n" + "=" * 80)
    w("SCORE BY CATEGORY")
    w("=" * 80)
    w("")
    w(f"  {'Category':<20}" + "".join(f"{m:>14}" for m in models))
    w(f"  {'-'*20}" + "".join(f"{'-'*14}" for _ in models))

    for cat in categories:
        row_str = f"  {cat:<20}"
        for model in models:
            cat_rows = [r for r in rows if r["model"] == model and r["category"] == cat]
            if cat_rows:
                avg = statistics.mean(get_score(r) for r in cat_rows)
                row_str += f"{avg:>13.1%} "
            else:
                row_str += f"{'N/A':>13} "
        w(row_str)

    # --- By difficulty ---
    w("\n" + "=" * 80)
    w("SCORE BY DIFFICULTY")
    w("=" * 80)
    w("")
    w(f"  {'Difficulty':<14}" + "".join(f"{m:>14}" for m in models))
    w(f"  {'-'*14}" + "".join(f"{'-'*14}" for _ in models))

    for diff in difficulties:
        row_str = f"  {diff:<14}"
        for model in models:
            diff_rows = [r for r in rows if r["model"] == model and r["difficulty"] == diff]
            if diff_rows:
                avg = statistics.mean(get_score(r) for r in diff_rows)
                row_str += f"{avg:>13.1%} "
            else:
                row_str += f"{'N/A':>13} "
        w(row_str)

    # --- Latency by category ---
    w("\n" + "=" * 80)
    w("LATENCY BY CATEGORY (avg seconds)")
    w("=" * 80)
    w("")
    w(f"  {'Category':<20}" + "".join(f"{m:>14}" for m in models))
    w(f"  {'-'*20}" + "".join(f"{'-'*14}" for _ in models))

    for cat in categories:
        row_str = f"  {cat:<20}"
        for model in models:
            cat_rows = [r for r in rows if r["model"] == model and r["category"] == cat
                        and r["total_latency_s"]]
            if cat_rows:
                avg = statistics.mean(float(r["total_latency_s"]) for r in cat_rows)
                row_str += f"{avg:>12.2f}s "
            else:
                row_str += f"{'N/A':>13} "
        w(row_str)

    # --- Quality-vs-speed tradeoff ---
    w("\n" + "=" * 80)
    w("QUALITY VS SPEED TRADEOFF")
    w("=" * 80)
    w("")
    w("  Score per second = avg_score / avg_latency  (higher = better value)")
    w("")
    w(f"  {'Model':<14} {'Avg Score':>10} {'Avg Latency':>12} {'Score/sec':>12}")
    w(f"  {'-'*14} {'-'*10} {'-'*12} {'-'*12}")

    for model in models:
        o = overall[model]
        sps = o["avg_score"] / o["avg_lat"] if o["avg_lat"] > 0 else 0
        w(f"  {model:<14} {o['avg_score']:>10.1%} {o['avg_lat']:>11.2f}s {sps:>12.4f}")

    # --- Individual model analysis ---
    w("\n" + "=" * 80)
    w("PER-MODEL ANALYSIS")
    w("=" * 80)

    for model in models:
        mrows = [r for r in rows if r["model"] == model]
        w(f"\n  {model.upper()}")
        w(f"  {'-'*40}")
        w(f"  Total prompts:    {len(mrows)}")
        w(f"  Avg score:        {statistics.mean(get_score(r) for r in mrows):.1%}")
        lats = [float(r["total_latency_s"]) for r in mrows if r["total_latency_s"]]
        if lats:
            w(f"  Avg latency:      {statistics.mean(lats):.2f}s")
            w(f"  Slowest prompt:   {max(lats):.2f}s")
            w(f"  Fastest prompt:   {min(lats):.2f}s")

        cat_scores = {}
        for cat in categories:
            cat_r = [r for r in mrows if r["category"] == cat]
            if cat_r:
                cat_scores[cat] = statistics.mean(get_score(r) for r in cat_r)
        if cat_scores:
            best  = max(cat_scores, key=cat_scores.get)
            worst = min(cat_scores, key=cat_scores.get)
            w(f"  Best category:    {best} ({cat_scores[best]:.1%})")
            w(f"  Worst category:   {worst} ({cat_scores[worst]:.1%})")

    # --- Final verdict ---
    w("\n" + "=" * 80)
    w("FINAL VERDICT")
    w("=" * 80)
    w("")

    best_quality = max(models, key=lambda m: overall[m]["avg_score"])
    best_speed   = max(models, key=lambda m: overall[m]["avg_tps"])
    best_sps     = max(models, key=lambda m: (
        overall[m]["avg_score"] / overall[m]["avg_lat"] if overall[m]["avg_lat"] > 0 else 0
    ))

    w(f"  Best quality:        {best_quality} ({overall[best_quality]['avg_score']:.1%} avg score)")
    w(f"  Best speed:          {best_speed} ({overall[best_speed]['avg_tps']:.1f} tok/s avg)")
    w(f"  Best quality/speed:  {best_sps}")
    w("")
    w("  RECOMMENDATION:")
    w("  - For tasks where accuracy matters most:  use " + best_quality)
    w("  - For tasks where speed matters most:     use " + best_speed)
    w("  - For best all-round value:               use " + best_sps)

    w("\n" + "=" * 80)
    w("END OF REPORT")
    w("=" * 80)

    report_text = "\n".join(lines)

    report_file = csv_file.replace(".csv", "_report.txt")
    Path(report_file).write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\nReport saved to: {report_file}")


if __name__ == "__main__":
    results_dir = Path("results")
    csv_files = sorted(results_dir.glob("phase3_*.csv"), reverse=True)
    if not csv_files:
        print("No Phase 3 CSV found. Run phase3_benchmark.py first.")
    else:
        generate_report(str(csv_files[0]))
