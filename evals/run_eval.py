import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.agent import audit_receipt
from src.schemas import DecisionStatus

GOLD_PATH = Path("evals/gold_labels.json")
RESULTS_PATH = Path("evals/results.json")

# USD per 1M tokens (input, output)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50)
}

DEFAULT_MODELS: List[Tuple[str, str]] = [
    ("openai", "gpt-4o-mini"),
    ("openai", "gpt-4o"),
    ("gemini", "gemini-3.5-flash-lite"),
]


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[idx]


def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate


def evaluate_model(provider: str, model: str, gold_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies: List[float] = []
    traces: List[Dict[str, Any]] = []

    total_cost_usd = 0.0
    non_approvable_count = 0
    raw_llm_fn = 0
    final_fn = 0
    human_overrides = 0
    guardrail_overrides = 0
    errors = 0

    for item in gold_records:
        img_bytes = Path(item["image_path"]).read_bytes()
        expected = item["expected_status"]
        is_non_approvable = expected != DecisionStatus.AUTO_APPROVE.value
        if is_non_approvable:
            non_approvable_count += 1

        try:
            res = audit_receipt(
                image_bytes=img_bytes,
                mime_type="image/png",
                provider=provider,
                model=model,
            )
        except Exception as exc:
            errors += 1
            traces.append({"id": item["id"], "error": str(exc)})
            continue

        latencies.append(res.total_latency_ms)
        cost = _estimate_cost_usd(
            model,
            res.extraction.input_tokens,
            res.extraction.output_tokens,
        )
        total_cost_usd += cost

        llm_status = res.llm_decision.status.value
        final_status = res.final_decision.status.value

        if is_non_approvable and llm_status == DecisionStatus.AUTO_APPROVE.value:
            raw_llm_fn += 1
        if is_non_approvable and final_status == DecisionStatus.AUTO_APPROVE.value:
            final_fn += 1
        if final_status != expected:
            human_overrides += 1
        if res.final_decision.overridden_by_guardrail:
            guardrail_overrides += 1

        traces.append({
            "id": item["id"],
            "expected_status": expected,
            "llm_status": llm_status,
            "final_status": final_status,
            "overridden_by_guardrail": res.final_decision.overridden_by_guardrail,
            "triggered_rules": res.final_decision.triggered_rules,
            "latency_ms": res.total_latency_ms,
            "extracted_total": res.extraction.receipt.total,
            "ground_truth_total": item["ground_truth_total"],
        })

    completed = len(gold_records) - errors
    denom_fn = max(non_approvable_count, 1)
    denom_all = max(completed, 1)

    return {
        "provider": provider,
        "model": model,
        "evaluated": completed,
        "errors": errors,
        "raw_llm_fnr_pct": round((raw_llm_fn / denom_fn) * 100, 1),
        "final_fnr_pct": round((final_fn / denom_fn) * 100, 1),
        "human_override_rate_pct": round((human_overrides / denom_all) * 100, 1),
        "guardrail_override_rate_pct": round((guardrail_overrides / denom_all) * 100, 1),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "cost_per_1k_usd": round((total_cost_usd / denom_all) * 1000, 2),
        "traces": traces,
    }


def print_markdown_table(summaries: List[Dict[str, Any]]) -> None:
    print("\n### Benchmark Results\n")
    print(
        "| Model | Raw LLM FNR | Final FNR (w/ Guardrails) | Human Override Rate | "
        "Guardrail Overrides | p95 Latency | Est. Cost / 1k Receipts |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        print(
            f"| `{s['model']}` | {s['raw_llm_fnr_pct']}% | **{s['final_fnr_pct']}%** | "
            f"{s['human_override_rate_pct']}% | {s['guardrail_override_rate_pct']}% | "
            f"{s['p95_latency_ms']} ms | ${s['cost_per_1k_usd']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Receipt Policy Agent models.")
    parser.add_argument("--limit", type=int, default=25, help="Number of receipts to evaluate")
    args = parser.parse_args()

    gold_records = json.loads(GOLD_PATH.read_text(encoding="utf-8"))[: args.limit]
    summaries = []

    for provider, model in DEFAULT_MODELS:
        print(f"Evaluating {provider}/{model} on {len(gold_records)} receipts...")
        summary = evaluate_model(provider, model, gold_records)
        summaries.append(summary)

    print_markdown_table(summaries)
    RESULTS_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSaved full traces to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
