# Receipt Policy Agent

A receipt auditing service that combines vision based field extraction, LLM policy reasoning, and deterministic spend guardrails. It returns a structured decision with the rules that fired, so reviewers can inspect why a receipt was approved, escalated, or flagged.

## What it does

- Accepts PNG, JPEG, and WebP receipt uploads through a FastAPI endpoint.
- Extracts merchant, date, currency, line items, subtotal, tax, total, and a confidence score with OpenAI or Gemini.
- Applies a configurable expense policy and asks a language model for a structured audit decision.
- Applies deterministic guardrails as a one way severity ratchet: they can escalate or flag a decision, but cannot downgrade it.
- Returns the extraction, model decision, final decision, and end to end latency for auditability.

## Architecture

```mermaid
flowchart LR
    A[Receipt image] --> B[FastAPI /audit]
    B --> C[Vision extraction<br/>OpenAI or Gemini]
    C --> D[Typed receipt schema]
    D --> E[LLM policy reasoning]
    E --> F[Deterministic guardrails]
    F --> G[Final decision + trace]
    P[expense_policy.yaml] --> E
    P --> F
```

1. **Ingest:** `POST /audit` validates the upload type and rejects empty files.
2. **Extract:** a vision model parses the image into Pydantic receipt fields. Unreadable optional fields can be null.
3. **Reason:** the same provider evaluates the structured receipt against the YAML policy and returns an `AuditDecision`.
4. **Enforce:** deterministic checks cover missing merchants, low extraction confidence, restricted keywords, arithmetic mismatches, and spend thresholds. The more severe of the model and guardrail decisions wins.
5. **Respond:** the API returns both the original model decision and the final guarded decision, including triggered rules and latency.

The policy in [`policies/expense_policy.yaml`](policies/expense_policy.yaml) sets a $75 auto-approval limit, a $250 mandatory escalation limit, a $0.50 arithmetic tolerance, and a 0.75 minimum extraction confidence. Restricted-item keywords result in `flag_violation`.

## Benchmark results

The checked-in results in [`evals/results.json`](evals/results.json) report three model runs over the same 30-receipt benchmark set. The OpenAI runs completed all 30 receipts. Gemini completed 21 and recorded 9 provider 503 errors, so its metrics are based on successful requests only.

| Provider / model | Completed | Errors | Raw LLM false-negative rate | Final false-negative rate | Gold-label mismatch rate* | Guardrail override rate | p95 end-to-end latency | Estimated cost / 1k** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenAI `gpt-4o-mini` | 30/30 | 0 | 19.2% | **0.0%** | 10.0% | 16.7% | 6,627.9 ms | $4.85 |
| OpenAI `gpt-4o` | 30/30 | 0 | 7.7% | **0.0%** | 13.3% | 10.0% | 4,392.5 ms | $4.25 |
| Gemini `gemini-3.5-flash-lite` | 21/30 | 9 | 19.2% | **0.0%** | 19.0% | 28.6% | 15,790.0 ms | $0.89 |

**Routing takeaway:** On this run, `gpt-4o` is the strongest candidate when routing successful requests: it had the lowest raw false-negative rate, the lowest p95 latency, and the lowest reported cost among the two fully completed OpenAI runs. The deterministic layer brought final false negatives to zero for both OpenAI models. Gemini's lower reported cost does not offset its incomplete run and much higher p95 latency in this sample. These results support a candidate route, not a production guarantee; benchmark more receipts and repeat provider availability checks before making a deployment decision.

\* The benchmark field is named `human_override_rate_pct`, but the evaluator computes the share of completed receipts whose final status differs from the gold expected status. It is a gold-label mismatch rate, not a measured human action rate.

\*\* `cost_per_1k_usd` is an estimate derived from extraction token usage and listed model prices. The evaluator does not include policy-reasoning call tokens, so it is not a complete end-to-end cost estimate. Latency is measured end to end for successful requests.

### Failure analysis

- **Raw model misses:** Before guardrails, `gpt-4o-mini` approved 5 of 26 gold non-approvable receipts; `gpt-4o` approved 2 of 26. In both runs the final false-negative rate was 0%, because threshold and consistency guardrails caught these cases.
- **False escalations:** Only 4 of the 30 gold labels were `auto_approve`. The final system escalated 3 of those for `gpt-4o-mini` and 4 for `gpt-4o`. Missing merchant fields and anomalous extracted totals drove several of these mismatches. That is a conservative safety outcome, with reduced approval coverage on this particular label set.
- **Extraction scale and arithmetic issues:** Traces include totals that differ from gold by factors of 1,000 (for example, `$60` extracted as `$60,000`) and cases where an extracted total conflicts with line-item arithmetic. The spend cap catches many inflated totals, but it can also turn an extraction error into an unnecessary escalation. Currency and decimal normalization deserve a dedicated follow-up evaluation.
- **Provider reliability:** The Gemini run returned 503 “high demand” errors for 9 receipts. The reported zero final false-negative rate applies only to its 21 successful requests; failed requests are not counted as decisions.
- **Small and imbalanced sample:** The set has 26 escalation labels and 4 approval labels. Rates are sensitive to a few examples, and do not establish performance across merchants, formats, currencies, or real employee expenses.

## Quickstart

Requires Python 3.10+ and an API key for the selected model provider.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add `OPENAI_API_KEY` and/or `GEMINI_API_KEY` to `.env`, then start the API:

```powershell
uvicorn src.api:app --reload
```

The interactive API docs are at `http://127.0.0.1:8000/docs`; `GET /health` returns a simple health status.

### Audit a receipt

```powershell
curl.exe -X POST "http://127.0.0.1:8000/audit?provider=openai&model=gpt-4o" `
  -F "file=@receipt.png;type=image/png"
```

Use `provider=gemini` to route through Gemini. The `model` query parameter is optional; defaults are `gpt-4o-mini` for OpenAI and `gemini-3.5-flash-lite` for Gemini.

The response includes `extraction.receipt`, `llm_decision`, `final_decision`, and `total_latency_ms`. A final decision has one of three statuses: `auto_approve`, `escalate`, or `flag_violation`.

## Reproduce the benchmark

The benchmark reads labels from `evals/gold_labels.json`, images from `data/cord_test/images/`, and writes full per-receipt traces to `evals/results.json`. Set provider API keys in `.env`, then run:

```powershell
python -m evals.run_eval --limit 30
```

The default limit is 25. The 30-receipt command runs all configured models and can incur API costs. The checked-in results preserve the run used above.

## API and project layout

| Path | Responsibility |
|---|---|
| `src/api.py` | FastAPI endpoints and upload validation |
| `src/extractor.py` | Provider-specific vision extraction |
| `src/agent.py` | Policy prompt, model decision, end-to-end orchestration |
| `src/guardrails.py` | YAML loading and deterministic decision enforcement |
| `src/schemas.py` | Pydantic receipt and decision schemas |
| `policies/expense_policy.yaml` | Thresholds and restricted-item keywords |
| `evals/run_eval.py` | Benchmark runner and metrics |
| `evals/gold_labels.json` | Expected statuses and totals for benchmark receipts |
| `evals/results.json` | Run summaries and per-receipt traces |

## Current scope

This is a portfolio-scale prototype with a small benchmark and synchronous provider calls. Its guardrails reduce missed escalations when extracted fields are correct, but they cannot correct every extraction error. The benchmark demonstrates the safety-versus-coverage tradeoff and highlights the need for better normalization, broader labeled data, and explicit handling of provider failures before production use.
