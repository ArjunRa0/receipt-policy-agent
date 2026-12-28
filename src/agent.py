import os
import time
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from src.extractor import ExtractionResult, extract_receipt
from src.guardrails import evaluate_guardrails, load_policy
from src.schemas import AuditDecision, ReceiptExtraction

load_dotenv()


class AuditResponse(BaseModel):
    extraction: ExtractionResult
    llm_decision: AuditDecision
    final_decision: AuditDecision
    total_latency_ms: float


def _build_policy_prompt(receipt: ReceiptExtraction, policy: Dict[str, Any]) -> str:
    return (
        "You are a corporate expense compliance auditor.\n"
        "Evaluate the extracted receipt against the company expense policy below.\n"
        "Use these exact status rules:\n"
        "- 'flag_violation': ONLY when a line item matches a restricted keyword (e.g., alcohol, tobacco, gambling).\n"
        "- 'escalate': When total exceeds auto_approve_max_usd or mandatory_escalation_usd, "
        "when there is a math mismatch, when merchant is missing, or when confidence is below threshold.\n"
        "- 'auto_approve': When none of the above apply.\n"
        "Return a structured AuditDecision with:\n"
        "- status: 'auto_approve', 'escalate', or 'flag_violation'\n"
        "- triggered_rules: list of short rule identifiers triggered (empty if none)\n"
        "- reasoning: concise 1-2 sentence explanation referencing specific items or amounts\n"
        "- overridden_by_guardrail: always false (set downstream)\n\n"
        f"Company Policy:\n{yaml.safe_dump(policy, sort_keys=False)}\n"
        f"Extracted Receipt:\n{receipt.model_dump_json(indent=2)}"
    )



def _audit_with_openai(prompt: str, model: str) -> AuditDecision:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format=AuditDecision,
        temperature=0.0,
    )
    return response.choices[0].message.parsed


def _audit_with_gemini(prompt: str, model: str) -> AuditDecision:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AuditDecision,
            temperature=0.0,
        ),
    )
    return AuditDecision.model_validate_json(response.text)


def audit_receipt(
    image_bytes: bytes,
    mime_type: str = "image/png",
    provider: str = "openai",
    model: Optional[str] = None,
    policy: Optional[Dict[str, Any]] = None,
) -> AuditResponse:
    """
    End-to-end receipt audit pipeline:
    1. Vision-LLM extraction
    2. LLM policy reasoning
    3. Deterministic guardrail enforcement (one-way ratchet)
    """
    start = time.perf_counter()
    cfg = policy or load_policy()
    provider = provider.lower()

    # Stage 1: Vision Extraction
    extraction = extract_receipt(
        image_bytes=image_bytes,
        mime_type=mime_type,
        provider=provider,
        model=model,
    )

    # Stage 2: LLM Policy Reasoning
    prompt = _build_policy_prompt(extraction.receipt, cfg)
    if provider == "openai":
        llm_decision = _audit_with_openai(prompt, model or "gpt-4o-mini")
    elif provider == "gemini":
        llm_decision = _audit_with_gemini(prompt, model or "gemini-3.5-flash-lite")
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'gemini'.")

    # Stage 3: Deterministic Guardrail Override
    final_decision = evaluate_guardrails(
        receipt=extraction.receipt,
        policy=cfg,
        llm_decision=llm_decision,
    )

    total_latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return AuditResponse(
        extraction=extraction,
        llm_decision=llm_decision,
        final_decision=final_decision,
        total_latency_ms=total_latency_ms,
    )
